"""单卡串行实验。先按 V14 阈值选桶，再按首次、累计或滑动窗口命中次数建图。"""
import argparse
import atexit
from collections import Counter, OrderedDict, defaultdict, deque
from functools import partial
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns, monotonic
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.autotune_padding import BUCKETS, ROOT, profile, valid_result
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.profile_dynamic_head import DynamicHeadGraph, MAX_LEN
from experiments.w8a8_dispatch.profile_padding import PaddedPrefill, trial
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.kernels.w8a8.autotune import cache_path, load

MIB = 1 << 20


def graph_pool_bytes(graph):
    """仅计算这张图独占的私有池，不含权重、KV 池和捕获前创建的输入。"""
    pool = graph.graph.pool()
    return sum(seg["total_size"] for seg in torch.cuda.memory_snapshot(pool)
               if seg["segment_pool_id"] == pool)


def clock_ms():
    return clock_gettime_ns(CLOCK_MONOTONIC_RAW) / 1e6


class PrefillGraphCache:
    """所有请求数共享一份淘汰顺序。左端是下一个要淘汰的键。"""

    def __init__(self, max_graphs=None, *, eviction_policy="fifo",
                 memory_budget_mib=None, memory_limit_mib=None):
        if max_graphs is not None and (type(max_graphs) is not int or max_graphs < 1):
            raise ValueError("图数量上限必须是正整数或 None")
        if eviction_policy not in ("fifo", "lru"):
            raise ValueError("淘汰策略必须是 fifo 或 lru")
        if memory_budget_mib is not None and (type(memory_budget_mib) is not int or memory_budget_mib < 1):
            raise ValueError("私有池预算必须是正整数 MiB")
        if memory_limit_mib is not None and (type(memory_limit_mib) is not int or memory_budget_mib is None
                                              or memory_limit_mib < memory_budget_mib):
            raise ValueError("淘汰触发线必须是大于等于预算的整数 MiB")
        self.max_graphs = max_graphs
        self.eviction_policy = eviction_policy
        self.by_batch = defaultdict(dict)
        self.order = OrderedDict()  # 只存键，图对象仍由 by_batch 持有
        self.evictions = 0
        self.memory_budget = self.memory_limit = None
        if memory_budget_mib is not None:
            self.memory_budget = memory_budget_mib * MIB
            self.memory_limit = (memory_limit_mib * MIB if memory_limit_mib is not None
                                 else self.memory_budget * 11 // 10)
        self.memory_history = {}  # 每个 (batch, size) 上一次的实测字节数，淘汰后保留
        self.used_memory = 0
        self.last_skip = None

    def get(self, batch, size):
        graph = self.by_batch[batch].get(size)
        if graph is not None and self.eviction_policy == "lru":
            self.order.move_to_end((batch, size))
        return graph

    def estimate_memory(self, batch, size):
        # Qwen3-0.6B 的冷启动近似值。size 已包含 padding。
        return self.memory_history.get((batch, size), ceil(0.13 * size * MIB))

    def _make_room(self, incoming, release=0):
        # 超过触发线，回收到目标预算。一次淘汰多张图也只同步一次。
        if self.memory_limit is not None and self.used_memory + incoming > self.memory_limit:
            release = max(release, self.used_memory + incoming - self.memory_budget)
        full = self.max_graphs is not None and len(self.order) >= self.max_graphs
        if not full and release <= 0:
            return
        torch.cuda.current_stream().synchronize()
        while self.order and (full or release > 0):
            (old_batch, old_size), _ = self.order.popitem(last=False)
            del self.by_batch[old_batch][old_size]
            if self.memory_budget is not None:
                freed = self.memory_history[old_batch, old_size]
                self.used_memory -= freed
                release -= freed
            self.evictions += 1
            full = False  # 新图只需要一个数量名额

    def _prepare_capture(self, batch, size):
        if self.memory_budget is None:
            self._make_room(0)
            return True
        estimate = self.estimate_memory(batch, size)
        if estimate > self.memory_budget:
            self.last_skip = "oversize"
            return False

        # 设备空闲量与图私有池预算分开检查。20% 余量仅用于判断捕获风险。
        required = ceil(estimate * 1.2)
        free = torch.cuda.mem_get_info()[0]
        if free + self.used_memory < required:
            # 即使淘汰全部图也不够，先尝试归还空闲缓存，避免白白淘汰。
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0]
            if free + self.used_memory < required:
                self.last_skip = "low_free"
                return False
        self._make_room(estimate, required - free)
        if free < required and torch.cuda.mem_get_info()[0] < required:
            # 从字典删除后，分配器可能仍持有内存，必须重新读取实际空闲量。
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < required:
                self.last_skip = "low_free"
                return False
        return True

    def capture(self, runner, batch, size, *, factory=None):
        graphs = self.by_batch[batch]
        if size in graphs:
            return graphs[size]  # 重复预捕获不算一次访问
        self.last_skip = None
        if not self._prepare_capture(batch, size):
            return None

        try:
            graph = DynamicHeadGraph(runner, batch, size) if factory is None else factory()
        except torch.cuda.OutOfMemoryError:
            if self.memory_budget is None:
                raise
            self.last_skip = "oom"
            return None
        if self.memory_budget is not None:
            actual = graph_pool_bytes(graph)
            if not actual:
                self.last_skip = "unmeasured"
                return None
            self.memory_history[batch, size] = actual
            if actual > self.memory_budget:
                self.last_skip = "oversize_actual"
                return None
            # 低估时补做检查，只有最终保留的图才计入 used_memory。
            self._make_room(actual)
            self.used_memory += actual
        graphs[size] = graph
        self.order[batch, size] = None
        return graph


class LazyBuckets(PaddedPrefill):
    def __init__(self, runner, batch, limits, *, capture_threshold=1, window_seconds=None,
                 clock=monotonic, cache=None):
        if type(capture_threshold) is not int or capture_threshold < 1:
            raise ValueError("建图次数阈值必须是正整数")
        if window_seconds is not None and (type(window_seconds) not in (int, float)
                                           or not isfinite(window_seconds) or window_seconds <= 0):
            raise ValueError("滑动窗口秒数必须是有限正数")
        self.cache = cache if cache is not None else PrefillGraphCache()
        super().__init__(runner, self.cache.by_batch[batch], batch=batch, padding_limits=limits)
        # 二分要看所有候选桶，不能只看已经捕获的图。
        self.sizes = tuple(sorted(limits))
        self.capture_threshold = capture_threshold
        self.hits = Counter()  # 保留累计次数供 V16 对照和诊断使用
        self.pending_hits = Counter()  # 只记录图不在缓存期间的命中，重新建图需要重新计数
        self.window_seconds = window_seconds
        self.clock = clock
        self.recent_hits = defaultdict(lambda: deque(maxlen=capture_threshold))
        self.capture_ms = {}

    def graph_for(self, size):
        # 每个通过 V14 校验的批次只计一次。相同桶的不同输入长度共享计数。
        self.hits[size] += 1
        graph = self.cache.get(self.batch, size)
        if graph is not None:
            return graph

        if self.window_seconds is None:
            self.pending_hits[size] += 1
            count = self.pending_hits[size]
        else:
            now = self.clock()
            times = self.recent_hits[size]
            # 窗口为 (now - window_seconds, now]，刚好满一个窗口的命中已过期。
            while times and times[0] <= now - self.window_seconds:
                times.popleft()
            times.append(now)
            count = len(times)
        if count < self.capture_threshold:
            return None
        return self.capture(size)

    def capture(self, size):
        if size not in self.graphs:
            # 先完成捕获，再放入字典。此时 runner.run 尚未设置本轮的 Context。
            start = clock_ms()
            if self.cache.capture(self.runner, self.batch, size) is None:
                return None  # 交给 PaddedPrefill 走原始路径，不登记为捕获成功
            self.capture_ms[size] = clock_ms() - start
            self.pending_hits.pop(size, None)
            self.recent_hits.pop(size, None)
        return self.graphs[size]


class LazyPrefill:
    """只读已有调优结果。没有标定记录时只允许精确命中，不在请求期间跑 Benchmark。"""

    def __init__(self, runner, cache_dir=ROOT / "cache", rounds=12, *, capture_threshold=1,
                 window_seconds=None, clock=monotonic, max_graphs=None, eviction_policy="fifo",
                 memory_budget_mib=None, memory_limit_mib=None):
        self.cache = PrefillGraphCache(max_graphs, eviction_policy=eviction_policy,
                                       memory_budget_mib=memory_budget_mib, memory_limit_mib=memory_limit_mib)
        config = runner.config
        if config.tensor_parallel_size != 1 or config.linear_backend != "w8a8" or config.kv_cache_dtype != "auto":
            raise ValueError("此实验使用单卡 W8A8 和默认精度的 KV Cache")
        env = profile(Path(config.model), rounds)
        entries = load(cache_path(Path(cache_dir), env), env, validate=partial(valid_result, rounds=rounds))
        self.cached = len(entries)
        self.original = runner.run
        self.routes = {}
        for batch, sizes in BUCKETS.items():
            limits = {}
            for size in sizes:
                entry = entries.get((batch, size, MAX_LEN))
                limits[size] = entry["max_padding"] if entry is not None else 0
            self.routes[batch] = LazyBuckets(runner, batch, limits, capture_threshold=capture_threshold,
                                             window_seconds=window_seconds, clock=clock, cache=self.cache)

    def __call__(self, seqs, plan):
        return self.routes.get(len(plan.items), self.original)(seqs, plan)

    def graphs(self):
        return {(batch, size): graph for batch, route in self.routes.items()
                for size, graph in route.graphs.items()}


def pool_mib(route):
    # 只统计图私有池。固定输入、模型权重和 KV 池均不在此指标内。
    pools = {g.graph.pool() for g in route.graphs().values()}
    return sum(seg["total_size"] for pool in pools for seg in torch.cuda.memory_snapshot(pool)
               if seg["segment_pool_id"] == pool) / 2**20


def check_live_page(llm, route):
    """让首个请求保留一页 KV。另一批到达时尝试使用 512 桶，再继续首个请求的 Decode。"""
    runner = llm.model_runner
    buckets = route.routes[3]
    prior_replays = buckets.graphs[512].replays if 512 in buckets.graphs else 0
    rng = Random(103)
    prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in (256, 128, 176, 208)]
    params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True)
    outputs = []
    for run in (runner.run, route):
        with patch.object(llm, "scheduler", Scheduler(runner.config)), patch.object(llm, "decode_first", False), \
             patch.object(runner, "run", run):
            first = llm.add_request(prompts[0], params)
            llm.step()
            page = first.block_table[0]
            kv = runner.kv_cache[:, :, page].view(torch.uint8)
            before = kv.clone()
            seqs = [llm.add_request(p, params) for p in prompts[1:]]
            _, prefill, decode = llm.step()
            if (prefill, decode) != (512, 0) or first.block_table[0] != page or not torch.equal(kv, before):
                raise AssertionError("新批次运行时修改了首个请求的 KV 页")
            while not llm.is_finished():
                llm.step()
            outputs.append([s.completion_token_ids for s in [first, *seqs]])
    if outputs[0] != outputs[1] or any(len(tokens) != 4 for tokens in outputs[1]):
        raise AssertionError("插入请求后的 Decode 输出不一致")
    enabled = buckets.padding_limits[512] is not None
    if enabled and 512 not in buckets.graphs and route.cache.last_skip in ("oversize", "oversize_actual"):
        enabled = False
    if enabled and (512 not in buckets.graphs or buckets.graphs[512].replays != prior_replays + 1):
        raise AssertionError("512 桶没有按预期重放")
    print(f"KV page {page} unchanged, 4 x 4 output tokens match, 512 bucket enabled={enabled}")


def compare(llm, route, repeats):
    rng = Random(95)
    rows = []
    cases = [((100, 250, 450), None), ((200, 300), None),
             ((256, 256, 384), 896), ((200, 300, 300), 896), ((64,)*32, 2048)]
    for counts, size in cases:
        batch, total = len(counts), sum(counts)
        limit = route.routes[batch].padding_limits[size] if size else None
        expected = (batch, size) if limit is not None and size - total <= limit else None
        for i in range(repeats if size else 1):
            prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
            before = {k: g.replays for k, g in route.graphs().items()}
            eager, ref = trial(llm, prompts, None, max_tokens=4)
            elapsed, actual = trial(llm, prompts, route, max_tokens=4)
            graphs = route.graphs()
            hits = [k for k, g in graphs.items() for _ in range(g.replays - before.get(k, 0))]
            if hits != ([expected] if expected else []) or actual != ref:
                raise AssertionError((counts, expected, hits, ref, actual))
            if set(graphs) - before.keys() != ({expected} if expected and expected not in before else set()):
                raise AssertionError("捕获了不需要的图")
            action = "eager" if not expected else ("reuse" if expected in before else "capture")
            rows.append(dict(batch=batch, total=total, step=i+1, bucket=size if expected else None,
                             action=action, eager_ms=eager, route_ms=elapsed, graphs=len(graphs)))
    return rows


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=32, max_num_batched_tokens=4096,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=64, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        route = LazyPrefill(llm.model_runner, args.cache_dir, args.rounds)
        if args.upfront:
            for group in route.routes.values():
                for size in group.sizes:
                    group.capture(size)
        start_count, start_pool = len(route.graphs()), pool_mib(route)
        print(f"V14 records {route.cached}, startup graphs {start_count}, pool {start_pool:.1f} MiB")
        rows = compare(llm, route, args.repeats)
        check_live_page(llm, route)
        saves = [dict(batch=b, size=s, capture_ms=route.routes[b].capture_ms[s], replays=g.replays)
                 for (b, s), g in route.graphs().items()]
        summary = dict(mode="upfront" if args.upfront else "lazy", start_count=start_count,
                       start_pool_mib=start_pool, final_count=len(saves), final_pool_mib=pool_mib(route),
                       capture_ms=sum(r["capture_ms"] for r in saves))
        save(args.output / "summary.csv", [summary])
        save(args.output / "steps.csv", rows)
        if saves:
            save(args.output / "captures.csv", saves)
        print(summary)
        for total in (896, 800, 2048):
            group = [r for r in rows if r["total"] == total and r["action"] != "eager"]
            if group:
                print(f"{total} tokens, first {group[0]['route_ms']:.2f} ms, "
                      f"later median {median(r['route_ms'] for r in group[1:]):.2f} ms")
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--rounds", type=int, default=12, help="读取对应对数的 V14 标定表")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--upfront", action="store_true", help="作为对照，启动时预先捕获全部桶")
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.repeats < 2 or args.rounds < 4 or args.rounds % 2:
        parser.error("每组至少重复两次，标定对数至少为 4 且为偶数")
    if args.output is None:
        args.output = Path(".cache/day28/v15") / ("upfront" if args.upfront else "lazy")
    main(args)
