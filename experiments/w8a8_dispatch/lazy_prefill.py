"""单卡串行实验。先按 V14 阈值选桶，再按首次、累计或滑动窗口命中次数建图。"""
import argparse
import atexit
from collections import Counter, defaultdict, deque
from functools import partial
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns, monotonic
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.autotune_padding import BUCKETS, ROOT, profile, valid_result
from experiments.w8a8_dispatch.bench_engine import save
from nanovllm.engine.graph_cache import MIB, PrefillGraphCache
from nanovllm.engine.graph_kernels import MAX_LEN
from experiments.w8a8_dispatch.profile_padding import PaddedPrefill, trial
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.kernels.w8a8.autotune import cache_path, load

def clock_ms():
    return clock_gettime_ns(CLOCK_MONOTONIC_RAW) / 1e6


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
