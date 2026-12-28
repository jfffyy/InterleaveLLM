"""V13 实验。三条纯 Prefill 请求按 token 总数选图，再单独测量尾部填充的成本。"""
import argparse
import atexit
from bisect import bisect_left
from contextlib import nullcontext
from functools import partial
from itertools import accumulate
from pathlib import Path
from random import Random
from statistics import median
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.profile_dynamic_head import MAX_LEN, DynamicHeadGraph, check_batch
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler

BATCH = 3
SIZES = (256, 512, 768, 896, 1024)
PERCENTAGES = (0, 5, 10, 15, 20, 25, 30, 40, 50)
LARGE_SIZES = (2048, 3072, 4096)
LARGE_BATCH = 32


def choose_bucket(sizes, plan, max_padding_ratio, *, padding_limits=None):
    """sizes 已升序，所有图使用同一长度上限。只读 CPU 上的 StepPlan。"""
    if not plan.items or any(item.is_decode or item.start != 0 for item in plan.items):
        return None
    total = plan.total_tokens
    i = bisect_left(sizes, total)
    if i == len(sizes):
        return None
    size = sizes[i]
    padding = size - total
    # V14 直接使用实测的整数上限。缺少记录或上限为 None 时回退，0 只允许精确命中。
    limit = size * max_padding_ratio if padding_limits is None else padding_limits.get(size)
    if (limit is None or padding > limit or plan.items[-1].count + padding > MAX_LEN
            or any(not 0 < item.count <= MAX_LEN for item in plan.items)):
        return None
    return size


class PaddedPrefill:
    """实验时临时替换单卡 runner.run。未命中的请求保持原有执行路径。"""

    def __init__(self, runner, graphs, max_padding_ratio=0.2, *, batch=BATCH, padding_limits=None):
        if not 0 <= max_padding_ratio <= 1:
            raise ValueError("max_padding_ratio 必须在 0 和 1 之间")
        self.runner = runner
        self.original = runner.run
        self.graphs = graphs
        self.batch = batch
        self.sizes = tuple(sorted(graphs))
        self.max_padding_ratio = max_padding_ratio
        self.padding_limits = padding_limits

    def graph_for(self, size):
        return self.graphs[size]

    def __call__(self, seqs, plan):
        if len(plan.items) != self.batch:
            return self.original(seqs, plan)
        size = choose_bucket(self.sizes, plan, self.max_padding_ratio, padding_limits=self.padding_limits)
        if size is None:
            return self.original(seqs, plan)
        graph = self.graph_for(size)
        if graph is None:  # 该桶符合重放条件，但尚未达到建图次数。
            return self.original(seqs, plan)
        # 末条长度已经在主机上，无需从 GPU 的 cu_seqlens 读回标量。
        forward = partial(graph, last_len=plan.items[-1].count)
        with patch.object(self.runner, "run_model", forward):
            return self.original(seqs, plan)


def check_padding(llm, graphs):
    # 先写满再缩短，暴露静态缓冲区尾部没有重置的问题。
    cases = (
        (896, (200, 300, 396), (200, 300, 396), [199, 499, 895]),
        (896, (200, 300, 300), (200, 300, 300), [199, 499, 799]),
        (896, (200, 300, 300), (200, 300, 800), [199, 499]),
        (896, (200, 300, 300), (201, 301, 301), []),
        (896, (192, 192, 64), (192, 192, 64), [191, 383, 447]),
        (512, (128, 128, 200), (200, 128, 200), [255, 455]),
        (256, (64, 64, 100), (64, 64, 100), [63, 127, 227]),
        (768, (200, 200, 300), (200, 200, 300), [199, 399, 699]),
        (1024, (300, 300, 300), (300, 300, 300), [299, 599, 899]),
    )
    rows = []
    for i, (size, counts, totals, indices) in enumerate(cases):
        # 50% 边界必须固定 896 桶，否则二分会先命中 512。
        candidates = {size: graphs[size]} if sum(counts) == 448 else graphs
        route = PaddedPrefill(llm.model_runner, candidates, max_padding_ratio=0.5)
        result = check_batch(llm, graphs[size], counts, totals, indices, 100 + i, route=route)
        rows.append(dict(bucket=size, padding=size-sum(counts), **result))
    return rows


def trial(llm, prompts, route, max_tokens=1):
    """按已分词请求入队到首 token 回传计时。新调度器隔离两次运行的前缀缓存。"""
    runner = llm.model_runner
    params = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
    wrapper = patch.object(runner, "run", route) if route is not None else nullcontext()
    with patch.object(llm, "scheduler", Scheduler(runner.config)), wrapper:
        torch.cuda.synchronize()
        start = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
        seqs = [llm.add_request(p, params) for p in prompts]
        _, prefill, decode = llm.step()
        elapsed = (clock_gettime_ns(CLOCK_MONOTONIC_RAW) - start) / 1e6
        if decode or prefill != sum(map(len, prompts)) or any(s.num_completion_tokens != 1 for s in seqs):
            raise AssertionError("第一轮应该正好处理全部真实输入并各生成一个 token")
        if max_tokens > 1 and any(s.num_cached_tokens != s.num_prompt_tokens for s in seqs):
            raise AssertionError("调度器把填充计入了有效 KV 长度")
        while not llm.is_finished():
            llm.step()
        if any(s.num_completion_tokens != max_tokens for s in seqs):
            raise AssertionError("输出长度不符")
        return elapsed, [s.completion_token_ids for s in seqs]


def check_routing(llm, graphs, ratio):
    rng = Random(92)
    route = PaddedPrefill(llm.model_runner, graphs, ratio)
    cases = (
        ((200, 300, 300), 896 if ratio >= 96 / 896 else None),
        ((100, 250, 450), None),  # 450 + 96 超过 512
        ((513, 100, 100), None),  # 非末条超出上限
        ((200, 200, 113), 768 if ratio >= 255 / 768 else None),
        ((300, 300, 424), 1024),
        ((200, 300), None),
    )
    rows = []
    for counts, expected in cases:
        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        before = {s: g.replays for s, g in graphs.items()}
        _, ref = trial(llm, prompts, None, max_tokens=4)
        _, actual = trial(llm, prompts, route, max_tokens=4)
        hits = [s for s, g in graphs.items() for _ in range(g.replays - before[s])]
        if hits != ([] if expected is None else [expected]) or actual != ref:
            raise AssertionError((counts, expected, hits, ref, actual))
        rows.append(dict(counts=counts, max_padding_ratio=ratio, path=expected or "eager", token_ids=actual))
    return rows


def sweep_counts(total, batch):
    """末条固定 64 个 token，其他请求均分剩下的部分。"""
    edges = [(total - 64) * i // (batch - 1) for i in range(batch)]
    return tuple(b - a for a, b in zip(edges, edges[1:])) + (64,)


def check_large(llm, graphs):
    rows = []
    for size, graph in graphs.items():
        route = PaddedPrefill(llm.model_runner, {size: graph}, 1.0, batch=LARGE_BATCH)
        for padding in (0, MAX_LEN - 64):
            counts = sweep_counts(size - padding, LARGE_BATCH)
            indices = [end - 1 for end in accumulate(counts)]
            result = check_batch(llm, graph, counts, counts, indices, size + padding, route=route)
            rows.append(dict(bucket=size, padding=padding, **result))
    return rows


def sweep(llm, graphs, rounds, seed, batch, percentages):
    cases = [(s, pct, round(s * pct / 100)) for s in graphs for pct in percentages
             if round(s * pct / 100) + 64 <= MAX_LEN]
    return measure_cases(llm, graphs, rounds, seed, batch, cases)


def measure_cases(llm, graphs, rounds, seed, batch, cases):
    """交替测相同请求。每个测试点依次给出桶、目标百分比和实际填充数。"""
    # 每次只允许选一个桶。放宽比例限制，避免把 Eager 回退错算成图重放。
    rng = Random(seed)
    routes = {s: PaddedPrefill(llm.model_runner, {s: graph}, 1.0, batch=batch) for s, graph in graphs.items()}
    cases = list(cases)
    rows = []
    for r in range(-2, rounds):
        rng.shuffle(cases)
        for size, pct, padding in cases:
            total = size - padding
            counts = sweep_counts(total, batch)
            prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
            times, outputs = {}, {}
            order = ("eager", "graph") if r % 2 == 0 else ("graph", "eager")
            before = graphs[size].replays
            for mode in order:
                route = routes[size] if mode == "graph" else None
                times[mode], outputs[mode] = trial(llm, prompts, route)
            if outputs["graph"] != outputs["eager"] or graphs[size].replays != before + 1:
                raise AssertionError((size, counts, r, outputs))
            if r >= 0:
                rows.append(dict(bucket=size, target_pct=pct, total=total, padding=padding,
                                 ratio=padding/size, pair=r+1, first=order[0], eager_ms=times["eager"],
                                 graph_ms=times["graph"], saved_ms=times["eager"]-times["graph"]))
    return rows


def summarize(rows):
    summary = []
    for size, pct in sorted({(r["bucket"], r["target_pct"]) for r in rows}):
        group = [r for r in rows if r["bucket"] == size and r["target_pct"] == pct]
        times = {key: median(r[key] for r in group) for key in ("eager_ms", "graph_ms", "saved_ms")}
        summary.append(dict(bucket=size, target_pct=pct, total=group[0]["total"], ratio=group[0]["ratio"],
                            pairs=len(group), graph_wins=sum(r["saved_ms"] > 0 for r in group), **times))
    return summary


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    batch, sizes = (LARGE_BATCH, LARGE_SIZES) if args.large else (BATCH, SIZES)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=batch, max_num_batched_tokens=max(sizes),
              max_model_len=1024, decode_first=True, num_kvcache_blocks=max(16, 2*batch), enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        print(torch.cuda.get_device_name(), args.model, torch.__version__, args)
        graphs = {s: DynamicHeadGraph(llm.model_runner, batch, s) for s in sizes}
        checks = check_large(llm, graphs) if args.large else check_padding(llm, graphs)
        save(args.output / "validation.csv", checks)
        print("exact hidden, KV, logits, sampled tokens", len(checks))
        if args.large:
            percentages = range(0, 21, 2)
        else:
            routes = check_routing(llm, graphs, args.max_padding_ratio)
            save(args.output / "routing.csv", routes)
            print("verified routes", [r["path"] for r in routes])
            graphs = {s: graphs[s] for s in (512, 896)}
            percentages = PERCENTAGES
        rows = sweep(llm, graphs, args.rounds, args.seed, batch, percentages)
        save(args.output / "rounds.csv", rows)
        summary = summarize(rows)
        save(args.output / "summary.csv", summary)
        for r in summary:
            print("{bucket} {target_pct:2}%  eager {eager_ms:.3f}  graph {graph_ms:.3f}  "
                  "saved {saved_ms:+.3f} ms  wins {graph_wins}/{pairs}".format(**r))
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--large", action="store_true", help="改测 32 条请求，桶大小 2048、3072、4096")
    parser.add_argument("--max-padding-ratio", type=float, default=0.2, help="只控制多桶选图对照")
    parser.add_argument("--rounds", type=int, default=30, help="每个形状的计时对数，另预热两对")
    parser.add_argument("--seed", type=int, default=94)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(".cache/day28/padding-large" if args.large else ".cache/day28/padding")
    if not 0 <= args.max_padding_ratio <= 1 or args.rounds <= 0 or args.rounds % 2:
        parser.error("填充比例需在 [0, 1] 内，计时对数需为正偶数")
    main(args)
