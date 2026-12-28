"""V16 实验。按每个 Prefill 桶的有效命中次数决定何时捕获。"""
import argparse
import atexit
from collections import Counter
from pathlib import Path
from random import Random
from statistics import median

import torch

from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.lazy_prefill import LazyPrefill, check_live_page, pool_mib
from experiments.w8a8_dispatch.profile_padding import trial
from nanovllm import LLM


def workload():
    # 896 和 2048 各出现 13 次。256、1024 各一次，768 两次。
    yield (256, 256, 384), 896
    yield (80, 80, 96), 256
    yield (100, 250, 450), None  # 800 补到 896 时，末条超过 512
    yield (200, 300, 300), 896
    yield (256, 256, 256), 768
    yield (64,) * 32, 2048
    yield (300, 300, 296), 896
    yield (256, 256, 256), 768
    yield (64,) * 32, 2048
    yield (300, 300, 424), 1024
    yield (64,) * 32, 2048
    for _ in range(10):
        yield (256, 256, 384), 896
        yield (64,) * 32, 2048


def compare(llm, route, threshold):
    rng = Random(116)
    expected_hits = Counter()
    rows = []
    for step, (counts, size) in enumerate(workload(), 1):
        batch, total = len(counts), sum(counts)
        group = route.routes[batch]
        limit = group.padding_limits.get(size)
        eligible = limit is not None and size - total <= limit
        key = (batch, size)
        if eligible:
            expected_hits[key] += 1
        expected = eligible and expected_hits[key] >= threshold

        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        before = {k: g.replays for k, g in route.graphs().items()}
        eager_ms, ref = trial(llm, prompts, None, max_tokens=4)
        ttft_ms, actual = trial(llm, prompts, route, max_tokens=4)
        graphs = route.graphs()
        hits = {(b, s): n for b, group in route.routes.items() for s, n in group.hits.items()}
        replays = {k: g.replays - before.get(k, 0) for k, g in graphs.items()}
        replays = {k: n for k, n in replays.items() if n}
        if ref != actual or hits != expected_hits or replays != ({key: 1} if expected else {}):
            raise AssertionError((step, counts, hits, expected_hits, replays))
        if set(graphs) != {k for k, n in expected_hits.items() if n >= threshold}:
            raise AssertionError(f"第 {step} 步的已捕获图集合不符")

        action = "wait" if eligible else "fallback"
        if expected:
            action = "reuse" if key in before else "capture"
        rows.append(dict(step=step, batch=batch, total=total, bucket=size, action=action,
                         hit=expected_hits[key] if eligible else None, graphs=len(graphs),
                         ttft_ms=ttft_ms, eager_ms=eager_ms))
    return rows


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=32, max_num_batched_tokens=4096,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=64, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        route = LazyPrefill(llm.model_runner, args.cache_dir, args.rounds,
                            capture_threshold=args.capture_threshold)
        print(f"V14 records {route.cached}, capture at hit {args.capture_threshold}")
        rows = compare(llm, route, args.capture_threshold)
        summary = dict(threshold=args.capture_threshold, batches=len(rows),
                       graphs=len(route.graphs()), pool_mib=pool_mib(route),
                       capture_ms=sum(sum(g.capture_ms.values()) for g in route.routes.values()),
                       ttft_sum_ms=sum(r["ttft_ms"] for r in rows))
        save(args.output / "steps.csv", rows)
        save(args.output / "summary.csv", [summary])
        print(summary)
        for size in (896, 2048):
            group = [r for r in rows if r["bucket"] == size and r["hit"]]
            if group:
                times = [round(r["ttft_ms"], 2) for r in group[:3]]
                later = [r["ttft_ms"] for r in group[3:] if r["action"] == "reuse"]
                print(size, "first three TTFT (ms)", times, "later median", median(later) if later else None)

        if args.verify_live:
            # 512 未在计时请求中出现。让它刚好在旧请求保留 KV 时达到阈值。
            for _ in range(args.capture_threshold - 1):
                trial(llm, [[11]*128, [22]*176, [33]*208], route)
            check_live_page(llm, route)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--capture-threshold", type=int, default=3, help="第几次有效命中时捕获，1 等同 V15")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-live", action="store_true", help="计时结束后额外检查进行中请求的 KV")
    args = parser.parse_args()
    if args.capture_threshold < 1 or args.rounds < 4 or args.rounds % 2:
        parser.error("建图阈值应为正整数，标定对数应为不小于 4 的偶数")
    if args.output is None:
        args.output = Path(".cache/day28/v16") / f"hit-{args.capture_threshold}"
    main(args)
