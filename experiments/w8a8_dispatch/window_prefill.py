"""V17 单卡实验。重放同一条请求时间线，比较累计命中与滑动窗口。"""
import argparse
import atexit
from collections import defaultdict
from math import isfinite
from pathlib import Path
from random import Random

import torch

from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.lazy_prefill import LazyPrefill, check_live_page, pool_mib
from experiments.w8a8_dispatch.profile_padding import trial
from nanovllm import LLM


DAY = 86400
# 模拟到达秒数、各条请求的真实长度、预期候选桶。时间只用于判定频率。
TRACE = (
    (0, (80, 80, 96), 256),
    (0, (256, 256, 384), 896),
    (1, (64,) * 32, 2048),
    (30, (200, 300, 300), 896),
    (45, (100, 250, 450), None),  # 450 + 96 超过单条上限
    (60, (300, 300, 296), 896),
    (61, (256, 256, 384), 896),
    (62, (64,) * 32, 2048),
    (124, (64,) * 32, 2048),
    (14 * DAY, (80, 80, 96), 256),
    (29 * DAY, (80, 80, 96), 256),
    (29 * DAY, (256, 256, 384), 896),
)


def compare(llm, args, window):
    now = 0
    route = LazyPrefill(llm.model_runner, args.cache_dir, args.rounds,
                        capture_threshold=args.capture_threshold, window_seconds=window, clock=lambda: now)
    mode = "cumulative" if window is None else "window"
    rng = Random(117)
    history = defaultdict(list)
    rows = []
    for now, counts, size in TRACE:
        batch, total = len(counts), sum(counts)
        group = route.routes[batch]
        limit = group.padding_limits.get(size)
        eligible = limit is not None and size - total <= limit
        key = (batch, size)
        before = {k: g.replays for k, g in route.graphs().items()}
        # 对照算法每次完整扫描记录，独立校验路由器的队列实现。
        recent = None
        if eligible:
            history[key].append(now)
            recent = sum(window is None or now - t < window for t in history[key])
        replay = eligible and (key in before or recent >= args.capture_threshold)
        action = "eager" if eligible else "fallback"
        if replay:
            action = "reuse" if key in before else "capture"

        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        _, ref = trial(llm, prompts, None, max_tokens=4)
        elapsed, actual = trial(llm, prompts, route, max_tokens=4)
        graphs = route.graphs()
        hits = {(b, s): v for b, r in route.routes.items() for s, v in r.hits.items()}
        replays = {k: g.replays - before.get(k, 0) for k, g in graphs.items()}
        if (actual != ref or hits != {k: len(v) for k, v in history.items()}
                or {k: n for k, n in replays.items() if n} != ({key: 1} if replay else {})
                or set(graphs) != set(before).union([key] if replay else [])):
            raise AssertionError((mode, now, counts, action, hits, replays))
        rows.append(dict(mode=mode, time_s=now, batch=batch, total=total, bucket=size,
                         recent=recent, action=action, graphs=len(graphs), ttft_ms=elapsed))
    summary = dict(mode=mode, window_s=window, threshold=args.capture_threshold, cached=route.cached,
                   batches=len(rows), graphs=len(route.graphs()), pool_mib=pool_mib(route))
    print(summary)
    if args.verify_live:
        # 计时外的 512 桶。不同请求可以在同一个时刻命中，参与同一窗口。
        for _ in range(args.capture_threshold - 1):
            trial(llm, [[11]*128, [22]*176, [33]*208], route)
        check_live_page(llm, route)
    return rows, summary


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=32, max_num_batched_tokens=4096,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=64, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        baseline, first = compare(llm, args, None)
        windowed, second = compare(llm, args, args.window_seconds)
        save(args.output / "steps.csv", baseline + windowed)
        save(args.output / "summary.csv", [first, second])
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--capture-threshold", type=int, default=3)
    parser.add_argument("--window-seconds", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=Path(".cache/day28/v17"))
    parser.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()
    if not isfinite(args.window_seconds) or args.window_seconds <= 0 or args.capture_threshold < 1:
        parser.error("窗口必须是有限正数，建图阈值必须是正整数")
    if args.rounds < 4 or args.rounds % 2:
        parser.error("标定对数应为不小于 4 的偶数")
    main(args)
