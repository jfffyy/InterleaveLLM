"""V18/V19 单卡串行实验。验证 Prefill 图的 FIFO 和 LRU 淘汰与重新捕获。"""
import argparse
import atexit
from collections import Counter
from pathlib import Path
from random import Random
from weakref import ref

import torch

from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.lazy_prefill import LazyPrefill, check_live_page
from experiments.w8a8_dispatch.profile_padding import trial
from nanovllm import LLM

COUNTS = {"A": (256, 256, 384), "B": (64,) * 32, "C": (80, 80, 96)}
KEYS = {label: (len(counts), sum(counts)) for label, counts in COUNTS.items()}
TRACE = "AAABBBACCCAAAC"
THRESHOLD = 3
SHORT_TRACE = "ABACACAC"


def pool_sizes(live, retired):
    # 直接检查分配器中所有曾出现的池，不只统计路由器字典里还看得到的图。
    segments = torch.cuda.memory_snapshot()

    def mib(handles):
        return sum(s["total_size"] for s in segments if s["segment_pool_id"] in handles) / 2**20

    return mib(live), mib(retired)


def compare(llm, args, capacity, *, policy="fifo", trace=TRACE, threshold=THRESHOLD):
    now = 0
    route = LazyPrefill(llm.model_runner, args.cache_dir, args.rounds, capture_threshold=threshold,
                        window_seconds=60, clock=lambda: now, max_graphs=capacity, eviction_policy=policy)
    mode = "unlimited" if capacity is None else policy
    rng = Random(118)
    queue, rows = [], []
    pending = Counter()
    retired = set()
    for now, name in enumerate(trace, 1):
        counts = COUNTS[name]
        batch, size = KEYS[name]
        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        _, expected_tokens = trial(llm, prompts, None, max_tokens=4)
        # 每步间隔一秒，整条轨迹都在 60 秒窗口内。用列表独立模拟期望队列。
        victim = None
        action = "eager"
        if name in queue:
            action = "reuse"
            if policy == "lru":
                # 只在实验对照中线性查找，实际缓存通过 OrderedDict 定位。
                queue.remove(name)
                queue.append(name)
        elif route.routes[batch].padding_limits[size] is not None:
            pending[name] += 1
            if pending[name] == threshold:
                if capacity is not None and len(queue) == capacity:
                    victim = queue.pop(0)
                queue.append(name)
                pending[name] = 0
                action = "capture"

        # 强引用会延长旧图寿命。只保存计数、弱引用与池 ID。
        before = {k: (g.replays, ref(g), g.graph.pool()) for k, g in route.graphs().items()}
        elapsed, tokens = trial(llm, prompts, route, max_tokens=4)
        after = {k: (g.replays, g.graph.pool()) for k, g in route.graphs().items()}
        keys = [KEYS[label] for label in queue]
        if expected_tokens != tokens or list(route.cache.order) != keys or set(after) != set(keys):
            raise AssertionError((now, name, keys, list(route.cache.order)))
        for key, (replays, _) in after.items():
            prior = before[key][0] if key in before else 0
            if replays != prior + int(key == KEYS[name]):
                raise AssertionError((now, key, replays, prior))
        if victim is not None:
            _, weak_graph, pool = before[KEYS[victim]]
            if weak_graph() is not None:
                raise AssertionError(f"旧图 {victim} 仍有强引用")
            retired.add(pool)
        live = {pool for _, pool in after.values()}
        current_mib, retired_mib = pool_sizes(live, retired - live)
        if live and not current_mib:
            raise RuntimeError("当前分配器无法统计图私有池")
        rows.append(dict(mode=mode, trace=trace, threshold=threshold, step=now, request=name, action=action, victim=victim,
                         queue="".join(queue), live_mib=current_mib, retired_mib=retired_mib, ttft_ms=elapsed))
        if victim:
            print(f"{mode} step {now}: evict {victim}, queue {queue}, retired pools {retired_mib:.1f} MiB")

    summary = dict(mode=mode, trace=trace, threshold=threshold, capacity=capacity, batches=len(rows), graphs=len(queue),
                   reuses=sum(r["action"] == "reuse" for r in rows),
                   captures=sum(r["action"] == "capture" for r in rows), evictions=route.cache.evictions,
                   final_mib=rows[-1]["live_mib"], peak_step_mib=max(r["live_mib"] for r in rows),
                   max_retired_mib=max(r["retired_mib"] for r in rows))
    print(summary)
    if args.verify_live:
        for _ in range(threshold - 1):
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
        cases = [(None, "fifo", TRACE, THRESHOLD), (args.max_graphs, "fifo", TRACE, THRESHOLD)]
        if args.compare_lru:
            cases = [(args.max_graphs, policy, trace, threshold)
                     for trace, threshold in ((SHORT_TRACE, 1), (TRACE, THRESHOLD))
                     for policy in ("fifo", "lru")]
        steps, summaries = [], []
        for capacity, policy, trace, threshold in cases:
            rows, summary = compare(llm, args, capacity, policy=policy, trace=trace, threshold=threshold)
            steps.extend(rows)
            summaries.append(summary)
        save(args.output / "steps.csv", steps)
        save(args.output / "summary.csv", summaries)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--max-graphs", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-lru", action="store_true", help="同容量对比 FIFO 和 LRU，分别测首次和第三次建图")
    parser.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(".cache/day28/v19" if args.compare_lru else ".cache/day28/v18")
    if args.max_graphs < 1 or args.rounds < 4 or args.rounds % 2:
        parser.error("容量必须是正整数，标定对数应为不小于 4 的偶数")
    main(args)
