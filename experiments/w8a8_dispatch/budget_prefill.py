"""V20 单卡实验。在相同的 Prefill 批次上对照按图数和按显存淘汰的 LRU。"""
import argparse
import atexit
from pathlib import Path
from random import Random
from weakref import ref

import torch

from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.fifo_prefill import COUNTS, pool_sizes
from experiments.w8a8_dispatch.lazy_prefill import MIB, LazyPrefill, check_live_page
from experiments.w8a8_dispatch.profile_padding import trial
from nanovllm import LLM

BATCHES = {**COUNTS, "S": (128, 176, 208), "D": (96,) * 32}
LABELS = {(len(ns), sum(ns)): label for label, ns in BATCHES.items()}
# A 的复用改变淘汰顺序。B 需要腾出多个位置，S 探测软预算，D 探测单图越界。
TRACE = "ACABSBACDBCB"


def run_case(llm, args, name, **options):
    route = LazyPrefill(llm.model_runner, args.cache_dir, args.rounds, eviction_policy="lru", **options)
    cache = route.cache
    rng = Random(120)
    rows = []
    retired = set()
    for step, label in enumerate(TRACE, 1):
        counts = BATCHES[label]
        key = (len(counts), sum(counts))
        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        _, expected = trial(llm, prompts, None, max_tokens=4)
        # 只记录旧图的弱引用，避免测量代码影响图的生命周期。
        before = {k: (ref(g), g.graph.pool(), g.replays) for k, g in route.graphs().items()}
        order = list(cache.order)
        estimate = source = ""
        if cache.memory_budget is not None and key not in before:
            estimate = round(cache.estimate_memory(*key) / MIB, 3)
            source = "history" if key in cache.memory_history else "estimate"
        elapsed, tokens = trial(llm, prompts, route, max_tokens=4)
        after = {k: (g.graph.pool(), g.replays) for k, g in route.graphs().items()}
        if tokens != expected or set(cache.order) != set(after):
            raise AssertionError((name, step, "输出或缓存键不一致"))
        for k, (_, replays) in after.items():
            prior = before[k][2] if k in before else 0
            if replays != prior + int(k == key):
                raise AssertionError((name, step, k, "重放次数不符"))

        victims = [k for k in order if k not in after]
        if victims != order[:len(victims)]:
            raise AssertionError((name, step, "没有按 LRU 顺序释放"))
        for k in victims:
            if before[k][0]() is not None:
                raise AssertionError((name, step, k, "旧图仍有强引用"))
            retired.add(before[k][1])
        expected_order = [k for k in order if k in after and k != key]
        if key in after:
            expected_order.append(key)
        if expected_order != list(cache.order):
            raise AssertionError((name, step, "LRU 顺序不符"))

        live = {pool for pool, _ in after.values()}
        current_mib, retired_mib = pool_sizes(live, retired - live)
        if live and not current_mib:
            raise RuntimeError("当前分配器无法统计图私有池")
        if cache.memory_budget is not None:
            if cache.used_memory != current_mib * MIB or cache.used_memory > cache.memory_limit:
                raise AssertionError((name, step, "私有池快照与缓存记账不符或超过触发线"))
        if key not in after:
            action = "eager"
            reason = "disabled" if route.routes[key[0]].padding_limits[key[1]] is None else cache.last_skip
            if reason not in ("disabled", "oversize", "oversize_actual"):
                raise AssertionError((name, step, "非预期回退", reason))
        else:
            action = "reuse" if key in before else "capture"
            reason = ""
        rows.append(dict(mode=name, step=step, request=label, action=action, reason=reason,
                         source=source, estimate_mib=estimate,
                         victims="".join(LABELS[k] for k in victims),
                         queue="".join(LABELS[k] for k in cache.order),
                         live_mib=current_mib, retired_mib=retired_mib, ttft_ms=elapsed))

    if sum(len(r["victims"]) for r in rows) != cache.evictions:
        raise AssertionError("淘汰计数不一致")
    summary = dict(mode=name, trace=TRACE, budget_mib=options.get("memory_budget_mib", ""),
                   limit_mib=cache.memory_limit / MIB if cache.memory_limit else "",
                   batches=len(rows), requests=sum(len(BATCHES[c]) for c in TRACE),
                   captures=sum(r["action"] == "capture" for r in rows),
                   reuses=sum(r["action"] == "reuse" for r in rows),
                   eager=sum(r["action"] == "eager" for r in rows),
                   evictions=cache.evictions, peak_step_mib=max(r["live_mib"] for r in rows),
                   final_mib=rows[-1]["live_mib"], max_retired_mib=max(r["retired_mib"] for r in rows))
    print(summary)
    if args.verify_live:
        check_live_page(llm, route)
    return rows, summary


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=32, max_num_batched_tokens=4096,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=64, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        cases = [("count", dict(max_graphs=2)),
                 ("budget", dict(memory_budget_mib=args.budget_mib, memory_limit_mib=args.limit_mib))]
        steps, summaries = [], []
        for name, options in cases:
            rows, summary = run_case(llm, args, name, **options)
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
    parser.add_argument("--budget-mib", type=int, default=300)
    parser.add_argument("--limit-mib", type=int, help="触发回收的阈值，默认是目标预算的 110%")
    parser.add_argument("--output", type=Path, default=Path(".cache/day28/v20"))
    parser.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()
    if args.rounds < 4 or args.rounds % 2 or args.budget_mib < 1:
        parser.error("预算必须为正整数，标定对数应为不小于 4 的偶数")
    if args.limit_mib is not None and args.limit_mib < args.budget_mib:
        parser.error("触发线应大于等于目标预算")
    main(args)
