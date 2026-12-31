"""V21 单卡端到端对照。共用 Decode 路径，分别测 Prefill Eager、按图数及按显存淘汰的 LRU。"""
import argparse
import atexit
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from bench_kv_attention import TEXTS
from bench_online import run_requests, summarize
from nanovllm.engine import graph_cache
from experiments.w8a8_dispatch import lazy_prefill as lazy
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.budget_prefill import BATCHES, TRACE
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler

MODES = ("eager", "v19", "v20")
ADAPTIVE_MODES = ("eager", "v20", "adaptive", "v22")
SCENARIOS = ("online_cold", "online_repeat", "churn", "hot")
# 每个波次包含短问答、长上下文与集中到达的 32 个请求，单位为毫秒。
WAVE = ((0, BATCHES["C"]), (10, (768, 96)), (28, (32, 64, 128, 192)),
        (51, BATCHES["A"]), (68, (640,)), (110, BATCHES["B"]), (160, (48, 208)))
CONFIG = dict(linear_backend="w8a8", max_num_seqs=32, max_num_batched_tokens=4096,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=128, enforce_eager=False)


def workload(tokenizer, scenario):
    """一次生成各模式共用的已分词输入。每条不同的编号避免跨请求前缀复用。"""
    if scenario.startswith("online"):
        groups = [[(250*wave + ms, n) for wave in range(3) for ms, lengths in WAVE for n in lengths]]
    else:
        labels = TRACE if scenario == "churn" else "CB" * 6
        groups = [[(0, n) for n in BATCHES[label]] for label in labels]
    documents = [tokenizer.encode(text, add_special_tokens=False) for text in TEXTS.values()]
    batches = []
    index = 0
    for group in groups:
        prompts, params, arrivals = [], [], []
        for ms, length in group:
            prefix = tokenizer.encode(f"请求 {index:04d}\n", add_special_tokens=False)
            body = documents[index % len(documents)]
            if len(prefix) >= length:
                raise ValueError("输入长度不足以保留唯一编号")
            prompts.append((prefix + body * (length // len(body) + 1))[:length])
            params.append(SamplingParams(temperature=0, max_tokens=(8, 16, 24)[index % 3], ignore_eos=True))
            arrivals.append(ms)
            index += 1
        batches.append((prompts, params, arrivals))
    return batches


def metrics(reports):
    # 闭环组各自从 0 计时，只累计各组服务时间。在线组只有一条时间线，包含空闲间隔。
    requests = [r for report in reports for r in report["requests"]]
    steps = [s for report in reports for s in report["steps"]]
    if any(len(r["token_ids"]) != r["max_tokens"] for r in requests):
        raise AssertionError("输出长度不匹配")
    summary = summarize(requests)
    duration = sum(report["summary"]["duration_ms"] for report in reports)
    latency = summary["latency_ms"]
    return dict(requests=len(requests), input_tokens=sum(r["input_tokens"] for r in requests),
                output_tokens=summary["output_tokens"], duration_ms=duration,
                tok_s=summary["output_tokens"] * 1000 / duration,
                ttft_p50=latency["ttft"]["p50"], ttft_p95=latency["ttft"]["p95"],
                ttft_p99=latency["ttft"]["p99"], tpot_p50=latency["tpot"]["p50"],
                e2e_p95=latency["e2e"]["p95"], itl_p95=latency["itl"]["p95"],
                prefill_steps=sum(s["prefill_tokens"] > 0 and not s["decode_tokens"] for s in steps),
                mixed_steps=sum(s["prefill_tokens"] > 0 and s["decode_tokens"] > 0 for s in steps),
                preemptions=sum(s["preemptions"] for s in steps))


def observed_graph(stats):
    """只追踪标量。已经被 LRU 淘汰的图也要计入捕获次数和实际重放次数。"""
    class ObservedGraph(graph_cache.DynamicHeadGraph):
        def __init__(self, *args):
            start = perf_counter()
            super().__init__(*args)
            stats["capture_ms"] += (perf_counter() - start) * 1000
            stats["captures"] += 1

        def __call__(self, *args, **kwargs):
            before = self.replays
            result = super().__call__(*args, **kwargs)
            if self.replays > before:
                stats["first" if before == 0 else "reuse"] += 1
            return result
    return ObservedGraph


def run_mode(llm, mode, batches, scenarios):
    runner = llm.model_runner
    route = None
    adaptive = mode in ("adaptive", "v22")
    if adaptive:
        from experiments.w8a8_dispatch.adaptive_prefill import AdaptivePrefill
        route = AdaptivePrefill(runner, mixed=mode == "v22")
    elif mode != "eager":
        options = dict(max_graphs=2) if mode == "v19" else dict(memory_budget_mib=300, memory_limit_mib=330)
        route = lazy.LazyPrefill(runner, eviction_policy="lru", **options)
    stats = route.stats if adaptive else Counter()
    results = {}
    router = patch.object(runner, "run", route) if route is not None else nullcontext()
    observer = nullcontext() if adaptive else patch.object(graph_cache, "DynamicHeadGraph", observed_graph(stats))
    with router, observer:
        if scenarios == ("hot",):
            # 先跑一轮 C、B 让两个桶常驻。预热也为 Eager 执行，排除在计时外。
            with patch.object(llm, "scheduler", Scheduler(runner.config)):
                for inputs in batches[:2]:
                    run_requests(llm, *inputs)
        for scenario in scenarios:
            stats.clear()
            if adaptive:
                route.events.clear()
            evictions = route.cache.evictions if route else 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            # 重置前缀和 KV 分配状态。online_repeat 只继承上一轮的图、历史及 LRU 顺序。
            with patch.object(llm, "scheduler", Scheduler(runner.config)):
                reports = [run_requests(llm, *inputs) for inputs in batches]
            torch.cuda.synchronize()
            row = metrics(reports)
            if adaptive:
                reports[0]["captures"] = list(route.events)
                stats["captures"] = stats["mixed_captures"] + stats["pure_captures"]
                stats["reuse"] = stats["mixed_replays"] + stats["pure_replays"] - stats["captures"]
                if stats["reuse"] < 0 or stats["mixed_replays"] > row["mixed_steps"]:
                    raise AssertionError("混合图重放计数异常")
                replays = stats["pure_replays"]
            else:
                replays = stats["first"] + stats["reuse"]
            if replays > row["prefill_steps"] or (not adaptive and stats["first"] != stats["captures"]):
                raise AssertionError("Prefill 图实际重放次数异常")
            row.update(captures=stats["captures"], capture_ms=stats["capture_ms"], reuse=stats["reuse"],
                       evictions=route.cache.evictions-evictions if route else 0,
                       final_pool_mib=lazy.pool_mib(route) if route else 0,
                       peak_reserved_mib=torch.cuda.max_memory_reserved()/lazy.MIB)
            row.update(pure_replays=replays, mixed_replays=stats["mixed_replays"],
                       mixed_captures=stats["mixed_captures"], first_batch_ms=reports[0]["requests"][0]["ttft"])
            results[scenario] = row, reports
    return results


def mismatches(reference, actual):
    def outputs(reports):
        return [r["token_ids"] for report in reports for r in report["requests"]]
    return [i for i, (a, b) in enumerate(zip(outputs(reference), outputs(actual), strict=True)) if a != b]


def arrivals_by_step(report):
    """还原每次 step 开始前已经完成入队的请求，剔除计时快慢引起的分批差异。"""
    requests = report["requests"]
    pending = sorted(range(len(requests)), key=lambda i: (requests[i]["arrival_ms"], i))
    groups = []
    pos = 0
    for step in report["steps"]:
        start = pos
        while pos < len(pending) and requests[pending[pos]]["enqueued_ms"] <= step["start_ms"]:
            pos += 1
        groups.append(pending[start:pos])
    if pos != len(pending):
        raise AssertionError("有请求没有对应的入队轮次")
    return groups


def replay_eager(llm, inputs, report):
    """计时外用 Eager 复现本轮调度。逐步核对工作量和产出 token 的请求，再逐请求比对内容。"""
    prompts, params, _ = inputs
    requests = report["requests"]
    seqs = {}
    with patch.object(llm, "scheduler", Scheduler(llm.model_runner.config)):
        for ids, step in zip(arrivals_by_step(report), report["steps"], strict=True):
            for i in ids:
                seqs[i] = llm.add_request(prompts[i], params[i])
            _, prefill, decode = llm.step()
            if (prefill, decode) != (step["prefill_tokens"], step["decode_tokens"]):
                raise AssertionError(("重放时调度量不同", step["step"]))
            for i, seq in seqs.items():
                expected = sum(t <= step["end_ms"] for t in requests[i]["token_times"])
                if seq.num_completion_tokens != expected:
                    raise AssertionError(("重放时请求进度不同", step["step"], i))
        if not llm.is_finished() or len(seqs) != len(prompts):
            raise AssertionError("重放未完成")
    return {i: seq.completion_token_ids for i, seq in seqs.items()
            if seq.completion_token_ids != requests[i]["token_ids"]}


def aggregate(rows, modes=MODES):
    """各轮先独立计算分位数，然后取跨轮中位数。保留每轮明细以便检查离散程度。"""
    result = []
    for scenario in SCENARIOS:
        for mode in modes:
            subset = [r for r in rows if r["scenario"] == scenario and r["mode"] == mode]
            skip = {"scenario", "mode", "round", "position", "mismatches", "fixed_mismatches"}
            values = {k: median(r[k] for r in subset) for k in subset[0] if k not in skip}
            result.append(dict(scenario=scenario, mode=mode, rounds=len(subset),
                               mismatches=sum(r["mismatches"] for r in subset),
                               fixed_mismatches=sum(r["fixed_mismatches"] for r in subset), **values))
    return result


def main(args):
    modes = ADAPTIVE_MODES if args.adaptive else MODES
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, **CONFIG)
    atexit.unregister(llm.exit)
    try:
        meta = dict(model=args.model, gpu=torch.cuda.get_device_name(), torch=torch.__version__, config=CONFIG,
                    rounds=args.rounds, modes=modes, wave=WAVE, trace=TRACE)
        print(meta)
        (args.output / "config.json").write_text(json.dumps(meta, indent=2))
        cases = [(("online_cold", "online_repeat"), workload(llm.tokenizer, "online")),
                 (("churn",), workload(llm.tokenizer, "churn")), (("hot",), workload(llm.tokenizer, "hot"))]
        # 先用未计时的 Eager 请求预热引擎与算子。每个被测模式独立创建 Prefill 缓存。
        for inputs in cases[1][1]:
            run_requests(llm, inputs[0], SamplingParams(temperature=0, max_tokens=2, ignore_eos=True))
        rows = []
        for i in range(args.rounds):
            order = modes[i % len(modes):] + modes[:i % len(modes)]
            for scenarios, batches in cases:
                trials = {}
                for mode in order:
                    trials[mode] = run_mode(llm, mode, batches, scenarios)
                    for scenario, (row, _) in trials[mode].items():
                        print(i+1, scenario, mode, {k: round(row[k], 2) for k in (
                            "ttft_p50", "ttft_p95", "tok_s", "captures", "reuse", "mixed_steps", "mixed_replays")})
                for scenario in scenarios:
                    reference = trials["eager"][scenario][1]
                    for pos, mode in enumerate(order, 1):
                        row, reports = trials[mode][scenario]
                        if not scenario.startswith("online") and any(
                            [s["prefill_tokens"] for s in a["steps"]] != [s["prefill_tokens"] for s in b["steps"]]
                            or [s["decode_tokens"] for s in a["steps"]] != [s["decode_tokens"] for s in b["steps"]]
                            for a, b in zip(reference, reports, strict=True)
                        ):
                            raise AssertionError("闭环对照的调度不一致")
                        bad = mismatches(reference, reports)
                        rows.append(dict(scenario=scenario, mode=mode, round=i+1, position=pos,
                                         mismatches=len(bad), **row))
                        raw = dict(mismatches=bad, reports=reports)
                        (args.output / f"{i+1}_{scenario}_{mode}.json").write_text(json.dumps(raw))
                        if bad:
                            print("与同轮 Eager 不同的请求", mode, scenario, bad)
                save(args.output / "rounds.csv", rows)
        # 等计时全部完成再做确定性复核，保留两种口径下的差异。
        for row in rows:
            if not row["scenario"].startswith("online"):
                row["fixed_mismatches"] = row["mismatches"]
                continue
            path = args.output / f"{row['round']}_{row['scenario']}_{row['mode']}.json"
            raw = json.loads(path.read_text())
            bad = replay_eager(llm, cases[0][1][0], raw["reports"][0])
            raw["fixed_mismatches"] = bad
            path.write_text(json.dumps(raw))
            row["fixed_mismatches"] = len(bad)
            print("同调度 Eager 复核", path.name, "差异", len(bad))
        save(args.output / "rounds.csv", rows)
        save(args.output / "summary.csv", aggregate(rows, modes))
        if any(r["fixed_mismatches"] for r in rows):
            raise AssertionError("相同调度下存在输出差异，请检查逐请求记录")
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--adaptive", action="store_true", help="V22 对照 Eager、V20、动态建图及动态建图加混合图")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(".cache/day28/v22" if args.adaptive else ".cache/day28/v21")
    if args.rounds is None:
        args.rounds = len(ADAPTIVE_MODES if args.adaptive else MODES)
    if args.rounds < 1:
        parser.error("轮数必须为正整数")
    main(args)
