"""在本地引擎回放请求，测量每次 step 返回时可见的输出时间。"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np


def calculate_metrics(arrival_ms, token_times):
    """计算单个请求的延迟指标，单位为毫秒（ms）。

    arrival_ms 是请求到达时刻，token_times 按顺序记录每个输出 token 的生成时刻。
    两者共用同一个计时起点。
    """
    if not token_times:
        raise ValueError("至少需要一个输出 token 的时间戳")

    # TTFT（Time to First Token，首 token 延迟）
    ttft = token_times[0] - arrival_ms

    # E2E（End-to-End Latency，端到端延迟）
    e2e = token_times[-1] - arrival_ms

    # TPOT（Time per Output Token，后续 token 平均耗时）
    tpot = (
        (token_times[-1] - token_times[0]) / (len(token_times) - 1)
        if len(token_times) > 1
        else None
    )

    # ITL（Inter-Token Latency，相邻 token 延迟）
    itl = [
        token_times[i] - token_times[i - 1]
        for i in range(1, len(token_times))
    ]
    return {
        "ttft": ttft,
        "e2e": e2e,
        "tpot": tpot,
        "itl": itl
    }


def summarize_latencies(samples):
    """引擎回放和 HTTP 压测使用相同的分位数算法。"""
    latency_ms = {}
    for name, values in samples.items():
        # 只生成一个 token 的请求没有 TPOT 和 ITL，不能按 0 ms 参与统计。
        latency_ms[name] = None
        if values:
            p50, p95, p99 = np.percentile(values, [50, 95, 99]).tolist()
            latency_ms[name] = dict(count=len(values), mean=sum(values) / len(values),
                                    p50=p50, p95=p95, p99=p99)
    return latency_ms


def summarize(requests):
    """TTFT、TPOT、E2E 按请求统计，ITL 汇总所有相邻 token 间隔。"""
    duration_ms = max(r["finish_ms"] for r in requests) - min(r["arrival_ms"] for r in requests)
    total = sum(len(r["token_times"]) for r in requests)
    latency_ms = summarize_latencies({
        "ttft": [r["ttft"] for r in requests],
        "e2e": [r["e2e"] for r in requests],
        "tpot": [r["tpot"] for r in requests if r["tpot"] is not None],
        "itl": [gap for r in requests for gap in r["itl"]],
    })
    return {
        "output_tokens": total,
        "duration_ms": duration_ms,
        "throughput_tok_s": total * 1000 / duration_ms if duration_ms > 0 else None,
        "latency_ms": latency_ms,
    }


def run_requests(llm, prompts, sampling_params, arrival_ms=None, *, after_tokens=None):
    """默认所有请求同时到达。可按输入顺序分别指定采样参数和计划到达时间。"""
    if not llm.is_finished():
        raise ValueError("请在引擎空闲时开始测试")
    n = len(prompts)
    if after_tokens is not None and arrival_ms is not None:
        raise ValueError("按生成进度和按时间到达不能同时使用")
    if arrival_ms is None:
        arrival_ms = [0] * n
    if not isinstance(sampling_params, (list, tuple)):
        sampling_params = [sampling_params] * n
    if not n or len(arrival_ms) != n or len(sampling_params) != n:
        raise ValueError("请求不能为空，且每条请求需要对应的到达时间和采样参数")
    if any(t < 0 or not math.isfinite(t) for t in arrival_ms):
        raise ValueError("到达时间必须是非负有限值")
    if any(not prompt for prompt in prompts) or any(p.max_tokens < 1 for p in sampling_params):
        raise ValueError("输入不能为空，max_tokens 至少为 1")
    if after_tokens is not None and (len(after_tokens) != n or after_tokens[0] != 0
                                     or any(type(x) is not int or x < 0 or x >= sampling_params[0].max_tokens
                                            for x in after_tokens)
                                     or any(a > b for a, b in zip(after_tokens, after_tokens[1:]))):
        raise ValueError("进度门槛应从 0 递增，且小于首请求的输出长度")

    # request_id 是输入下标，与预热消耗的 seq_id 无关。结果仍按输入顺序返回。
    requests = [
        dict(request_id=i, arrival_ms=arrival_ms[i], max_tokens=sampling_params[i].max_tokens,
             token_times=[], token_ids=[])
        for i in range(n)
    ]
    order = sorted(range(n), key=lambda i: arrival_ms[i])
    next_request = 0
    active = {}  # request_id -> Sequence，只跟踪未完成请求
    steps = []
    scheduler = llm.scheduler
    start = time.perf_counter_ns()

    def now_ms():
        return (time.perf_counter_ns() - start) / 1e6

    while next_request < n or active:
        # 引擎忙时，计划到达和实际入队可能不同。TTFT 从计划到达时刻开始计算。
        while next_request < n and arrival_ms[order[next_request]] <= now_ms():
            i = order[next_request]
            if after_tokens is not None and after_tokens[i]:
                times = requests[0]["token_times"]
                if len(times) < after_tokens[i]:
                    if 0 not in active:
                        raise RuntimeError("首请求提前结束，无法达到下一个进度门槛")
                    break
                requests[i]["arrival_ms"] = times[after_tokens[i] - 1]
            llm.add_request(prompts[i], sampling_params[i])
            requests[i]["enqueued_ms"] = now_ms()
            seq = scheduler.waiting[-1]
            active[i] = seq
            requests[i]["input_tokens"] = seq.num_prompt_tokens
            next_request += 1

        if not active:
            remaining_ms = arrival_ms[order[next_request]] - now_ms()
            time.sleep(max(0, remaining_ms) / 1000)
            continue

        # 每轮整个引擎只执行一次 step。同批新生成的 token 使用同一个结束时刻。
        before = {i: seq.num_completion_tokens for i, seq in active.items()}
        running = {seq.seq_id for seq in scheduler.running}
        step_start = now_ms()
        outputs, prefill, decode = llm.step()
        step_end = now_ms()
        # outputs 只包含本轮已完成的请求。用它的完整 token 列表核对采集结果。
        finished = dict(outputs)

        # 仍持有 Sequence 引用，即使请求刚从 running 移除，也能记录最后一个 token。
        for i, count in before.items():
            seq = active[i]
            row = requests[i]
            added = seq.num_completion_tokens - count
            if added == 1:
                row["token_times"].append(step_end)
                row["token_ids"].append(seq.last_token)
            elif added > 1:
                # 一次验证可以交付多个 token。它们同时对外可见，组内 ITL 为 0。
                row["token_times"].extend([step_end] * added)
                row["token_ids"].extend(seq.token_ids[-added:])
            if seq.num_cached_tokens or seq.num_completion_tokens:
                row.setdefault("first_step_ms", step_start)
            if seq.is_finished:
                if row["token_ids"] != finished[seq.seq_id]:
                    raise RuntimeError(f"请求 {i} 的逐步记录与引擎最终输出不一致")
                row["finish_ms"] = step_end
                del active[i]

        steps.append(dict(
            step=len(steps) + 1, start_ms=step_start, end_ms=step_end,
            prefill_tokens=prefill, decode_tokens=decode,
            active_requests=len(before), free_blocks=len(scheduler.block_manager.free_block_ids),
            preemptions=sum(seq.seq_id in running for seq in scheduler.waiting),
        ))

    # 统计、打印和写盘都放在计时结束之后。
    for row in requests:
        row.update(calculate_metrics(row["arrival_ms"], row["token_times"]))
    return {"requests": requests, "steps": steps, "summary": summarize(requests)}


def run_request(llm, prompt, sampling_params):
    """保留原先单请求的调用方式和四个返回字段。"""
    row = run_requests(llm, [prompt], sampling_params)["requests"][0]
    return {key: row[key] for key in ("ttft", "e2e", "tpot", "itl")}


def main():
    from nanovllm import LLM, SamplingParams

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--draft-model", type=os.path.expanduser, help="本地 Qwen3 草稿模型目录")
    parser.add_argument("--speculative-k", type=int, default=4, help="每条请求的最大候选数，0 关闭投机解码")
    parser.add_argument("--speculative-policy", choices=("fixed", "adaptive"), default="fixed",
                        help="使用固定 K 或按纯 Decode 的历史耗时自动选择 K")
    parser.add_argument("--lazy-draft-prefill", action="store_true",
                        help="首次执行投机时再补算草稿模型所需的历史 KV")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--simultaneous", action="store_true", help="让全部请求在 0 ms 到达")
    parser.add_argument("--output", type=Path, help="保存每步记录、各请求时间戳和统计结果到 JSON")
    parser.add_argument("--decode-first", action="store_true", help="优先调度 Decode，用剩余预算执行 Prefill")
    parser.add_argument("--scheduling-policy", choices=("static", "adaptive", "latency"), default="static")
    parser.add_argument("--prefill-burst-threshold", type=int, default=8)
    parser.add_argument("--ttft-target-ms", type=float, default=120)
    parser.add_argument("--itl-target-ms", type=float, default=40)
    parser.add_argument("--graph-policy", choices=("off", "adaptive", "frequency", "benefit"), default="off")
    parser.add_argument("--mixed-graph-bucket-size", type=int, default=1)
    parser.add_argument("--cuda-graph", action="store_true", help="为纯 Decode 批次启用 CUDA Graph")
    parser.add_argument("--kv-cache-dtype", choices=("auto", "int8"), default="auto",
                        help="auto 沿用模型精度，int8 使用量化缓存")
    args = parser.parse_args()

    # A、B、C 分别为短、长、短请求。不同的首 token 避免意外命中前缀缓存。
    arrivals = [0, 0, 0] if args.simultaneous else [0, 10, 20]
    lengths = [64, 2048, 64]
    params = [SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True) for n in (64, 16, 64)]

    def make_prompts(offset):
        return [list(range(offset + i, offset + i + length)) for i, length in enumerate(lengths)]

    config = dict(
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=8,
        gpu_memory_utilization=args.gpu_memory_utilization,
        draft_model=args.draft_model,
        speculative_k=args.speculative_k if args.draft_model else 0,
        speculative_policy=args.speculative_policy, lazy_draft_prefill=args.lazy_draft_prefill,
        decode_first=args.decode_first or args.scheduling_policy != "static",
        scheduling_policy=args.scheduling_policy,
        prefill_burst_threshold=args.prefill_burst_threshold,
        ttft_target_ms=args.ttft_target_ms,
        itl_target_ms=args.itl_target_ms,
        graph_policy=args.graph_policy,
        mixed_graph_bucket_size=args.mixed_graph_bucket_size,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=not args.cuda_graph and args.graph_policy == "off",
    )
    llm = LLM(args.model_path, **config)
    run_requests(llm, make_prompts(8000), params, arrivals)  # 预热，排除首次编译的主要开销
    runner = llm.model_runner
    replays, fallbacks = runner.int8_graph_replays, runner.int8_graph_fallbacks
    prior_schedule, prior_graphs = llm.scheduler_stats, llm.graph_stats
    prompts = make_prompts(1000)
    report = run_requests(llm, prompts, params, arrivals)
    report["model"] = args.model_path
    report["config"] = config
    if llm.speculative_stats:
        report["speculative_history"] = llm.speculative_stats
        print("自适应投机统计（含预热）", report["speculative_history"])
    if llm.scheduler_stats:
        report["scheduler"] = {k: v - prior_schedule.get(k, 0) for k, v in llm.scheduler_stats.items()}
        print("调度决策", report["scheduler"])
    if llm.graph_stats:
        stats = llm.graph_stats
        report["graphs"] = {k: stats.get(k, 0) - prior_graphs.get(k, 0)
                            for k in ("captures", "pure_replays", "mixed_replays", "padded_replays", "padding_tokens")}
        print("图重放", report["graphs"])
    if args.cuda_graph and args.kv_cache_dtype == "int8":
        report["int8_graph"] = dict(replays=runner.int8_graph_replays - replays,
                                    fallbacks=runner.int8_graph_fallbacks - fallbacks)
        print("INT8 纯 Decode", report["int8_graph"])

    print("请求  输入  输出  到达(ms)  入队(ms)  TTFT(ms)  TPOT(ms)   E2E(ms)  ITL数")
    for name, row, prompt in zip("ABC", report["requests"], prompts, strict=True):
        row["name"] = name
        row["prompt_ids"] = prompt
        if len(row["token_times"]) != row["max_tokens"]:
            raise RuntimeError(f"请求 {name} 未达到设定的输出长度")
        tpot = f"{row['tpot']:.2f}" if row["tpot"] is not None else "-"
        print(f"{name:>3} {row['input_tokens']:>6} {len(row['token_times']):>5} "
              f"{row['arrival_ms']:>9.2f} {row['enqueued_ms']:>9.2f} {row['ttft']:>9.2f} "
              f"{tpot:>9} {row['e2e']:>9.2f} {len(row['itl']):>6}")
    summary = report["summary"]
    print(f"输出 {summary['output_tokens']} tokens，吞吐量 {summary['throughput_tok_s']:.2f} tok/s")
    print("延迟(ms)   样本数      平均       P50       P95       P99")
    for name, stats in summary["latency_ms"].items():
        if stats:
            print(f"{name.upper():<9} {stats['count']:>5} {stats['mean']:>9.2f} "
                  f"{stats['p50']:>9.2f} {stats['p95']:>9.2f} {stats['p99']:>9.2f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"结果已保存到 {args.output}")


if __name__ == "__main__":
    main()
