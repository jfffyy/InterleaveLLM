"""复现长短混合输入，分开测量端到端耗时、调度步骤和 CUDA 内核。"""

import argparse
import atexit
import gzip
import json
import os
import subprocess
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

from bench_kv_engine import CASES, save

LENGTHS = CASES["mixed"]
OUTPUT_LEN = 32
PHASES = ("prefill", "mixed", "decode")


def phase(prefill, decode):
    if prefill and decode:
        return "mixed"
    if prefill:
        return "prefill"
    if decode:
        return "decode"
    raise ValueError("调度步骤没有有效 token")


def kernel_group(name):
    if name in ("split_kv", "merge_kv"):
        return name
    if name in ("_store", "store_kvcache_kernel"):
        return "kv_write"
    if name == "_unpack":
        return "kv_unpack"
    lower = name.lower()
    if "flash" in lower or "fmha" in lower:
        return "flash_attn"
    if any(x in lower for x in ("gemm", "gemv", "cutlass", "cublas")):
        return "matmul"
    return "other"


def kernel_rows(events, steps):
    """按每步的 CPU 标记划分内核。采集时每步结尾同步，避免把异步内核算到下一步。"""
    spans = {e["name"]: (e["ts"], e["ts"] + e["dur"]) for e in events
             if e.get("cat") == "user_annotation" and e.get("ph") == "X"}
    kernels = sorted((e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"),
                     key=lambda e: e["ts"])
    if not kernels:
        raise RuntimeError("未采集到 CUDA 内核，请检查 CUPTI 或使用 --no-trace 仅测耗时")
    pos = 0
    for i, (prefill, decode) in enumerate(steps):
        start, end = spans[f"nano_step_{i}"]
        grouped = defaultdict(list)
        while pos < len(kernels) and kernels[pos]["ts"] < end:
            event = kernels[pos]
            if event["ts"] >= start:
                grouped[event["name"]].append(event["dur"])
            pos += 1
        if not grouped:
            raise RuntimeError(f"步骤 {i} 缺少 CUDA 内核")
        for name, times in grouped.items():
            yield dict(step=i, phase=phase(prefill, decode), prefill=prefill, decode=decode,
                       group=kernel_group(name), calls=len(times), gpu_us=sum(times), kernel=name)


def trace_steps(llm, prompts, params, folder):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function

    for prompt in prompts:
        llm.add_request(prompt, params)
    steps = []
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        while not llm.is_finished():
            with record_function(f"nano_step_{len(steps)}"):
                _, prefill, decode = llm.step()
                torch.cuda.synchronize()
            steps.append((prefill, decode))
    trace = folder / "trace.json.gz"
    prof.export_chrome_trace(str(trace))
    with gzip.open(trace, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    kernels = list(kernel_rows(events, steps))
    save(folder / "kernels.csv", kernels)
    return kernels


def measure_steps(llm, prompts, params, trial):
    """在正常生成路径上只读主机时钟，不插入逐步 CUDA 同步。"""
    batch = llm.model_runner.int8_batch
    prepare_ns = 0
    timer = nullcontext()
    if batch is not None:
        prepare = batch.prepare

        def timed_prepare(*args, **kwargs):
            nonlocal prepare_ns
            start = perf_counter_ns()
            result = prepare(*args, **kwargs)
            prepare_ns += perf_counter_ns() - start
            return result

        timer = patch.object(batch, "prepare", timed_prepare)

    rows = []
    for prompt in prompts:
        llm.add_request(prompt, params)
    with timer:
        while not llm.is_finished():
            prepare_ns = 0
            start = perf_counter_ns()
            _, prefill, decode = llm.step()
            elapsed = perf_counter_ns() - start
            rows.append(dict(trial=trial, step=len(rows), phase=phase(prefill, decode), prefill=prefill,
                             decode=decode, step_ms=elapsed / 1e6, prepare_us=prepare_ns / 1e3))
    return rows


def phase_summary(steps, kernels=None):
    """每轮先累加同一阶段的所有步骤，再取中位数。GPU 数据来自独立的一轮采集。"""
    trials = {row["trial"] for row in steps}
    rows = []
    for name in PHASES:
        per_trial = defaultdict(list)
        for row in steps:
            if row["phase"] == name:
                per_trial[row["trial"]].append(row)
        counts = {len(per_trial[trial]) for trial in trials}
        if len(counts) != 1 or 0 in counts:
            raise ValueError(f"{name} 缺失或每轮步数不一致，无法对比")
        wall = [sum(r["step_ms"] for r in group) for group in per_trial.values()]
        prepare = [sum(r["prepare_us"] for r in group) / 1000 for group in per_trial.values()]
        summary = dict(phase=name, steps_per_round=counts.pop(), wall_median_ms=median(wall),
                       prepare_host_median_ms=median(prepare))
        if kernels is not None:
            gpu = defaultdict(float)
            traced_steps = set()
            for kernel in kernels:
                if kernel["phase"] == name:
                    traced_steps.add(kernel["step"])
                    gpu[kernel["group"]] += kernel["gpu_us"] / 1000
            if len(traced_steps) != summary["steps_per_round"]:
                raise ValueError(f"{name} 的采集步数与计时步数不同")
            summary.update(kernel_sum_ms=sum(gpu.values()), matmul_ms=gpu["matmul"],
                           attention_ms=gpu["flash_attn"] + gpu["split_kv"] + gpu["merge_kv"],
                           kv_write_ms=gpu["kv_write"], kv_unpack_ms=gpu["kv_unpack"])
        rows.append(summary)
    return rows


def run(args):
    import torch
    from bench_kv_attention import TEXTS
    from nanovllm import LLM, SamplingParams

    torch.manual_seed(22)
    llm = LLM(args.model_path, kv_cache_dtype="int8" if args.mode == "int8" else "auto",
              enforce_eager=False, num_kvcache_blocks=64, max_num_seqs=8, gpu_memory_utilization=0.75,
              max_num_batched_tokens=2048, max_model_len=2048 + OUTPUT_LEN,
              decode_first=True, prefix_sharing="in_batch")
    atexit.unregister(llm.exit)
    try:
        runner = llm.model_runner
        if runner.config.hf_config.dtype != torch.bfloat16:
            raise ValueError("该对照实验需要 BF16 权重")
        doc = llm.tokenizer.encode(TEXTS["document"])
        ids = doc * (2048 // len(doc) + 2)
        params = SamplingParams(temperature=0, ignore_eos=True, max_tokens=OUTPUT_LEN)

        def prompts(trial):
            # 首个计时输入与 bench_kv_engine.py --rounds 5 的 mixed 一致。
            return [[1104 + trial * 8 + i, *ids[:n - 1]] for i, n in enumerate(LENGTHS)]

        for trial in (-2, -1):
            llm.generate(prompts(trial), params, use_tqdm=False)
        torch.cuda.synchronize()
        timings, steps = [], []
        for trial in range(args.rounds):
            inputs = prompts(trial)
            replays, fallbacks = runner.int8_graph_replays, runner.int8_graph_fallbacks
            start = perf_counter_ns()
            outputs = llm.generate(inputs, params, use_tqdm=False)
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / 1e6
            if len(outputs) != len(inputs) or any(len(o["token_ids"]) != OUTPUT_LEN for o in outputs):
                raise RuntimeError("输出长度不符合预期")
            timings.append(dict(trial=trial, first_id=inputs[0][0], elapsed_ms=elapsed,
                                output_tok_s=len(inputs) * OUTPUT_LEN * 1000 / elapsed,
                                int8_replays=runner.int8_graph_replays - replays,
                                int8_fallbacks=runner.int8_graph_fallbacks - fallbacks))
        save(args.output / "timings.csv", timings)
        for trial in range(args.rounds):
            rows = measure_steps(llm, prompts(args.rounds + trial), params, trial)
            if sum(r["prefill"] for r in rows) != sum(LENGTHS):
                raise RuntimeError("Prefill 总数与输入长度不一致，请检查前缀复用")
            steps.extend(rows)
        save(args.output / "steps.csv", steps)
        print(args.mode, torch.cuda.get_device_name(), torch.__version__,
              f"median {median(t['elapsed_ms'] for t in timings):.3f} ms", flush=True)
        kernels = trace_steps(llm, prompts(2 * args.rounds), params, args.output) if args.trace else None
        phases = phase_summary(steps, kernels)
        save(args.output / "phases.csv", phases)
        for row in phases:
            line = (f"{row['phase']} ({row['steps_per_round']} steps) "
                    f"median {row['wall_median_ms']:.3f} ms, prepare {row['prepare_host_median_ms']:.3f} ms")
            if kernels is not None:
                line += f", trace attention {row['attention_ms']:.3f} ms, unpack {row['kv_unpack_ms']:.3f} ms"
            print(line, flush=True)
    finally:
        llm.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--mode", choices=("bf16", "int8", "both"), default="both")
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=Path(".cache/day24/profile"))
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("计时轮数必须为正")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != "both":
        run(args)
        return
    for mode in ("bf16", "int8"):
        subprocess.run([sys.executable, "-B", __file__, "--mode", mode, "--model-path", args.model_path,
                        "--rounds", str(args.rounds), "--output", str(args.output / mode),
                        "--trace" if args.trace else "--no-trace"], check=True)


if __name__ == "__main__":
    main()
