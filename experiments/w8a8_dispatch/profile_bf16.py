"""用相同请求分别测 BF16 端到端速度、稳定输出间隔和 CUDA 内核。"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from experiments.w8a8_dispatch.bench_graph_engine import save, workload
from experiments.w8a8_dispatch.bench_vllm import Nano, Official, run_batch

CASES = ("decode", "stream", "jitter")
START, STEPS = 10, 18  # 覆盖两个变长周期和异步调度的奇偶步。


def inputs(case, seed):
    if case == "decode":
        prompts, limits, _ = workload("stream", seed)
        return prompts[:31], limits[:31], {}
    return workload(case, seed)


def counters(client):
    if isinstance(client, Nano):
        stats = client.engine.graph_stats
        return {k: stats.get(k, 0) for k in ("mixed_replays", "mixed_eager", "padding_tokens")}
    return {}


def metrics(rows):
    times = rows[0]["token_times"]
    duration = max(row["finish_ms"] for row in rows)
    generated = sum(len(row["token_times"]) for row in rows)
    # 首尾各去掉两次输出间隔，留下四个完整周期。另算短请求的排队代价。
    step_ms = (times[-3] - times[2]) / (len(times) - 5)
    short = [r["ttft"] for r in rows if r["max_tokens"] == 1]
    return dict(duration_ms=duration, output_tokens=generated, tok_s=generated * 1000 / duration,
                first_ms=times[0], step_ms=step_ms,
                short_p95_ms=float(np.percentile(short, 95)) if short else None)


def kernel_times(events, layers, steps):
    """仅适用于逐层执行四次 GEMM 和一次 FlashAttention 的稠密 Qwen3。"""
    gpu = sorted((e for e in events if e.get("ph") == "X"
                  and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")), key=lambda e: e["ts"])
    if not gpu:
        raise ValueError("没有 CUDA 事件，请检查 CUPTI")
    # 按主内核顺序定位投影。分 K 归约、KV 写入等辅助内核单独留在总时间中。
    pattern = (["qkv", "attention", "o", "gate_up", "down"] * layers + ["head"]) * steps
    totals = Counter()
    pos = 0
    active = 0
    start = end = gpu[0]["ts"]
    for event in gpu:
        t, dt = event["ts"], event["dur"]
        active += max(0, t + dt - max(t, end))
        end = max(end, t + dt)
        name = event["name"].lower()
        attn = "flash_fwd" in name
        if not attn and "gemm" not in name and "gemv" not in name:
            continue
        if pos >= len(pattern) or attn != (pattern[pos] == "attention"):
            raise ValueError("投影和注意力内核顺序与预期不符")
        totals[pattern[pos]] += dt
        pos += 1
    if pos != len(pattern):
        raise ValueError(f"内核数量不符，预期 {len(pattern)}，实际 {pos}")
    totals.update(active=active, gap=end - start - active)
    return {name + "_ms": value / (1000 * steps) for name, value in totals.items()}


def read_trace(path, layers):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return kernel_times(json.load(f)["traceEvents"], layers, STEPS)


def trace(client, batch, path):
    """只在窗口两端同步。用输出进度选窗口，兼容引擎异步调度时的空 step。"""
    import torch
    from torch.profiler import ProfilerActivity, profile
    prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    original = client.step
    progress = 0
    nano = isinstance(client, Nano)
    scheduler = client.engine.scheduler if nano else client.engine.engine_core.engine_core.scheduler
    original_schedule = scheduler.schedule
    plan = []
    records = []
    started = False

    def schedule(*args, **kwargs):
        output = original_schedule(*args, **kwargs)
        if nano:
            _, current = output
            plan.append((current.decode_tokens, current.prefill_tokens))
        else:
            # 本实验的输入均不共享前缀，单个输入至少 49 个 token，且可整条调入。
            counts = output.num_scheduled_tokens.values()
            plan.append((sum(n == 1 for n in counts), sum(n for n in counts if n > 1)))
        return output

    def step():
        nonlocal progress, started
        if progress == START and not started:
            torch.cuda.synchronize()
            prof.start()
            started = True
        plan.clear()
        updates = original()
        if len(plan) > 1:
            raise RuntimeError("一次 step 产生多个调度计划")
        decode, prefill = plan[0] if plan else (0, 0)
        records.append(dict(step=len(records), traced=int(started), decode=decode, prefill=prefill,
                            emitted=sum(len(ids) for _, ids, _ in updates)))
        progress += sum(len(ids) for i, ids, _ in updates if i == 0)
        if started and progress == START + STEPS:
            torch.cuda.synchronize()
            prof.stop()
            started = False
        return updates

    try:
        with patch.object(client, "step", step), patch.object(scheduler, "schedule", schedule):
            run_batch(client, *batch)
    finally:
        if started:
            prof.stop()
    save(path.with_suffix("").with_suffix(".csv"), records)
    prompts, limits, _ = batch
    if (sum(r["prefill"] for r in records) != sum(map(len, prompts))
            or sum(r["decode"] for r in records) != sum(limits) - len(limits)):
        raise RuntimeError("实际调度的 token 数量与输入、输出长度不符")
    if sum(r["traced"] and r["decode"] == 31 for r in records) != STEPS:
        raise RuntimeError("采集窗口没有覆盖预期的 Decode 步数")
    prof.export_chrome_trace(str(path))


def measure(client, out, rounds, with_trace):
    import torch
    out.mkdir(exist_ok=True, parents=True)
    info = dict(client.info, torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    (out / "engine.json").write_text(json.dumps(info, indent=2))
    results = []
    for r in range(rounds + 1):
        for case in CASES:
            client.reset()
            torch.manual_seed(2599 + r)
            batch = inputs(case, (2599 + r) * 100)
            before = counters(client)
            torch.cuda.synchronize()
            rows = run_batch(client, *batch)
            torch.cuda.synchronize()
            if r == 0:
                continue
            changes = {k: v - before[k] for k, v in counters(client).items()}
            stats = metrics(rows)
            results.append(dict(case=case, run=r, **stats, **changes))
            print(out.name, case, r, round(stats["tok_s"], 2), round(stats["step_ms"], 3), changes, flush=True)
            save(out / "rounds.csv", results)
    if with_trace:
        model = client.info.get("model") or client.info["config"]["model"]
        layers = json.loads((Path(model) / "config.json").read_text())["num_hidden_layers"]
        summaries = []
        for case in CASES:
            client.reset()
            print("trace", case, flush=True)
            path = out / f"{case}.json.gz"
            trace(client, inputs(case, 260000), path)
            summaries.append(dict(case=case, **read_trace(path, layers)))
        save(out / "kernels.csv", summaries)


def linear_probe(model, out):
    """两边运行完全相同的 F.linear，不启动引擎，逐层切换权重以免只测到 L2。"""
    import torch
    import torch.nn.functional as F
    from statistics import median

    cfg = json.loads((Path(model) / "config.json").read_text())
    n, k = cfg["intermediate_size"] * 2, cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        weights = torch.randn(layers, n, k, device="cuda", dtype=torch.bfloat16)
        graphs = {}
        buffers = []
        for m in (32, 96):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            for w in weights:
                y = F.linear(x, w)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for w in weights:
                    y = F.linear(x, w)
            buffers.append((x, y))
            graphs[m] = graph
        for i in range(24):
            for m in ((32, 96) if i % 2 == 0 else (96, 32)):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[m].replay()
                end.record()
                end.synchronize()
                if i >= 4:
                    rows.append(dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                     layers=layers, m=m, n=n, k=k, run=i-3, ms=start.elapsed_time(end)))
    save(out / "linear.csv", rows)
    for m in graphs:
        print(torch.__version__, m, median(r["ms"] for r in rows if r["m"] == m))


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bf16", "vllm", "vllm-sync", "linear"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, default=Path(".cache/bf16-profile"))
    parser.add_argument("--history", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("至少测一轮")
    torch.manual_seed(26)
    if args.mode == "linear":
        linear_probe(args.model, args.output / ("torch-" + str(torch.__version__)))
        return
    with TemporaryDirectory() as tmp:
        if args.mode == "bf16":
            shutil.copytree(args.history or args.output / "train-bf16/history", tmp, dirs_exist_ok=True)
            client = Nano(args.model, "auto", tmp)
        else:
            client = Official(args.model, async_scheduling=False if args.mode == "vllm-sync" else None)
        try:
            if isinstance(client, Nano):
                if client.engine.model_runner.config.hf_config.dtype != torch.bfloat16:
                    raise RuntimeError("模型精度不是 BF16")
                if not client.info["startup_graphs"].get("preloads"):
                    raise RuntimeError("没有预捕获图，请先执行 bench_vllm.py train-bf16")
            measure(client, args.output / args.mode, args.rounds, args.trace)
        finally:
            client.close()


if __name__ == "__main__":
    main()
