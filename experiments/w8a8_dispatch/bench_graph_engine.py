"""V26 / V30 · 独立进程对照仓库固定的原版与当前引擎。每种方案从相同历史快照启动。"""
import argparse
import atexit
import csv
import json
import os
from pathlib import Path
from random import Random
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import monotonic, perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BASE = "bb823b3e06983d71485a8e1f23715ebd87d98ef8"
MODES = ("upstream", "bf16", "mixed", "w8a8", "adaptive", "frequency", "benefit")
SCHEDULING = {"v27": "adaptive", "v28": "latency", "v29": "latency"}
POLICIES = ("adaptive", "frequency", "benefit", *SCHEDULING)
V30_MODES = ("upstream", "bf16", "benefit", *SCHEDULING)
TRAINING = ("train", "train_bucket")
SCENARIOS = ("online", "hot", "stream")
V30_SCENARIOS = (*SCENARIOS, "jitter")
COUNTS = {"A": (256, 256, 384), "B": (64,)*32, "C": (80, 80, 96), "S": (128, 176, 208)}
WAVE = ((0, COUNTS["C"]), (10, (768, 96)), (28, (32, 64, 128, 192)), (51, COUNTS["A"]),
        (68, (640,)), (110, COUNTS["B"]), (160, (48, 208)))
CONFIG = dict(max_num_seqs=32, max_num_batched_tokens=4096, max_model_len=1024,
              gpu_memory_utilization=0.72, enforce_eager=False)


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def workload(name, seed):
    """返回 token、输出长度、按时间或按首请求生成进度到达的门槛。"""
    rng = Random(seed)
    if name == "online":
        pairs = [(250*w+t, n) for w in range(3) for t, batch in WAVE for n in batch]
        lengths = [n for _, n in pairs]
        outputs = [(8, 16, 24)[i % 3] for i in range(len(lengths))]
        timing = dict(arrival_ms=[t for t, _ in pairs])
    elif name in ("stream", "jitter"):
        # 31 条 Decode 搭配 49 到 65 个输入 token，交替覆盖桶尾和最大补齐量。
        short = [64]*40 if name == "stream" else [49 + 2*(i % 9) for i in range(40)]
        lengths = [240] + list(range(49, 79)) + short
        outputs = [41]*31 + [1]*40
        timing = dict(after_tokens=[0]*31 + list(range(1, 41)))
    else:
        lengths = COUNTS[name]
        outputs = [8]*len(lengths)
        timing = {}
    prompts = [[1000+i] + [rng.randrange(10, 20000) for _ in range(n-1)] for i, n in enumerate(lengths)]
    return prompts, outputs, timing


class StepAdapter:
    """只将原版的正负 token 数拆成两个计数，保留其原始调度和模型。"""
    def __init__(self, llm):
        self.llm = llm
        self.scheduler = llm.scheduler
        self.add_request = llm.add_request
        self.is_finished = llm.is_finished

    def step(self):
        result = self.llm.step()
        if len(result) == 3:
            return result
        outputs, signed = result
        return outputs, max(0, signed), max(0, -signed)


def run_case(llm, name, seed, temperature=0.8):
    import torch
    import numpy as np
    from nanovllm import SamplingParams
    from nanovllm.engine.scheduler import Scheduler
    from bench_online import run_requests, summarize
    llm.scheduler = Scheduler(llm.model_runner.config)
    batches = []
    for j, label in enumerate("ACSBCASB" if name == "hot" else [name]):
        prompts, limits, timing = workload(label, seed*100+j)
        params = [SamplingParams(temperature=temperature, max_tokens=n, ignore_eos=True) for n in limits]
        batches.append((prompts, params, timing))
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    engine = StepAdapter(llm)
    reports = [run_requests(engine, prompts, params, **timing) for prompts, params, timing in batches]
    torch.cuda.synchronize()
    rows = [r for report in reports for r in report["requests"]]
    steps = [s for report in reports for s in report["steps"]]
    if not llm.is_finished() or any(len(r["token_ids"]) != r["max_tokens"] for r in rows):
        raise AssertionError("请求未按指定的长度完成")
    elapsed = sum(report["summary"]["duration_ms"] for report in reports)
    stats = summarize(rows)
    latency = stats["latency_ms"]
    flat = dict(requests=len(rows), input_tokens=sum(r["input_tokens"] for r in rows),
                output_tokens=stats["output_tokens"], duration_ms=elapsed, tok_s=stats["output_tokens"]*1000/elapsed,
                ttft_p50=latency["ttft"]["p50"], ttft_p95=latency["ttft"]["p95"],
                ttft_p99=latency["ttft"]["p99"], tpot_p50=latency["tpot"]["p50"],
                itl_p95=latency["itl"]["p95"], e2e_p95=latency["e2e"]["p95"],
                mixed_steps=sum(s["prefill_tokens"] > 0 and s["decode_tokens"] > 0 for s in steps),
                preemptions=sum(s["preemptions"] for s in steps),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    flat["wait_p95"] = float(np.percentile([r["first_step_ms"]-r["enqueued_ms"] for r in rows], 95))
    decisions = getattr(llm, "scheduler_stats", {})
    for key in ("burst", "ttft", "itl", "blocked"):
        flat[key + "_steps"] = decisions.get(key, 0)
    return flat, reports


def train(llm, folder):
    """只用独立训练流量产生历史，所有测试进程读取其副本。"""
    from nanovllm import SamplingParams
    from nanovllm.engine.graph_history import select_graphs
    from bench_online import run_requests
    for label, repeats in (("A", 38), ("S", 45), ("C", 55), ("B", 80)):
        for i in range(repeats):
            prompts, _, _ = workload(label, 50000+i)
            for prompt in prompts:
                llm.add_request(prompt, SamplingParams(temperature=0.8, max_tokens=1, ignore_eos=True))
            llm.step()
            if not llm.is_finished():
                raise AssertionError("训练批次没有完成")
    prompts, _, _ = workload("stream", 60000)
    prompts = prompts[:31] + [[5000+i]*64 for i in range(64)]
    params = [SamplingParams(temperature=0.8, max_tokens=n, ignore_eos=True)
              for n in [65]*31 + [1]*64]
    run_requests(StepAdapter(llm), prompts, params, after_tokens=[0]*31+list(range(1, 65)))
    path = llm.save_graph_history()
    records = llm.model_runner.graph_manager.history.read()
    choices = {p: select_graphs(records, 300, p) for p in ("frequency", "benefit")}
    if not all(choices.values()):
        raise RuntimeError("训练负载未获得可预捕获的形状")
    save(folder / "choices.csv", [dict(**k._asdict(), visits=r.visits, mib=r.mib, eager_ms=r.eager_ms,
                                        replay_ms=r.replay_ms, capture_ms=r.capture_ms,
                                        benefit_ms=r.benefit if r.capture_ms and r.replay_ms else "",
                                        **{p: k in v for p, v in choices.items()}) for k, r in records.items()])
    print("history", path, choices)


def verify(llm, folder, scenarios=SCENARIOS):
    """计时完成后，以同一入队步骤重放所有贪心请求，仅关闭新增图路径。"""
    from nanovllm import SamplingParams
    from experiments.w8a8_dispatch.bench_prefill_online import replay_eager
    runner = llm.model_runner
    manager = runner.graph_manager
    rows = []
    for name in scenarios:
        # 新调度器依据时钟做决定。让对照组重读相同的时间戳，避免速度差改变批次。
        ticks = []

        def record_time():
            ticks.append(monotonic())
            return ticks[-1]

        with patch("nanovllm.engine.scheduler.monotonic", record_time):
            _, reports = run_case(llm, name, 9999, temperature=0)
        clock = iter(ticks)
        runner.graph_manager = None
        try:
            labels = "ACSBCASB" if name == "hot" else [name]
            for j, (label, report) in enumerate(zip(labels, reports, strict=True)):
                prompts, limits, _ = workload(label, 999900+j)
                params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for n in limits]
                with patch("nanovllm.engine.scheduler.monotonic", clock.__next__):
                    bad = replay_eager(llm, (prompts, params, None), report)
                rows.append(dict(scenario=name, batch=j, requests=len(prompts), tokens=sum(limits), errors=len(bad)))
            if next(clock, None) is not None:
                raise AssertionError("调度时钟未完整重放")
        finally:
            runner.graph_manager = manager
    save(folder / "verify.csv", rows)
    if any(r["errors"] for r in rows):
        raise AssertionError("固定调度的贪心输出有差异")
    print("verified", sum(r["requests"] for r in rows), "requests")


def worker(args):
    import torch
    import nanovllm
    from nanovllm import LLM, SamplingParams
    mode = args.worker
    scenarios = V30_SCENARIOS if args.v30 else SCENARIOS
    if Path(nanovllm.__file__).resolve().parents[1] != Path.cwd().resolve():
        raise RuntimeError("导入的 nano-vLLM 与指定的工作目录不符")
    config = dict(CONFIG)
    if mode != "upstream":
        config.update(decode_first=mode != "bf16", linear_backend="auto" if mode in ("bf16", "mixed") else "w8a8")
    folder = args.output / mode
    folder.mkdir(parents=True, exist_ok=True)
    if mode in POLICIES or mode in TRAINING:
        # 每个 worker 使用独立目录，防止上次运行的结果污染训练或其他组。
        temp = tempfile.TemporaryDirectory(dir=folder)
        bucketed = mode in ("v29", "train_bucket")
        if mode not in TRAINING:
            training = "train_bucket" if bucketed else "train"
            shutil.copytree(args.output / training / "history", temp.name, dirs_exist_ok=True)
        policy = "adaptive" if mode in TRAINING else ("benefit" if mode in SCHEDULING else mode)
        config.update(graph_policy=policy, graph_history_dir=temp.name,
                      scheduling_policy=SCHEDULING.get(mode, "static"),
                      mixed_graph_bucket_size=32 if bucketed else 1)
    torch.manual_seed(26)
    start = perf_counter()
    llm = LLM(args.model, **config)
    atexit.unregister(llm.exit)
    try:
        torch.cuda.synchronize()
        startup = (perf_counter()-start)*1000
        info = dict(mode=mode, config=config, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                    startup_ms=startup, blocks=llm.model_runner.config.num_kvcache_blocks,
                    baseline=BASE if mode == "upstream" else None)
        print(info)
        if mode in POLICIES:
            if not llm.graph_stats.get("history_shapes") or (
                    mode != "adaptive" and not llm.graph_stats.get("preloads")):
                raise AssertionError("未读取训练历史或预捕获失败")
            info["startup_graphs"] = llm.graph_stats
        # 只预热采样器、算子和 Decode 图，不在正式对照之前改变图访问历史。
        from bench_online import run_requests
        manager = getattr(llm.model_runner, "graph_manager", None)
        if manager is not None:
            llm.model_runner.graph_manager = None
        try:
            for n in (1, 3, 32):
                run_requests(StepAdapter(llm), [[10+i]*64 for i in range(n)],
                             SamplingParams(temperature=0.8, max_tokens=2, ignore_eos=True))
        finally:
            if manager is not None:
                llm.model_runner.graph_manager = manager
        if mode in TRAINING:
            train(llm, folder)
            shutil.copytree(temp.name, folder / "history", dirs_exist_ok=True)
            return
        rows = []
        for i in range(args.rounds):
            for scenario in scenarios:
                before = getattr(llm, "graph_stats", {})
                result, reports = run_case(llm, scenario, 2600+i)
                after = getattr(llm, "graph_stats", {})
                for field in ("captures", "pure_replays", "mixed_replays", "evictions", "padded_replays", "padding_tokens"):
                    result[field] = after.get(field, 0) - before.get(field, 0)
                rows.append(dict(mode=mode, scenario=scenario, run=i+1, **result))
                print(i+1, scenario, {k:round(result[k], 2) for k in ("tok_s", "ttft_p95", "captures", "mixed_replays")})
                (folder / f"{i+1}_{scenario}.json").write_text(json.dumps(reports))
        info["graphs"] = getattr(llm, "graph_stats", {})
        (folder / "engine.json").write_text(json.dumps(info, indent=2))
        save(folder / "rounds.csv", rows)
        if mode in POLICIES:
            verify(llm, folder, scenarios)
            if mode == "v29" and not any(r["padded_replays"] for r in rows):
                raise AssertionError("未实测到补齐重放，请检查训练数据和图预算")
    finally:
        llm.exit()
        if mode in POLICIES or mode in TRAINING:
            temp.cleanup()


def launch(args, mode):
    with tempfile.TemporaryDirectory() as temp:
        cwd = ROOT
        if mode == "upstream":
            cwd = Path(temp)
            archive = subprocess.check_output(["git", "archive", BASE, "nanovllm"], cwd=ROOT)
            subprocess.run(["tar", "-x", "-C", temp], input=archive, check=True)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (cwd, ROOT))), HF_HUB_OFFLINE="1")
        subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", mode,
                        *(["--v30"] if args.v30 else []), "--output", str(args.output), "--model", args.model, "--rounds", str(args.rounds)],
                       cwd=cwd, env=env, check=True)


def summarize_runs(folder, modes, scenarios=SCENARIOS):
    rows, summary, totals = [], [], []
    for mode in modes:
        with (folder / mode / "rounds.csv").open() as f:
            data = list(csv.DictReader(f))
        info = json.loads((folder / mode / "engine.json").read_text())
        if info["mode"] != mode or any(r["mode"] != mode for r in data):
            raise AssertionError("实验目录与实际模式不一致")
        if {r["scenario"] for r in data} != set(scenarios):
            raise AssertionError("场景不完整，或混用了 V26 和 V30 的结果")
        startup = info["startup_ms"]
        preload = info.get("startup_graphs", {}).get("preload_ms", 0)
        duration = sum(float(r["duration_ms"]) for r in data)
        tokens = sum(int(r["output_tokens"]) for r in data)
        totals.append(dict(mode=mode, output_tokens=tokens, kv_blocks=info["blocks"],
                           startup_ms=startup, preload_ms=preload, service_ms=duration,
                           service_tok_s=tokens*1000/duration, with_preload_tok_s=tokens*1000/(duration+preload),
                           with_startup_tok_s=tokens*1000/(duration+startup),
                           peak_reserved_mib=max(float(r["peak_reserved_mib"]) for r in data),
                           preemptions=sum(int(r["preemptions"]) for r in data)))
        rows.extend(data)
        for scenario in scenarios:
            group = [r for r in data if r["scenario"] == scenario]
            values = {k: median(float(r[k]) for r in group) for k in group[0] if k not in ("mode", "scenario", "run")}
            if sorted(int(r["run"]) for r in group) != list(range(1, len(group)+1)):
                raise AssertionError("实验轮次缺失或重复")
            summary.append(dict(mode=mode, scenario=scenario, rounds=len(group), startup_ms=startup,
                                preload_ms=preload, **values))
    if len({r["rounds"] for r in summary}) != 1:
        raise AssertionError("各组轮次数不一致")
    for scenario in scenarios:
        if len({(r["requests"], r["input_tokens"], r["output_tokens"]) for r in rows if r["scenario"] == scenario}) != 1:
            raise AssertionError("各组工作量不一致")
    save(folder / "rounds.csv", rows)
    save(folder / "summary.csv", summary)
    save(folder / "totals.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--v30", action="store_true", help="加入队列调度、延迟控制、分桶及变长混合流量")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--worker", choices=(*MODES, *SCHEDULING, *TRAINING))
    parser.add_argument("--modes", choices=(*MODES, *SCHEDULING), nargs="+")
    parser.add_argument("--summarize", action="store_true", help="只汇总已运行的各组结果")
    args = parser.parse_args()
    args.modes = args.modes or (V30_MODES if args.v30 else MODES)
    if not args.v30 and (set(args.modes).intersection(SCHEDULING) or args.worker in SCHEDULING):
        parser.error("v27、v28 和 v29 需要 --v30")
    args.output = (args.output or Path(".cache/day29/v30" if args.v30 else ".cache/day29/v26")).resolve()
    args.model = str(Path(args.model).resolve())
    if args.rounds < 1:
        parser.error("至少运行一轮")
    if args.worker:
        worker(args)
    else:
        if not args.summarize:
            if (set(args.modes) - {"v29"}).intersection(POLICIES):
                launch(args, "train")
            if "v29" in args.modes:
                launch(args, "train_bucket")
            for mode in args.modes:
                launch(args, mode)
        summarize_runs(args.output, args.modes, V30_SCENARIOS if args.v30 else SCENARIOS)
