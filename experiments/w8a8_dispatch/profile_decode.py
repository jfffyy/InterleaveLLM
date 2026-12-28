"""在同一个模型上分别对比 M=32 时的投影组合（V11）或融合内核（V12）。"""
import argparse
import atexit
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from bench_engine import CountGraph, PROMPT_LEN, save, trial
from bench_kv_attention import TEXTS
from nanovllm import LLM, SamplingParams
from nanovllm.engine import model_runner
from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
from nanovllm.kernels.w8a8.dispatch import GraphLinear

BATCH = 32
O = (32, 1024, 2048)
DOWN = (32, 1024, 3072)
PROJECTIONS = {"project": set(), "o": {O}, "down": {DOWN}, "both": {O, DOWN}}
KERNELS = {"project": set(), "v8": {O, DOWN}, "direct": {O, DOWN},
           "shared1": {O, DOWN}, "v12": {O, DOWN}}


def order_for(names, r):
    # 平衡每个方案的位置和前一个方案。5 组时再倒序走一遍，共 10 轮一个周期。
    offsets = (0, 1, 3, 2) if len(names) == 4 else (0, 1, 4, 2, 3)
    order = [names[(r+i) % len(names)] for i in offsets]
    return order[::-1] if len(names) == 5 and r % 10 >= 5 else order


@contextmanager
def capture_variants(runner, replays, folder, routes):
    """仅保留 32 行图。每组分别捕获，使用相同的模型、默认精度和设备。"""
    backend = runner.w8a8
    original = backend.route
    old_dtype, old_device = torch.get_default_dtype(), torch.get_default_device()
    if original is not None:
        raise RuntimeError("对照实验应从项目原版 W8A8 启动")
    states, log = {}, []
    try:
        torch.set_default_dtype(runner.config.hf_config.dtype)
        torch.set_default_device("cuda")
        for name, route in routes.items():
            if route is not None:
                backend.route = route
                backend.captures.clear()
                runner.capture_cudagraph()
            expected = route.shapes if route is not None else set()
            layers = len(runner.model.model.layers)
            selected = {key:count for key,count in backend.captures.items() if key[1] != "project"}
            wanted = {(s, route.kernel.variant):layers for s in expected}
            if selected != wanted or sum(backend.captures.values()) != 4 * layers:
                raise RuntimeError(f"{name} 捕获与预期不同 {backend.captures}")
            for ((m,n,k),path),count in backend.captures.items():
                if path == "v12" and route.kernel.steps == 1:
                    path = "shared1"
                log.append(dict(mode=name, M=m, N=n, K=k, backend=path, count=count))
            graphs = {BATCH: CountGraph(runner.graphs[BATCH], BATCH, replays)}
            states[name] = graphs, runner.graph_vars, runner.graph_pool
    finally:
        torch.set_default_device(old_device)
        torch.set_default_dtype(old_dtype)
        backend.route = original
    save(folder / "captures.csv", log)

    def select(name):
        runner.graphs, runner.graph_vars, runner.graph_pool = states[name]

    try:
        yield select
    finally:
        torch.cuda.synchronize()
        select("project")
        states.clear()


def graph_bench(runner, select, rounds, folder, names):
    # 每种图已完成同一组 32 条请求，最后一步的 token、位置和 KV 均有效。
    # 固定这一步，反复写同一个 KV 槽位，计时只含图，不含采样和调度。
    rows = []
    reference = None
    for r in range(rounds):
        for name in order_for(names, r):
            select(name)
            g = runner.graphs[BATCH]
            g.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                g.replay()
            end.record()
            end.synchronize()
            y = runner.graph_vars["outputs"]
            if reference is None:
                reference = y.clone()
            else:
                torch.testing.assert_close(y, reference, rtol=0, atol=0)
            rows.append(dict(round=r+1, mode=name, graph_us=start.elapsed_time(end)*1000/8))
    save(folder / "graph.csv", rows)
    return rows


def trace_graphs(runner, select, repeats, names):
    # 跟踪仅用于定位 GPU 工作。独立进程里无分析器的 wall time 才用于性能比较。
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for name in names:
            select(name)
            with torch.cuda.nvtx.range("decode32_" + name):
                for _ in range(repeats):
                    runner.graphs[BATCH].replay()
                torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


def experiment(llm, args, routes):
    runner = llm.model_runner
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    doc = llm.tokenizer.encode(TEXTS["document"])[:PROMPT_LEN-1]
    rows, replays = [], Counter()
    names = tuple(routes)
    with capture_variants(runner, replays, args.output, routes) as select:
        for r in range(-2, 0 if args.trace else args.rounds):
            base = 2000 + (r+2)*BATCH
            prompts = [[base+i] + doc for i in range(BATCH)]
            ref = None
            for name in order_for(names, r):
                select(name)
                row, tokens = trial(llm, prompts, params, replays)
                if ref is None:
                    ref = tokens
                elif tokens != ref:
                    raise RuntimeError(f"round={r+1}, mode={name} 的 token 不一致")
                if r >= 0:
                    rows.append(dict(round=r+1,mode=name,**row))
            if r == -1 or (r+1) % len(names) == 0:
                print("All modes match, finished round",r+1,flush=True)
        if args.trace:
            trace_graphs(runner, select, args.trace, names)
            return
        save(args.output / "rounds.csv", rows)
        gpu = graph_bench(runner, select, args.rounds, args.output, names)
        summary = []
        for name in names:
            line = dict(mode=name)
            for key in ("tpot_ms","ttft_ms","output_tok_s","graph_us"):
                samples = gpu if key == "graph_us" else rows
                line[key] = median(s[key] for s in samples if s["mode"] == name)
            print(line,flush=True)
            summary.append(line)
        save(args.output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--compare-kernels",action="store_true",help="固定 O 和 Down，对比原版、V8、32×16 直读和两种 V12")
    parser.add_argument("--rounds",type=int)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--trace",type=int,default=0, help="每组只跟踪指定次数的 Decode 图回放")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(".cache/v12/decode" if args.compare_kernels else ".cache/v11/decode")
    period = 10 if args.compare_kernels else 4
    if args.rounds is None:
        args.rounds = 30 if args.compare_kernels else 24
    if args.rounds < period or args.rounds % period or args.trace < 0:
        parser.error(f"轮数应为 {period} 的正整数倍，跟踪次数不能为负数")
    args.output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(95)
    # 仅对此实验进程有效。避免重复捕获与本次 32 并发测试无关的图。
    with ExitStack() as stack, patch.object(model_runner, "_graph_batch_sizes", return_value=[BATCH]):
        # 固定对照组，避免本地调优表的变动影响对比。销毁模型和所有图后再卸载模块。
        choices = KERNELS if args.compare_kernels else PROJECTIONS
        routes, kernels = {"project": None}, {}
        for name, shapes in choices.items():
            if shapes:
                variant = name if args.compare_kernels else "v8"
                if variant not in kernels:
                    kernel = FusedMMA(variant="v12", steps=1) if variant == "shared1" else FusedMMA(variant=variant)
                    kernels[variant] = stack.enter_context(kernel)
                routes[name] = GraphLinear(kernels[variant], shapes)
        llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=BATCH,
                  max_num_batched_tokens=BATCH*PROMPT_LEN, max_model_len=256, decode_first=True,
                  num_kvcache_blocks=64, gpu_memory_utilization=0.75, enforce_eager=False)
        atexit.unregister(llm.exit)
        try:
            experiment(llm,args,routes)
        finally:
            llm.exit()


if __name__ == "__main__":
    main()
