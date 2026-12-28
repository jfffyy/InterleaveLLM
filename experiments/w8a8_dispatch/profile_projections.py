"""比较重复使用同一层权重和轮换各层权重。--ncu 只开放两个融合 GEMM 的采集范围。"""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from bench_engine import save
from nanovllm.kernels.linear_int8 import linear_int8, quantize_weight
from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
from nanovllm.kernels.w8a8.dispatch import fused_linear

LAYERS = {"o": "self_attn.o_proj", "down": "mlp.down_proj"}


def capture(op, x, weights):
    for _ in range(3):
        op(x, *weights[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = [op(x, w, sw) for w, sw in weights]
    for _ in range(4):
        graph.replay()
    return graph, outputs


def timing(name, kernels, x, weights, rounds):
    ops = {"project": linear_int8}
    ops.update({mode: partial(fused_linear, kernel) for mode, kernel in kernels.items()})
    # clone 使数据完全相同，但每次从独立的权重存储读取。
    clones = [(weights[0][0].clone(), weights[0][1]) for _ in weights]
    variants = {"repeat": [weights[0]]*len(weights), "clone": clones, "rotate": weights}
    graphs = {}
    for case, seq in variants.items():
        for op, fn in ops.items():
            graphs[case,op] = capture(fn,x,seq)
        for mode in kernels:
            for a,b in zip(graphs[case,"project"][1],graphs[case,mode][1],strict=True):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
    rows = []
    order = list(graphs)
    for r in range(rounds):
        for key in order[r%len(order):] + order[:r%len(order)]:
            graph, _ = graphs[key]
            # 同一张图的前一次回放用于预热，计时只覆盖后面 8 次回放。
            graph.replay()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(8):
                graph.replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end)*1000/(8*len(weights))
            rows.append(dict(layer=name, round=r+1, weights=key[0], mode=key[1], us=us))
    return rows


@torch.inference_mode()
def main(args):
    torch.manual_seed(96)
    rows, pairs = [], []
    with (safe_open(str(args.model / "model.safetensors"),framework="pt",device="cpu") as f,
          ExitStack() as stack, torch.cuda.stream(torch.cuda.Stream())):
        kernels = {"v8": stack.enter_context(FusedMMA())}
        if args.compare_kernels:
            kernels["direct"] = stack.enter_context(FusedMMA(variant="direct"))
            for steps in (1, 4, 8, 16, 32):
                name = "v12" if steps == 16 else f"shared{steps}"
                kernels[name] = stack.enter_context(FusedMMA(variant="v12", steps=steps))
        for name, path in LAYERS.items():
            layers = 1 if args.ncu else 28
            weights = [quantize_weight(f.get_tensor(f"model.layers.{i}.{path}.weight").cuda())
                       for i in range(layers)]
            w,sw = weights[0]
            n,k = w.shape
            x = torch.randn(32,k,dtype=torch.bfloat16,device="cuda")
            if args.ncu:
                # NCU 只分析已量化输入的融合内核，准备阶段使用 PyTorch 逐行量化。
                a,sx = quantize_weight(x)
                ref = (torch._int_mm(a,w.T).float()*sx*sw.T).bfloat16()
                torch.testing.assert_close(kernels["v8"](a,w,sx,sw),ref,rtol=0,atol=0)
                pairs.append((a,w,sx,sw))
            else:
                rows.extend(timing(name,kernels,x,weights,24))
                for label in ("repeat","clone","rotate"):
                    samples = [s for s in rows if s["weights"] == label and s["layer"] == name]
                    times = {mode: median(s["us"] for s in samples if s["mode"] == mode)
                             for mode in ("project", *kernels)}
                    print(name,(32,n,k),label,times,flush=True)
        if args.ncu:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for args4 in pairs:
                    kernels["v8"](*args4)
                torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            print("Profile region: O, then Down")
        else:
            args.output.mkdir(exist_ok=True,parents=True)
            save(args.output/"weights.csv",rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--output",type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ncu",action="store_true")
    group.add_argument("--compare-kernels",action="store_true",help="增加 32×16 直读和 V12 共享权重")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(".cache/v12/projections" if args.compare_kernels else ".cache/v11/projections")
    main(args)
