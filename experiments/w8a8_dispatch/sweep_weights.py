"""只改 INT8 权重的独立副本数。每次图回放都按相同顺序执行 96 次线性层。"""
import argparse
import ctypes as c
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from bench_engine import save
from nanovllm.kernels.linear_int8 import linear_int8, quantize_weight
from nanovllm.kernels.w8a8.cuda_fused import FusedMMA, check
from nanovllm.kernels.w8a8.dispatch import fused_linear
from profile_projections import LAYERS

COPIES = (1,4,8,12,16,24,32,48)
CALLS = 96


def l2_bytes():
    value = c.c_int()
    # CUDA 驱动的 CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE，返回设备声明的容量。
    check(c.CDLL("libcuda.so.1").cuDeviceGetAttribute(c.byref(value),38,torch.cuda.current_device()))
    return value.value


def graph_for(op, x, weights, sw):
    for _ in range(3):
        op(x,weights[0],sw)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    graph.capture_begin()
    try:
        for i in range(CALLS):
            out = op(x,weights[i % len(weights)],sw)
    finally:
        graph.capture_end()
    graph.replay()
    return graph, out


@torch.inference_mode()
def main(args):
    torch.manual_seed(97)
    rows = []
    with (safe_open(str(args.model / "model.safetensors"),framework="pt",device="cpu") as f,
          FusedMMA() as kernel, torch.cuda.stream(torch.cuda.Stream())):
        print(torch.cuda.get_device_name(), "L2 MiB",l2_bytes()/2**20)
        ops = {"project":linear_int8, "v8":lambda a,w,s: fused_linear(kernel,a,w,s)}
        for layer, path in LAYERS.items():
            w,sw = quantize_weight(f.get_tensor(f"model.layers.0.{path}.weight").cuda())
            clones = [w.clone() for _ in range(max(COPIES))]
            assert len({t.data_ptr() for t in clones}) == len(clones)
            x = torch.randn(32,w.size(1),device="cuda",dtype=torch.bfloat16)
            ref = linear_int8(x,w,sw)
            graphs = {}
            for count in COPIES:
                assert CALLS % count == 0
                for name,op in ops.items():
                    g,y = graph_for(op,x,clones[:count],sw)
                    torch.testing.assert_close(y,ref,rtol=0,atol=0)
                    graphs[count,name] = (g,y)
            keys = list(graphs)
            for r in range(len(keys)):
                for count,name in keys[r:] + keys[:r]:
                    g = graphs[count,name][0]
                    g.replay()
                    s,e = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    s.record()
                    g.replay()
                    e.record()
                    e.synchronize()
                    rows.append(dict(layer=layer,copies=count,weight_mib=count*w.nbytes/2**20,
                                     round=r+1,mode=name,us=s.elapsed_time(e)*1000/CALLS))
            del graphs,g,y
    summary = []
    for layer in LAYERS:
        for n in COPIES:
            subset = [r for r in rows if r["layer"] == layer and r["copies"] == n]
            line = dict(layer=layer,copies=n,weight_mib=subset[0]["weight_mib"])
            for mode in ops:
                line[mode+"_us"] = median(r["us"] for r in subset if r["mode"] == mode)
            print(line)
            summary.append(line)
    args.output.mkdir(exist_ok=True,parents=True)
    save(args.output/"working_set.csv",rows)
    save(args.output/"working_set_summary.csv",summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--output",type=Path,default=Path(".cache/v11/controls"))
    main(parser.parse_args())
