"""V9.1 在捕获前复用本地缓存，只有未标定的形状才做两轮测试。"""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from nanovllm.kernels.w8a8.autotune import cache_path, prepare
from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
from nanovllm.kernels.w8a8.dispatch import choose_shapes, fused_linear
from nanovllm.kernels.w8a8.runtime import DEFAULT_CACHE, REPEATS, ROUNDS, MARGIN, environment, load_graph_linear
from nanovllm.kernels.linear_int8 import linear_int8, quantize_weight

LAYERS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "o": ("self_attn.o_proj",),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "down": ("mlp.down_proj",),
}
SIZES = (1, 2, 4, 8, 12, 15, 16, 17, 24, 31, 32, 33, 48, 49, 64, 80, 96, 112, 128, 256, 512)


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def capture(op, ref):
    for _ in range(4):
        out = op()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    # 调用方已在非默认流中，依次捕获，每个图使用独立的内存池。
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    graph.capture_begin()
    try:
        for _ in range(REPEATS):
            out = op()
    finally:
        graph.capture_end()
    for _ in range(4):
        graph.replay()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    return graph, out


def measure(kernel, x, w, sw, route=None, reverse=False):
    calls = {"project": lambda: linear_int8(x, w, sw),
             "v8": lambda: fused_linear(kernel, x, w, sw)}
    decisions = []
    if route is not None:
        def dynamic():
            if torch.cuda.is_current_stream_capturing():
                decisions.append(route.use_v8(x, w, sw))
            return route(x, w, sw)
        calls["dispatch"] = dynamic

    ref = calls["project"]()
    names = list(calls)
    if reverse:
        names.reverse()
    graphs = {key: capture(calls[key], ref) for key in names}
    # 替换输入内容，重新比对，防止回放读到了捕获时的数据。
    x.copy_(torch.randn_like(x))
    ref = calls["project"]()
    for graph, out in graphs.values():
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
    if route is not None:
        expected = (x.size(0), w.size(0), x.size(1)) in route.shapes
        assert decisions == [expected] * REPEATS
        assert not route.use_v8(x, w, sw)  # Eager 走项目实现

    samples = {name: [] for name in names}
    for r in range(ROUNDS):
        for j in range(len(names)):
            name = names[(r+j) % len(names)]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name][0].replay()
            end.record()
            samples[name].append((start, end))
    torch.cuda.synchronize()
    return {name: median(a.elapsed_time(b) * 1000 / REPEATS for a,b in pairs)
            for name,pairs in samples.items()}


def projection_shapes(model):
    # 只读 safetensors 元数据。命中缓存不需要把模型权重传到 GPU。
    layers = {}
    for name, parts in LAYERS.items():
        keys = [f"model.layers.0.{p}.weight" for p in parts]
        sizes = [model.get_slice(key).get_shape() for key in keys]
        k = sizes[0][1]
        if any(width != k for _,width in sizes):
            raise ValueError(f"{name} 的输入宽度不一致")
        layers.setdefault((sum(n for n,_ in sizes), k), (name, keys))
    return layers


def sweep(model, layers, kernel, shapes, pass_id, route=None):
    torch.manual_seed(90 + pass_id)
    results = {}
    for (n,k), (layer, keys) in layers.items():
        sizes = sorted((m for m,cols,width in shapes if (cols,width) == (n,k)),
                       reverse=pass_id == 2)
        if not sizes:
            continue
        w, sw = quantize_weight(torch.cat([model.get_tensor(key) for key in keys]).cuda())
        print(f"Pass {pass_id} {layer:8} M={sizes}", flush=True)
        for m in sizes:
            x = torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
            results[m,n,k] = measure(kernel, x, w, sw, route, reverse=pass_id == 2)
    return results


def calibrate(model, layers, kernel, shapes):
    first = sweep(model, layers, kernel, shapes, 1)
    second = sweep(model, layers, kernel, shapes, 2)
    results = {}
    for shape in sorted(shapes):
        a, b = first[shape], second[shape]
        results[shape] = dict(project_1=a["project"], v8_1=a["v8"],
                              project_2=b["project"], v8_2=b["v8"])
    rows = [dict(M=m, N=n, K=k, **times) for (m,n,k), times in results.items()]
    fast = choose_shapes(rows, margin=MARGIN)
    for shape, entry in results.items():
        entry["chosen"] = "v8" if shape in fast else "project"
    return results


@torch.inference_mode()
def main(args):
    profile = environment()
    root = args.cache_dir.expanduser()
    path = cache_path(root, profile)
    sizes = sorted(set(args.sizes + args.add_m))
    if not all(1 <= m <= 65535 * 16 for m in sizes):
        raise ValueError("M 必须为正整数，且不能超出网格上限")
    print(profile["gpu"], profile["torch"], "cache =", path, flush=True)
    with (safe_open(str(args.model / "model.safetensors"), framework="pt", device="cpu") as model,
          ExitStack() as stack):
        layers = projection_shapes(model)
        required = {(m,n,k) for m in sizes for n,k in layers}
        kernel = None

        def get_kernel():
            nonlocal kernel
            if kernel is None:
                kernel = stack.enter_context(FusedMMA())
                stack.enter_context(torch.cuda.stream(torch.cuda.Stream()))
            return kernel

        def tune(missing):
            print(f"Tuning {len(missing)} of {len(required)} shapes", flush=True)
            return calibrate(model, layers, get_kernel(), missing)

        entries, missing = prepare(root, profile, required, tune, refresh=args.refresh)
        fast = {key for key,entry in entries.items() if entry["chosen"] == "v8"}
        print(f"required={len(required)} reused={len(required)-len(missing)} "
              f"tuned={len(missing)} v8={len(fast)} project={len(required)-len(fast)}")
        if not args.validate:
            return
        # 第三轮验证与调优分开，默认缓存命中时不做任何计时或图捕获。
        active_kernel = get_kernel()
        route = load_graph_linear(active_kernel, root)
        assert route.shapes.intersection(required) == fast
        checks = sweep(model, layers, active_kernel, required, 3, route)
        rows = []
        for (m,n,k), times in checks.items():
            chosen = entries[m,n,k]["chosen"]
            best = min(times["project"], times["v8"])
            rows.append(dict(layer=layers[n,k][0], M=m, N=n, K=k, chosen=chosen,
                             project_us=times["project"], v8_us=times["v8"],
                             dispatch_us=times["dispatch"], choice_cost_pct=(times[chosen]/best-1)*100))
        report = path.with_suffix(".validation.csv")
        save(report, rows)
        print(f"Validated {len(rows)} shapes against linear_int8, replayed with new inputs. {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--cache-dir",type=Path,default=DEFAULT_CACHE)
    parser.add_argument("--sizes",nargs="+",type=int,default=list(SIZES), help="替换默认的 M 列表")
    parser.add_argument("--add-m",nargs="+",type=int,default=[], help="向 M 列表追加形状")
    parser.add_argument("--refresh",action="store_true",help="只重新标定本次请求的形状")
    parser.add_argument("--validate",action="store_true",help="单独复测全部请求形状并验证图回放")
    main(parser.parse_args())
