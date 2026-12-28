"""对照自研 GEMM 和 torch.mm 的 FP32 速度，矩阵形状按 M、N、K 排列。"""

import argparse
import csv
from functools import partial
from pathlib import Path
from statistics import median

import torch

from nanovllm.kernels.gemm import (
    TILE_SIZES, VECTOR_BKS, double_buffered_gemm, naive_gemm, register_gemm, tiled_gemm, vectorized_gemm,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path(".cache/gemm.csv"))
    args = parser.parse_args()
    if min(args.rounds, args.iters) < 1:
        parser.error("轮数和每轮调用次数必须为正")

    torch.manual_seed(27)
    torch.set_float32_matmul_precision("highest")
    print(torch.cuda.get_device_name(), torch.__version__)
    ops = [("naive", naive_gemm)]
    ops.extend((f"tiled_{size}", partial(tiled_gemm, tile_size=size)) for size in TILE_SIZES)
    ops.append(("register", register_gemm))
    ops.extend((f"v4_bk{bk}", partial(vectorized_gemm, bk=bk)) for bk in VECTOR_BKS)
    ops.append(("v6_double", double_buffered_gemm))
    ops.append(("torch.mm", torch.mm))
    rows = []
    for m, n, k in [(1000, 1000, 1000), (1024, 1024, 1024), (128, 4096, 1024)]:
        a = torch.randn(m, k, device="cuda", dtype=torch.float32)
        b = torch.randn(k, n, device="cuda", dtype=torch.float32)
        if k % 4 or n % 4 or a.data_ptr() % 16 or b.data_ptr() % 16:
            raise ValueError("此组输入会让 V4 和 V6 回退到 V3，无法比较向量化性能")
        reference = a.double() @ b.double()
        timings = {name: [] for name, _ in ops}
        for name, op in ops:
            result = op(a, b)
            torch.testing.assert_close(result.double(), reference, atol=5e-4, rtol=1e-5)
            for _ in range(10):
                op(a, b)
        torch.cuda.synchronize()

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for trial in range(args.rounds):
            # 轮换起点，避免某个实现总在第一位或最后一位。
            offset = trial % len(ops)
            for name, op in ops[offset:] + ops[:offset]:
                start.record()
                for _ in range(args.iters):
                    op(a, b)
                end.record()
                end.synchronize()
                us = start.elapsed_time(end) * 1000 / args.iters
                timings[name].append(us)
                rows.append(dict(m=m, n=n, k=k, op=name, trial=trial, iters=args.iters, mean_us=us))

        baseline = median(timings["naive"])
        v2 = median(timings["tiled_16"])
        v3 = median(timings["register"])
        v42 = median(timings["v4_bk32"])
        for name, samples in timings.items():
            us = median(samples)
            tflops = 2 * m * n * k / (us * 1e6)
            print(f"{m=} {n=} {k=}  {name:9}  {us:8.2f} us  {tflops:6.2f} TFLOPS  "
                  f"{baseline/us:5.2f}x V1  {v2/us:5.2f}x V2(16)  {v3/us:5.2f}x V3  {v42/us:5.2f}x V4.2")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
