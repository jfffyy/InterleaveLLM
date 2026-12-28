"""用同一组请求比较单卡 Qwen3 的 BF16、PyTorch W8A8 和融合量化 W8A8。"""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import bench_kv_engine as bench

MODES = ("bf16_graph", "w8a8_torch_graph", "w8a8_cuda_graph")


def run(args):
    # 与普通请求共用正式的权重转换路径。仅纯 PyTorch 量化对照组需要替换激活量化。
    if args.mode == "w8a8_torch_graph":
        from nanovllm.kernels import linear_int8 as ops
        with patch.object(ops, "quantize_activation", ops._quantize_rows):
            bench.run(args, linear_backend="w8a8")
    else:
        backend = {"bf16_graph": "auto", "w8a8_cuda_graph": "w8a8",
                   "w8a8_dispatch_graph": "w8a8_dispatch"}[args.mode]
        bench.run(args, linear_backend=backend)


def compare(folder):
    def read(mode, suffix):
        with (folder / f"{mode}{suffix}.csv").open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    answers = [read(mode, "_answers") for mode in MODES]
    documents = [read(mode, "_document") for mode in MODES]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        hits = sum(a["tokens"] == b["tokens"] for a, b in zip(answers[i], answers[j], strict=True))
        matches = sum(a["top1"] == b["top1"] for a, b in zip(documents[i], documents[j], strict=True))
        print(f"{MODES[i]} vs {MODES[j]}: greedy {hits}/{len(answers[i])}, "
              f"same-context top1 {matches}/{len(documents[i])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--mode", choices=(*MODES, "w8a8_dispatch_graph", "all"), default="all")
    parser.add_argument("--reverse", action="store_true", help="以相反顺序运行三种模式")
    parser.add_argument("--output", type=Path, default=Path(".cache/w8a8_engine"))
    args = parser.parse_args()
    if min(args.rounds, args.tokens) < 1 or args.blocks * 256 < 2048 + args.tokens - 1:
        parser.error("轮数和输出长度必须为正，缓存至少要放下最长请求")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("显存利用率须在 (0, 1] 内")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != "all":
        run(args)
        return
    for mode in MODES[::-1] if args.reverse else MODES:
        subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--mode", mode], check=True)
    compare(args.output)


if __name__ == "__main__":
    main()
