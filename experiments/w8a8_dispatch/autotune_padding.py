"""V14 单卡 Prefill 实验。启动时标定每个桶，推理只读内存中的整数阈值。"""
import argparse
import atexit
from functools import partial
from importlib.metadata import version
from itertools import groupby
import math
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic

import torch

from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.profile_dynamic_head import DynamicHeadGraph, MAX_LEN
from experiments.w8a8_dispatch.profile_padding import (
    BATCH, LARGE_BATCH, LARGE_SIZES, PERCENTAGES, SIZES, PaddedPrefill, measure_cases, trial,
)
from nanovllm import LLM
from nanovllm.kernels.w8a8.autotune import cache_path, prepare, source_hash
from nanovllm.kernels.w8a8.runtime import environment

BUCKETS = {BATCH: SIZES, LARGE_BATCH: LARGE_SIZES}
GRID = {BATCH: PERCENTAGES, LARGE_BATCH: tuple(range(0, 21, 2))}
ROOT = Path(".cache/day28/v14")


def padding_grid(batch, size):
    # 总长度必须严格大于前一个桶，否则二分会选更小的桶。末条固定 64。
    previous = max((s for s in BUCKETS[batch] if s < size), default=0)
    upper = min(size - previous - 1, MAX_LEN - 64)
    return sorted({min(upper, round(size * p / 100)) for p in GRID[batch]})


def point_stats(pairs):
    """奇数对 Eager 先跑，偶数对 Graph 先跑。正的差值表示 Graph 节省时间。"""
    saved = [eager - graph for eager, graph in pairs]
    wins = sum(d > 0 for d in saved)
    stable = (3 * wins >= 2 * len(saved) and median(saved[::2]) > 0 and median(saved[1::2]) > 0)
    return dict(wins=wins, pairs=len(saved), saved_ms=median(saved), stable=stable)


def padding_limit(samples):
    """取从零开始连续通过的最大实测填充量。None 表示连精确命中也回退。"""
    limit = None
    for padding in sorted(samples, key=int):
        if not point_stats(samples[padding])["stable"]:
            break
        limit = int(padding)
    return limit


def valid_result(shape, entry, *, rounds):
    batch, size, max_len = shape
    if (size not in BUCKETS.get(batch, ()) or max_len != MAX_LEN or not isinstance(entry, dict)
            or "max_padding" not in entry or not isinstance(entry.get("samples"), dict)):
        return False
    samples = entry["samples"]
    expected = set(map(str, padding_grid(batch, size)))
    if set(samples) != expected:
        return False
    for pairs in samples.values():
        if not isinstance(pairs, list) or len(pairs) != rounds:
            return False
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or any(
                    type(t) not in (int, float) or not 0 < t < math.inf for t in pair):
                return False
    limit = entry["max_padding"]
    return (limit is None or type(limit) is int) and limit == padding_limit(samples)


def profile(model, rounds):
    # 沿用 W8A8 的 GPU、驱动、编译环境指纹，去掉只针对 GEMM 的决策参数。
    env = environment()
    for key in ("mode", "rounds", "repeats", "margin", "bias"):
        env.pop(key, None)
    lab = Path(__file__).resolve().parent
    project = lab.parents[1] / "nanovllm"
    files = {name: lab / name for name in ("autotune_padding.py", "profile_dynamic_head.py", "profile_padding.py")}
    for name in ("engine/model_runner.py", "engine/scheduler.py", "engine/llm_engine.py", "engine/graph_kernels.py",
                 "layers/attention.py", "layers/embed_head.py", "layers/w8a8.py", "models/qwen3.py"):
        files[name] = project / name
    cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")), "unknown")
    return dict(env, experiment="v14-prefill", backend="w8a8", kv="bf16", cpu=cpu,
                flash_attn=version("flash-attn"), model=model.name,
                model_config=source_hash({"config": model / "config.json"}),
                code=source_hash(files), pairs=rounds, max_len=MAX_LEN)


def calibrate(llm, graphs, shapes, rounds):
    results = {}
    for batch, group in groupby(sorted(shapes), key=lambda shape: shape[0]):
        selected = {size: graphs[batch, size, MAX_LEN] for _, size, _ in group}
        print(f"标定 {batch} 条请求，桶 {list(selected)}", flush=True)
        cases = [(s, 100 * pad / s, pad) for s in selected for pad in padding_grid(batch, s)]
        rows = measure_cases(llm, selected, rounds, 94, batch, cases)
        for size in selected:
            samples = {}
            for row in rows:
                if row["bucket"] == size:
                    samples.setdefault(str(row["padding"]), []).append([row["eager_ms"], row["graph_ms"]])
            results[batch, size, MAX_LEN] = dict(max_padding=padding_limit(samples), samples=samples)
    return results


class AdaptivePrefill:
    """在引擎空闲的初始化阶段创建。按请求数选路，由 V13 执行二分、校验和重放。"""

    def __init__(self, llm, cache_dir, rounds=12, refresh=False):
        if rounds < 4 or rounds % 2:
            raise ValueError("每个测试点需要至少 4 对，且对数为偶数")
        runner = llm.model_runner
        self.original = runner.run
        env = profile(Path(runner.config.model), rounds)
        self.path = cache_path(cache_dir, env)
        self.graphs = {(b, s, MAX_LEN): DynamicHeadGraph(runner, b, s)
                       for b, sizes in BUCKETS.items() for s in sizes}
        # 即使命中磁盘缓存，也需在当前进程重新捕获绑定显存地址的图。
        start = monotonic()
        self.entries, self.measured = prepare(
            cache_dir, env, self.graphs, partial(calibrate, llm, self.graphs, rounds=rounds),
            refresh=refresh, validate=partial(valid_result, rounds=rounds),
        )
        self.prepare_s = monotonic() - start
        self.routes = {}
        for b, sizes in BUCKETS.items():
            limits = {s: self.entries[b, s, MAX_LEN]["max_padding"] for s in sizes}
            graphs = {s: self.graphs[b, s, MAX_LEN] for s in sizes}
            self.routes[b] = PaddedPrefill(runner, graphs, batch=b, padding_limits=limits)

    def __call__(self, seqs, plan):
        return self.routes.get(len(plan.items), self.original)(seqs, plan)


def report(route, output):
    limits, points = [], []
    for shape, entry in sorted(route.entries.items()):
        batch, size, _ = shape
        limit = entry["max_padding"]
        source = "measured" if shape in route.measured else "cache"
        pct = None if limit is None else round(100 * limit / size, 3)
        limits.append(dict(batch=batch, bucket=size, max_padding=limit, pct=pct, source=source))
        print(f"{batch:2} x {size:4}  {source:8}  max_padding={limit}  pct={pct}")
        for padding, pairs in sorted(entry["samples"].items(), key=lambda item: int(item[0])):
            points.append(dict(batch=batch, bucket=size, padding=int(padding), **point_stats(pairs),
                               allowed=limit is not None and int(padding) <= limit))
    save(output / "limits.csv", limits)
    save(output / "points.csv", points)
    print(f"实测 {len(route.measured)} 个桶，读取 {len(limits)-len(route.measured)} 个桶，"
          f"调优或读取耗时 {route.prepare_s:.4f} s，缓存 {route.path}")


def verify(llm, route, output):
    """换种子和请求长度分布，检查真实重放次数、回退和后续 Decode。"""
    rng = Random(195)
    cases = []
    for (batch, size, _), entry in sorted(route.entries.items()):
        limit = entry["max_padding"]
        previous = max((s for s in BUCKETS[batch] if s < size), default=0)
        # 只测试二分确实会选到此桶的请求。末条改用 48，其余均分。
        for pad in sorted({0, limit or 0, (limit or 0) + 1}):
            if size - pad <= previous:
                continue
            n = size - pad - 48
            counts = tuple(n * (i+1) // (batch-1) - n * i // (batch-1) for i in range(batch-1)) + (48,)
            cases.append((counts, size if limit is not None and pad <= limit else None))
    cap = route.entries[BATCH, 896, MAX_LEN]["max_padding"]
    cases.extend([((200, 300, 300), 896 if cap is not None and cap >= 96 else None),
                  ((100, 250, 450), None), ((200, 300), None)])
    rows = []
    for counts, expected in cases:
        prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in counts]
        before = {k: g.replays for k, g in route.graphs.items()}
        _, ref = trial(llm, prompts, None, max_tokens=4)
        _, actual = trial(llm, prompts, route, max_tokens=4)
        hits = [k[1] for k, g in route.graphs.items() for _ in range(g.replays - before[k])]
        if ref != actual or hits != ([] if expected is None else [expected]):
            raise AssertionError((counts, expected, hits, ref, actual))
        rows.append(dict(batch=len(counts), total=sum(counts), counts=counts,
                         path=expected or "eager", matched=True))
    save(output / "verify.csv", rows)
    print(f"独立输入验证通过 {len(rows)} 组，每条生成 4 个 token")


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=LARGE_BATCH,
              max_num_batched_tokens=max(LARGE_SIZES), max_model_len=1024, decode_first=True,
              num_kvcache_blocks=2*LARGE_BATCH, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        route = AdaptivePrefill(llm, args.cache_dir, args.rounds, args.refresh)
        report(route, args.output)
        if args.verify:
            verify(llm, route, args.output)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache")
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--refresh", action="store_true", help="忽略已有记录，重新标定")
    parser.add_argument("--verify", action="store_true", help="在标定结束后对照 Eager 检查独立请求")
    main(parser.parse_args())
