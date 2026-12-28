"""以固定调度连续执行 31 条 Decode 和 1 条 Prefill，另测页表变化与分块采样。"""
import argparse
import atexit
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.adaptive_prefill import AdaptivePrefill, Shape
from experiments.w8a8_dispatch.bench_engine import save
from experiments.w8a8_dispatch.bench_prefill_online import CONFIG
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler

KEY = Shape("mixed", 32, 95)


def params(n):
    return SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)


def prepare(llm, count, first_len, outputs):
    # 先让一组请求拿到首 token，之后每轮都有相同数量的 Decode。
    seqs = [llm.add_request([10+i]*(first_len if i == 0 else 48+i), params(outputs)) for i in range(count)]
    _, prefill, decode = llm.step()
    if decode or prefill != sum(s.num_prompt_tokens for s in seqs):
        raise AssertionError("未在一步内准备好历史 KV")
    return seqs


@torch.inference_mode()
def stream(llm, route, steps):
    runner = llm.model_runner
    runner.kv_cache.zero_()
    router = route.activate() if route else nullcontext()
    rows = []
    with patch.object(llm, "scheduler", Scheduler(runner.config)), router:
        seqs = prepare(llm, 31, 240, steps+1)
        short = params(1)
        for i in range(steps):
            replays = route.stats["mixed_replays"] if route else 0
            captures = route.stats["mixed_captures"] if route else 0
            start = perf_counter()
            seqs.append(llm.add_request([500+i]*64, short))
            _, prefill, decode = llm.step()
            elapsed = (perf_counter() - start) * 1000
            if (prefill, decode) != (64, 31):
                raise AssertionError((i, prefill, decode))
            action = "eager"
            if route and route.stats["mixed_replays"] > replays:
                action = "capture" if route.stats["mixed_captures"] > captures else "reuse"
            rows.append(dict(step=i+1, action=action, step_ms=elapsed))
        if not llm.is_finished() or [s.num_completion_tokens for s in seqs] != [steps+1]*31+[1]*steps:
            raise AssertionError("请求没有按预期完成")
        return rows, [s.completion_token_ids for s in seqs]


@torch.inference_mode()
def check_boundaries(llm, route):
    # 沿用压力测试捕获的同一张图，改变历史、Decode 数、分界点和是否需要采样。
    runner = llm.model_runner
    cases = [(31, 257, (64,), False), (30, 33, (32, 33), False),
             (31, 256, (100,), True), (31, 50, (64,), False)]
    for decodes, length, new_lengths, chunk in cases:
        for graph_mode in (False, True):
            runner.kv_cache.zero_()
            with patch.object(llm, "scheduler", Scheduler(runner.config)):
                seqs = prepare(llm, decodes, length, 5)
                seqs.extend(llm.add_request([100+i]*n, params(4)) for i, n in enumerate(new_lengths))
                if chunk:
                    llm.scheduler.max_num_batched_tokens = 95
                before = route.stats["mixed_replays"]
                router = patch.object(runner, "run", route) if graph_mode else nullcontext()
                with router:
                    _, prefill, decode = llm.step()
                if (prefill, decode) != (95-decodes, decodes):
                    raise AssertionError((prefill, decode))
                if seqs[-1].num_completion_tokens != int(not chunk):
                    raise AssertionError("分块 Prefill 采样时机错误")
                if not graph_mode:
                    cache = runner.kv_cache.clone()
                elif route.stats["mixed_replays"] != before+1 or not torch.equal(cache, runner.kv_cache):
                    raise AssertionError("未走混合图或分页 KV 不一致")
                while not llm.is_finished():
                    llm.step()
                answers = [s.completion_token_ids for s in seqs]
                if not graph_mode:
                    reference = answers
                elif answers != reference:
                    raise AssertionError("后续 Decode 输出不一致")
        del cache
        print("KV / output OK", decodes, length, new_lengths, "chunk", chunk)


def check_recapture(llm, folder):
    """限制一张图，交替使用两种任务，验证淘汰后重新学习的门槛。"""
    route = AdaptivePrefill(llm.model_runner, max_graphs=1)
    _, first = stream(llm, route, 80)
    threshold = route.gate.threshold(KEY)
    if route.stats["mixed_captures"] != 1 or threshold is None:
        raise AssertionError("首次混合图没有足够的实测收益")
    with route.activate(), patch.object(llm, "scheduler", Scheduler(llm.model_runner.config)):
        for i in range(64):
            for j, n in enumerate((80, 80, 96)):
                llm.add_request([2000 + 3*i + j]*n, params(1))
            llm.step()
            if route.stats["pure_captures"]:
                break
    if list(route.cache.order) != [(3, 256)]:
        raise AssertionError("纯 Prefill 图未按 LRU 替换混合图")
    _, second = stream(llm, route, 80)
    if first != second or route.cache.evictions != 2 or route.stats["mixed_captures"] != 2:
        raise AssertionError("重新捕获或输出核对失败")
    save(folder / "recapture.csv", list(route.events))
    print("after eviction", threshold, "observed recapture", route.events[-1])


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, **dict(CONFIG, num_kvcache_blocks=64))
    atexit.unregister(llm.exit)
    try:
        stream(llm, None, 4)  # 算子预热
        rows, summary = [], []
        for iteration in range(1, args.rounds+1):
            route = AdaptivePrefill(llm.model_runner)
            answers = {}
            order = ("eager", "v22") if iteration % 2 else ("v22", "eager")
            for mode in order:
                use_graph = mode == "v22"
                data, answers[mode] = stream(llm, route if use_graph else None, args.steps)
                if mode == order[0]:
                    snapshot = llm.model_runner.kv_cache.clone()
                elif not torch.equal(snapshot, llm.model_runner.kv_cache):
                    raise AssertionError("整轮结束后的 KV 内容有变化")
                rows.extend(dict(round=iteration, mode=mode, **row) for row in data)
                ms = sum(r["step_ms"] for r in data)
                line = dict(round=iteration, mode=mode, steps=args.steps, duration_ms=ms,
                            tok_s=32*args.steps*1000/ms, step_p50_ms=median(r["step_ms"] for r in data),
                            captures=sum(r["action"] == "capture" for r in data),
                            reuse=sum(r["action"] == "reuse" for r in data),
                            capture_step=next((r["step"] for r in data if r["action"] == "capture"), None),
                            capture_ms=route.stats["capture_ms"] if use_graph else 0,
                            next_threshold=route.gate.threshold(KEY) if use_graph else None)
                summary.append(line)
                print(line)
            del snapshot
            if answers["eager"] != answers["v22"]:
                raise AssertionError("相同调度下出现输出差异")
            if route.stats["mixed_captures"] != 1 or route.stats["mixed_replays"] < 2:
                raise AssertionError("没有捕获并复用混合图，请检查设备耗时和建图阈值")
            if iteration == 1:
                check_boundaries(llm, route)
            del route
        save(args.output / "steps.csv", rows)
        save(args.output / "summary.csv", summary)
        if args.verify_recapture:
            check_recapture(llm, args.output)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=Path(".cache/day28/v22/stream"))
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--verify-recapture", action="store_true", help="再测一次淘汰后的动态门槛")
    args = parser.parse_args()
    if args.rounds < 1 or not 2 <= args.steps <= CONFIG["max_model_len"] - 241:
        parser.error("请指定正轮数，并保证最长请求能放入上下文")
    main(args)
