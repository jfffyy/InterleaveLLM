"""单卡实验。在同一张 Prefill 图外按 StepPlan 选择需要采样的行。"""
import argparse
import atexit
from contextlib import nullcontext
from pathlib import Path
from random import Random
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.bench_engine import save
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.graph_kernels import DynamicHeadGraph, MAX_LEN

BATCH, TOKENS = 4, 1024
EVEN = (256, 256, 256, 256)
UNEVEN = (100, 200, 300, 424)
PROMPTS = (100, 200, 300, 800)
# 本轮处理长度、完整输入长度、预期采样行。后两组手工构造多个未完成的请求。
CASES = (
    (EVEN, EVEN, [255, 511, 767, 1023]),
    (UNEVEN, PROMPTS, [99, 299, 599]),
    (UNEVEN, (180, 200, 700, 424), [299, 1023]),
    (EVEN, (400, 400, 400, 400), []),
)


def make_batch(scheduler, counts, totals, seed):
    rng = Random(seed)
    seqs = []
    # 刻意换物理页，覆盖跨页及不同批次写入不同位置的情况。
    pages = list(range(len(scheduler.block_manager.blocks)))
    rng.shuffle(pages)
    for count, total in zip(counts, totals, strict=True):
        seq = Sequence([rng.randrange(10, 20000) for _ in range(total)], SamplingParams(temperature=0))
        seq.num_scheduled_tokens = count
        seq.block_table = [pages.pop() for _ in range(seq.num_blocks)]
        seqs.append(seq)
    return seqs, scheduler._build_plan(seqs, [])


@torch.inference_mode()
def check_batch(llm, graph, counts, totals, expected_rows, seed, *, route=None):
    runner = llm.model_runner
    seqs, plan = make_batch(llm.scheduler, counts, totals, seed)
    _, rows = plan.get_sample_indices()
    if rows != expected_rows:
        raise AssertionError((rows, expected_rows))

    # 两次从相同的空 KV 池开始。比较整个池，同时检查意外写入。
    hidden, logits = [], []
    runner.kv_cache.zero_()
    with runner.model.register_forward_hook(lambda m, args, out: hidden.append(out)), \
         runner.model.lm_head.register_forward_hook(lambda m, args, out: logits.append(out)):
        ref = runner.run(seqs, plan)
    kv = runner.kv_cache.clone()
    runner.kv_cache.zero_()
    before = graph.replays
    wrapper = patch.object(runner, "run_model", graph) if route is None else nullcontext()
    with wrapper, \
         runner.model.lm_head.register_forward_hook(lambda m, args, out: logits.append(out)):
        actual = (runner.run if route is None else route)(seqs, plan)

    valid = graph.hidden[:sum(counts)]
    if graph.replays != before + 1 or not torch.equal(hidden[0], valid):
        raise AssertionError("未重放一次或 hidden states 与 Eager 不符")
    if not torch.equal(kv, runner.kv_cache):
        raise AssertionError("KV 写入与 Eager 不符")
    if len(logits) != (2 if rows else 0):
        raise AssertionError("LM Head 调用次数不符")
    if rows and (logits[0].size(0) != len(rows) or not torch.equal(logits[0], logits[1])):
        raise AssertionError("输出行数或 logits 不符")
    if actual != ref or [t is not None for t in actual] != [a == b for a, b in zip(counts, totals)]:
        raise AssertionError("采样结果或回填位置不符")
    return dict(replay=graph.replays, counts=counts, totals=totals, sample_indices=rows,
                hidden=list(valid.shape), logits=list(logits[1].shape) if rows else None,
                token_ids=actual, matches_eager=True)


@torch.inference_mode()
def check_generation(llm, graph):
    """用真实调度器跑完 4 个请求，对照有历史 KV 的第二轮和最后的 Decode。"""
    rng = Random(94)
    prompts = [[rng.randrange(10, 20000) for _ in range(n)] for n in PROMPTS]
    runner = llm.model_runner
    runs = []
    before = graph.replays
    for route in (runner.run_model, graph):
        # 每种模式使用独立的块管理器和清空的 KV 池，避免跨模式复用前缀。
        runner.kv_cache.zero_()
        with patch.object(llm, "scheduler", Scheduler(runner.config)), patch.object(runner, "run_model", route):
            params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True)
            seqs = [llm.add_request(p, params) for p in prompts]
            steps = []
            while not llm.is_finished():
                _, prefill, decode = llm.step()
                steps.append(dict(prefill=prefill, decode=decode, cached_d=seqs[-1].num_cached_tokens,
                                  generated=[s.num_completion_tokens for s in seqs]))
            runs.append((steps, [s.completion_token_ids for s in seqs]))
    if runs[0] != runs[1] or graph.replays != before + 1:
        raise AssertionError("端到端输出或重放次数不符")
    if [(s["prefill"], s["decode"]) for s in steps] != [(1024, 0), (376, 3), (0, 1)]:
        raise AssertionError(steps)
    if steps[0]["cached_d"] != 424 or steps[1]["cached_d"] != 800:
        raise AssertionError(steps)
    return steps


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=BATCH, max_num_batched_tokens=TOKENS,
              max_model_len=1024, decode_first=True, num_kvcache_blocks=16, enforce_eager=True)
    atexit.unregister(llm.exit)
    try:
        print(torch.cuda.get_device_name(), args.model, torch.__version__)
        graph = DynamicHeadGraph(llm.model_runner)
        results = []
        for i, case in enumerate(CASES):
            result = check_batch(llm, graph, *case, seed=94 + i)
            print(result)
            results.append(result)
        steps = check_generation(llm, graph)
        print("generation matches eager", steps)
        save(args.output / "dynamic-head.csv", results)
        save(args.output / "generation.csv", steps)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=Path(".cache/day28/dynamic-head"))
    main(parser.parse_args())
