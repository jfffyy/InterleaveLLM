"""固定贪心输出，对比单模型和不同 k。吞吐测试和 CUDA Event 分析分开运行。"""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

from bench_online import run_requests

PROMPTS = ["The first five positive integers are", "1 + 1 =", "用一句话介绍长江。", "The color of snow is"]
STAGES = ("prepare", "draft_first", "draft_next", "target", "verify")


class StageTimer:
    """每个微批从 start 重新计时。最后统一读事件，阶段之间不插入同步。"""

    def __init__(self):
        self.events = []

    def __call__(self, stage):
        import torch

        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((stage, event))

    def totals_ms(self):
        times = Counter()
        if self.events:
            self.events[-1][1].synchronize()
        for (_, start), (stage, end) in zip(self.events, self.events[1:]):
            if stage != "start":
                times[stage] += start.elapsed_time(end)
        return {name: times[name] for name in STAGES}


def acceptance(stats):
    # ignore_eos=True 时每个参与验证的请求恰好多返回一个修正或奖励 token。
    rows = stats["speculative_rows"]
    proposed = stats["draft_tokens"]
    outputs = stats["speculative_outputs"]
    return dict(acceptance=(outputs - rows) / proposed if proposed else None,
                tokens_per_row=outputs / rows if rows else None)


def trial(llm, prompts, params, reference):
    before = Counter(llm.scheduler_stats)
    replays = llm.model_runner.draft_graph_replays
    result = run_requests(llm, prompts, params)
    stats = Counter(llm.scheduler_stats) - before
    stats["draft_graph_replays"] = llm.model_runner.draft_graph_replays - replays
    ids = [row["token_ids"] for row in result["requests"]]
    if any(len(row) != params.max_tokens for row in ids):
        raise RuntimeError("实际输出与设定长度不符")
    if reference is not None and ids != reference:
        raise RuntimeError("贪心输出与普通解码不同，停止比较速度")
    prefill_ms = decode_ms = 0.
    for step in result["steps"]:
        elapsed = step["end_ms"] - step["start_ms"]
        if step["prefill_tokens"]:
            prefill_ms += elapsed
        else:
            decode_ms += elapsed
    return ids, dict(prefill_ms=prefill_ms, decode_ms=decode_ms,
                     total_ms=result["summary"]["duration_ms"], stats=stats)


def measure(llm, prompts, params, reference, warmup, repeats):
    import torch

    for _ in range(warmup):
        reference, _ = trial(llm, prompts, params, reference)
    torch.cuda.synchronize()
    runs = [trial(llm, prompts, params, reference)[1] for _ in range(repeats)]
    stats = sum((r["stats"] for r in runs), Counter())
    summary = {key: median(r[key] for r in runs) for key in ("total_ms", "prefill_ms", "decode_ms")}
    summary["tok_s"] = 1000 * len(prompts) * params.max_tokens / summary["total_ms"]
    summary["draft_graph_replays"] = stats["draft_graph_replays"] / repeats
    summary.update(acceptance(stats))

    # 首 token 来自 Prefill，Decode 还可能包含 k=0 的普通步骤。只拆分实际投机步骤。
    if stats["speculative_steps"]:
        timer = StageTimer()
        with patch.object(llm.model_runner, "speculative_mark", timer):
            _, trace = trial(llm, prompts, params, reference)
        times = timer.totals_ms()
        steps = trace["stats"]["speculative_steps"]
        summary["stage_ms_per_step"] = {name: ms / steps for name, ms in times.items()}
        summary["draft_share"] = (times["draft_first"] + times["draft_next"]) / sum(times.values())
    return reference, dict(summary=summary, runs=runs)


def run(args):
    import torch
    from nanovllm import LLM, SamplingParams

    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)
    config = dict(enforce_eager=not args.cuda_graph, max_num_batched_tokens=512, max_num_seqs=12,
                  max_model_len=768, num_kvcache_blocks=25, gpu_memory_utilization=0.78)
    results = []
    references = {}
    baseline = {}
    for ks in ([0], args.ks):
        # 单模型对照不加载草稿模型。双模型按最大的 k 预留空间，再测试更小的 k。
        llm = LLM(args.model_path, draft_model=args.draft_model if max(ks) else None,
                  speculative_k=max(ks), **config)
        try:
            for batch in (1, 4):
                for k in ks:
                    llm.scheduler.speculative_k = k
                    refs, result = measure(llm, PROMPTS[:batch], params, references.get(batch),
                                           args.warmup, args.repeats)
                    references[batch] = refs
                    summary = result["summary"]
                    if not k:
                        baseline[batch] = summary["tok_s"]
                    summary["speedup"] = summary["tok_s"] / baseline[batch]
                    results.append(dict(batch=batch, k=k, **result))
                    print(f"batch={batch} k={k}  {summary['tok_s']:.2f} tok/s  "
                          f"{summary['speedup']:.2f}x  Decode {summary['decode_ms']:.2f} ms"
                          f"  草稿图重放 {summary['draft_graph_replays']:.1f} 次", flush=True)
                    if "stage_ms_per_step" in summary:
                        times = summary["stage_ms_per_step"]
                        print(f"  接受率 {summary['acceptance']:.1%}  每请求每轮 {summary['tokens_per_row']:.2f} token"
                              f"  草稿占比 {summary['draft_share']:.1%}  投机轮均耗时(ms) "
                              + " ".join(f"{name}={value:.3f}" for name, value in times.items()), flush=True)
        finally:
            llm.exit()
        del llm
        torch.cuda.empty_cache()
    if args.output:
        report = dict(gpu=torch.cuda.get_device_name(), config=config, model=args.model_path,
                      draft=args.draft_model, warmup=args.warmup, repeats=args.repeats,
                      max_tokens=args.max_tokens, prompts=PROMPTS, results=results)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="/mnt/d/sdxx/models/Qwen3-1.7B")
    parser.add_argument("--draft-model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--ks", type=int, nargs="+", choices=range(1, 33), default=[1, 2, 4])
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cuda-graph", action="store_true", help="基线和双模型都启用 Decode CUDA Graph")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.warmup, args.repeats) < 1 or args.max_tokens < 3:
        parser.error("预热与测量次数均需为正，至少输出 3 个 token")
    run(args)


if __name__ == "__main__":
    main()
