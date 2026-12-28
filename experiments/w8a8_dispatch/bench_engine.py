"""单卡 W8A8 对照。各模式独立进程，正反序各一轮，报告相同请求的端到端耗时。"""
import argparse
import atexit
from collections import Counter
import csv
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

MODES = ("w8a8", "w8a8_dispatch")
BATCHES = (1, 4, 9, 32)
PROMPT_LEN = 64
METRICS = ("ttft_ms", "tpot_ms", "output_tok_s", "add_request_ms", "first_step_ms")


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class CountGraph:
    """只在基准中使用，记录真正回放的桶。"""
    def __init__(self, graph, bucket, counts):
        self.graph, self.bucket, self.counts = graph, bucket, counts

    def replay(self):
        self.counts[self.bucket] += 1
        self.graph.replay()


def trial(llm, prompts, params, replays, *, clock=None):
    import torch
    if clock is None:
        clock = perf_counter
    expected_prefill = sum(map(len, prompts))
    replays.clear()
    torch.cuda.synchronize()
    start = clock()
    # 输入已分词。统计整批请求的创建和入队时间，单位为毫秒。
    seqs = [llm.add_request(prompt, params) for prompt in prompts]
    added = clock()
    # 首轮包含调度、KV 块分配、Prefill、采样和结果回填，中间不插入 CUDA 同步。
    _, prefill, _ = llm.step()
    # step 内的采样把 token ID 传回 CPU，返回时即可供调用方读取。
    first = clock()
    if prefill != expected_prefill or any(s.num_completion_tokens != 1 for s in seqs):
        raise RuntimeError("基准要求所有请求在同一轮得到首 token")
    while not llm.is_finished():
        llm.step()
    torch.cuda.synchronize()
    end = clock()
    if sum(replays.values()) != params.max_tokens - 1 or len(replays) != 1:
        raise RuntimeError(f"Decode 图回放次数异常 {replays}")
    if any(s.num_completion_tokens != params.max_tokens for s in seqs):
        raise RuntimeError("生成长度不符")
    row = dict(batch=len(seqs), bucket=next(iter(replays)), replays=sum(replays.values()),
               ttft_ms=(first-start)*1000, tpot_ms=(end-first)*1000/(params.max_tokens-1),
               output_tok_s=len(seqs)*params.max_tokens/(end-start),
               add_request_ms=(added-start)*1000, first_step_ms=(first-added)*1000)
    return row, [s.completion_token_ids for s in seqs]


def run(args):
    import torch
    from nanovllm import LLM, SamplingParams
    from bench_kv_attention import TEXTS

    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend=args.mode, w8a8_cache_dir=args.cache_dir,
              max_num_seqs=max(BATCHES), max_num_batched_tokens=PROMPT_LEN*max(BATCHES),
              max_model_len=256, num_kvcache_blocks=64, gpu_memory_utilization=0.75,
              decode_first=True, enforce_eager=False)
    atexit.unregister(llm.exit)
    try:
        runner = llm.model_runner
        replays = Counter()
        runner.graphs = {b: CountGraph(g, b, replays) for b,g in runner.graphs.items()}
        prefix = args.output / ("paired" if args.paired else f"{args.run_id}_{args.mode}")
        captures = [dict(M=m,N=n,K=k,path=path,projections=count)
                    for ((m,n,k),path),count in runner.w8a8.captures.items()]
        save(prefix.with_suffix(".captures.csv"), captures)
        print(args.mode, torch.cuda.get_device_name(), torch.__version__, flush=True)
        if args.mode == "w8a8_dispatch" and not any(c["path"] == "v8" for c in captures):
            raise RuntimeError("没有图使用 V8，请先执行 bench_dispatch.py 标定当前环境")
        if args.mode == "w8a8_v12":
            from nanovllm.layers.w8a8 import V12_SHAPES
            selected = {shape:count for (shape,path),count in runner.w8a8.captures.items() if path == "v12"}
            if selected != {shape:len(runner.model.model.layers) for shape in V12_SHAPES}:
                raise RuntimeError(f"V12 捕获与预期不同 {selected}")
        params = SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)
        doc = llm.tokenizer.encode(TEXTS["document"])
        data = doc * (PROMPT_LEN // len(doc) + 2)
        if args.paired:
            run_paired(llm, args, data, params, replays)
            return
        rows, answers = [], []
        order = BATCHES if args.run_id == 1 else reversed(BATCHES)
        for batch in order:
            for step in range(args.rounds + 2):
                base = 1000 + (args.run_id*5000 + step*32) % 20000
                prompts = [[base+i] + data[:PROMPT_LEN-1] for i in range(batch)]
                row, tokens = trial(llm, prompts, params, replays)
                if step < 2:
                    continue
                rows.append(dict(mode=args.mode, run=args.run_id, sample=step-1, **row))
                for i, output in enumerate(tokens):
                    answers.append(dict(batch=batch, sample=step-1, request=i,
                                        tokens=" ".join(map(str,output))))
            print("batch", batch, "graph", row["bucket"], "median",
                  {k: round(median(r[k] for r in rows if r["batch"] == batch), 3)
                   for k in METRICS}, flush=True)
        save(prefix.with_suffix(".rounds.csv"), rows)
        save(prefix.with_suffix(".tokens.csv"), answers)
    finally:
        llm.exit()


def run_paired(llm, args, data, params, replays):
    """固定同一份模型和 KV 池，两套不同的图各有自己的静态张量和内存池。"""
    import torch
    runner = llm.model_runner
    modes = ("w8a8", args.mode)
    state = {args.mode: (runner.graphs, runner.graph_vars, runner.graph_pool)}
    route = runner.w8a8.route
    runner.w8a8.route = None
    runner.w8a8.captures.clear()
    # ModelRunner 初始化时使用模型 dtype 和 CUDA 默认设备。保持两套图的编译条件一致。
    old_dtype, old_device = torch.get_default_dtype(), torch.get_default_device()
    try:
        torch.set_default_dtype(runner.config.hf_config.dtype)
        torch.set_default_device("cuda")
        runner.capture_cudagraph()
    finally:
        torch.set_default_device(old_device)
        torch.set_default_dtype(old_dtype)
        runner.w8a8.route = route
    if any(path != "project" for _,path in runner.w8a8.captures):
        raise RuntimeError("基准图意外捕获了融合内核")
    runner.graphs = {b: CountGraph(g,b,replays) for b,g in runner.graphs.items()}
    state["w8a8"] = (runner.graphs, runner.graph_vars, runner.graph_pool)
    rows, summary, matched = [], [], 0
    for batch in BATCHES:
        for step in range(args.rounds + 2):
            base = 1000 + (step*32) % 20000
            prompts = [[base+i] + data[:PROMPT_LEN-1] for i in range(batch)]
            reference = None
            order = modes if step % 2 == 0 else reversed(modes)
            for position, mode in enumerate(order, start=1):
                runner.graphs, runner.graph_vars, runner.graph_pool = state[mode]
                row, tokens = trial(llm, prompts, params, replays)
                if reference is None:
                    reference = tokens
                elif reference != tokens:
                    i = next(i for i,(a,b) in enumerate(zip(reference,tokens)) if a != b)
                    raise RuntimeError(f"batch={batch}, step={step}, seq={i} 的输出不同 {reference[i]} vs {tokens[i]}")
                elif step >= 2:
                    matched += batch
                if step >= 2:
                    rows.append(dict(mode=mode, sample=step-1, position=position, **row))
        for mode in modes:
            subset = [r for r in rows if r["batch"] == batch and r["mode"] == mode]
            line = dict(batch=batch, bucket=subset[0]["bucket"], mode=mode, trials=len(subset))
            for k in METRICS:
                line[k] = median(r[k] for r in subset)
            print(line, flush=True)
            summary.append(line)
    print(f"Paired: {matched} identical greedy outputs",flush=True)
    save(args.output / "paired_rounds.csv",rows)
    save(args.output / "paired_summary.csv",summary)


def compare(folder):
    all_rows = []
    for run_id in (1,2):
        reference = None
        for mode in MODES:
            prefix = folder / f"{run_id}_{mode}"
            with prefix.with_suffix(".rounds.csv").open() as f:
                all_rows.extend(csv.DictReader(f))
            with prefix.with_suffix(".tokens.csv").open() as f:
                answers = list(csv.DictReader(f))
            if reference is None:
                reference = answers
            else:
                equal = sum(x == y for x,y in zip(reference,answers,strict=True))
                print(f"Run {run_id} identical greedy outputs {equal}/{len(answers)}")
                if equal != len(answers):
                    raise RuntimeError("两种 W8A8 模式有输出差异，请检查原始 token")
    summary = []
    for batch in BATCHES:
        for mode in MODES:
            rows = [r for r in all_rows if r["mode"] == mode and int(r["batch"]) == batch]
            result = dict(batch=batch, bucket=rows[0]["bucket"], mode=mode, trials=len(rows))
            for metric in METRICS:
                result[metric] = median(float(r[metric]) for r in rows)
            summary.append(result)
            print(result)
    save(folder / "summary.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--output", type=Path, default=Path(".cache/w8a8_dispatch_engine"))
    parser.add_argument("--cache-dir")
    parser.add_argument("--paired",action="store_true",help="同进程交替回放两套图")
    parser.add_argument("--mode", choices=(*MODES, "w8a8_v12"))
    parser.add_argument("--run-id", type=int, choices=(1,2), default=1)
    args = parser.parse_args()
    if not (2 <= args.tokens <= 256-PROMPT_LEN and args.rounds > 0):
        parser.error("请设置 2 到 192 个输出 token，轮数至少为 1")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.paired:
        if args.mode == "w8a8":
            parser.error("--paired 已使用 w8a8 作为基线，请指定待比较的方案")
        args.mode = args.mode or "w8a8_dispatch"
        run(args)
    elif args.mode:
        run(args)
    else:
        for run_id, modes in [(1, MODES), (2, reversed(MODES))]:
            for mode in modes:
                subprocess.run([sys.executable,"-B",__file__,*sys.argv[1:],
                                "--mode",mode,"--run-id",str(run_id)],check=True)
        compare(args.output)
