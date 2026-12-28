"""对比 W8A8 Prefill 的 Eager 和 CUDA Graph，可选用两个等长输入桶。"""
import argparse
import atexit
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import CLOCK_MONOTONIC_RAW, clock_gettime
from unittest.mock import patch

import torch

from experiments.w8a8_dispatch.bench_engine import CountGraph, METRICS, PROMPT_LEN, save, trial
from bench_kv_attention import TEXTS
from nanovllm import LLM, SamplingParams
from nanovllm.utils.context import get_context, reset_context, set_context

BATCH = 32
TOKENS = BATCH * PROMPT_LEN
BUCKETS = ((BATCH, PROMPT_LEN), (16, 128))


def clock():
    return clock_gettime(CLOCK_MONOTONIC_RAW)


def prefill_key(ctx, total_tokens, do_sample):
    """只读取主机已有的长度与张量形状，避免将 GPU 上的累积长度拷回 CPU。"""
    if (not ctx.is_prefill or not do_sample or ctx.block_tables is not None
            or ctx.int8_pages is not None or ctx.cu_seqlens_q is None
            or ctx.cu_seqlens_k is None or ctx.sample_token_indices is None):
        return None
    batch = ctx.cu_seqlens_q.numel() - 1
    length = ctx.max_seqlen_q
    # 每条长度都不超过最大值，总数等于 batch * 最大值时才可能全部等长。
    if (batch <= 0 or length <= 0 or total_tokens != batch * length
            or ctx.max_seqlen_k != length or ctx.cu_seqlens_k.numel() != batch + 1
            or ctx.sample_token_indices.numel() != batch):
        return None
    return batch, length


class FixedPrefill:
    """每个桶拥有独立的静态张量、图和输出。只在没有活动请求时捕获。"""
    def __init__(self, runner, batch=BATCH, length=PROMPT_LEN):
        self.eager = runner.run_model
        self.block_size = runner.block_size
        if not (0 < length <= self.block_size and 0 < 2*batch <= runner.kv_cache.size(2)):
            raise ValueError("验证要求每条输入能放进一页，且 KV 池可容纳两批输入")
        self.batch, self.length = batch, length
        self.ids = torch.zeros(batch*length, dtype=torch.int64, device="cuda")
        self.pos = torch.arange(length, device="cuda").repeat(batch)
        self.cu_q = torch.arange(batch+1, device="cuda", dtype=torch.int32) * length
        self.cu_k = self.cu_q.clone()
        self.last = self.cu_q[1:].long() - 1
        self.slots = self.mapping(0)
        self.graph = torch.cuda.CUDAGraph()

    def mapping(self, first_page):
        pages = torch.arange(first_page, first_page+self.batch, device="cuda", dtype=torch.int32)
        offset = torch.arange(self.length, device="cuda", dtype=torch.int32)
        return (pages[:, None] * self.block_size + offset).flatten()

    def forward(self):
        return self.eager(self.ids, self.pos, True, True)

    @torch.inference_mode()
    def capture(self, stream, pool=None):
        # 两种对照都在同一条侧流上预热和捕获，唯一的不同是是否传入已有池。
        set_context(True, self.cu_q, self.cu_k, self.length, self.length, self.slots,
                    sample_token_indices=self.last)
        try:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.forward()
                stream.synchronize()
                torch.cuda.empty_cache()
                t = clock()
                with torch.cuda.graph(self.graph, pool=pool, stream=stream):
                    self.logits = self.forward()
                stream.synchronize()
                return (clock()-t)*1000
        finally:
            reset_context()

    @torch.inference_mode()
    def check(self, runner, page):
        # 在下一次重放前完成比较。此时没有活动请求，可清空目标区域。
        set_context(True, self.cu_q, self.cu_k, self.length, self.length, self.slots,
                    sample_token_indices=self.last)
        try:
            self.ids.random_(10, 20000)
            self.slots.copy_(self.mapping(page))
            ref = self.forward()
            kv = runner.kv_cache[:, :, page:page+self.batch, :self.length]
            target = kv.clone()
            kv.zero_()
            self.graph.replay()
            if not torch.equal(ref, self.logits) or not torch.equal(kv, target):
                raise RuntimeError(f"重放与 Eager 的 logits 或 KV 不一致，起始页 {page}")
        finally:
            reset_context()

    @torch.inference_mode()
    def replay(self, input_ids, positions, ctx):
        pairs = ((self.ids, input_ids), (self.pos, positions), (self.slots, ctx.slot_mapping),
                 (self.cu_q, ctx.cu_seqlens_q), (self.cu_k, ctx.cu_seqlens_k),
                 (self.last, ctx.sample_token_indices))
        if any(src is None or dest.shape != src.shape or dest.dtype != src.dtype
               or dest.device != src.device for dest, src in pairs):
            return None
        for dest, src in pairs:
            dest.copy_(src)
        self.graph.replay()
        # 返回的是可复用的输出。调用方在下一次重放前已采样并取回 token ID。
        return self.logits

    @torch.inference_mode()
    def trace(self, repeats):
        # 每个区间只含一次同输入前向，排除输入拷贝、采样和 Decode。
        set_context(True, self.cu_q, self.cu_k, self.length, self.length, self.slots,
                    sample_token_indices=self.last)
        try:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(repeats):
                    for name, op in (("eager", self.forward), ("graph", self.graph.replay)):
                        with torch.cuda.nvtx.range("prefill_" + name):
                            op()
                            torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
        finally:
            reset_context()


class PrefillBuckets:
    """用 (请求数, 每条长度) 查找已有图。未命中时走原来的 run_model。"""
    def __init__(self, runner, graphs, *, share_pool=False):
        self.eager = runner.run_model
        self.graphs = graphs
        self.paths = Counter()
        self.stream = torch.cuda.current_stream() if share_pool else None

    def __call__(self, input_ids, positions, is_prefill, do_sample=True):
        if is_prefill:
            ctx = get_context()
            key = prefill_key(ctx, input_ids.numel(), do_sample)
            graph = self.graphs.get(key)
            # 两张图各自读取本批输入，不依赖上次的 logits。共享池只在指定流串行重放。
            allowed = self.stream is None or torch.cuda.current_stream() == self.stream
            if graph is not None and allowed:
                logits = graph.replay(input_ids, positions, ctx)
                if logits is not None:
                    self.paths[key] += 1
                    return logits
            self.paths[None] += 1
        return self.eager(input_ids, positions, is_prefill, do_sample)


def replay_keys(graphs, order):
    if order is None:
        return tuple(graphs)
    return tuple(BUCKETS[0] if name == "A" else BUCKETS[1] for name in order)


def compare(llm, router, args):
    runner = llm.model_runner
    counts = Counter()
    runner.graphs = {b: CountGraph(g, b, counts) for b, g in runner.graphs.items()}
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    doc = llm.tokenizer.encode(TEXTS["document"])
    doc = doc * (max(length for _, length in BUCKETS) // len(doc) + 1)
    # 三种输入都是 2048 个 token。最后一组即使请求数也相同，仍应回退。
    keys = replay_keys(router.graphs, args.replay_order)
    cases = [(f"{b}x{length}", [length]*b, (b, length)) for b, length in keys]
    if args.buckets:
        cases.append(("mixed", [63, 65]*16, None))
    rows = []
    for r in range(args.rounds+2):
        for step, (case, lengths, expected) in enumerate(cases):
            # 同一轮连续重放同一个桶时也更换 token，避免旧输出碰巧通过校验。
            base = 1000 + (r*len(cases)+step)*BATCH % 20000
            prompts = [[base+i]+doc[:length-1] for i, length in enumerate(lengths)]
            reference = None
            order = ("eager", "graph") if r % 2 == 0 else ("graph", "eager")
            for position, mode in enumerate(order, start=1):
                router.paths.clear()
                wrapper = patch.object(runner, "run_model", router) if mode == "graph" else nullcontext()
                with wrapper:
                    row, tokens = trial(llm, prompts, params, counts, clock=clock)
                wanted = {expected: 1} if mode == "graph" else {}
                if router.paths != wanted or row["bucket"] != len(prompts):
                    raise RuntimeError(f"{case} Prefill 选择异常 {router.paths} 或 Decode 桶错误")
                if reference is not None and reference != tokens:
                    raise RuntimeError(f"{case} 第 {r+1} 对请求输出不一致")
                reference = tokens
                if r >= 2:
                    path = "eager" if mode == "eager" else ("fallback" if expected is None else case)
                    rows.append(dict(case=case, sample=r-1, step=step+1, mode=mode,
                                     path=path, position=position, **row))
    save(args.output/"rounds.csv", rows)
    summary = []
    for case in dict.fromkeys(name for name, _, _ in cases):
        for mode in ("eager", "graph"):
            subset = [r for r in rows if r["case"] == case and r["mode"] == mode]
            summary.append(dict(case=case, mode=mode, path=subset[0]["path"],
                                **{k:median(row[k] for row in subset) for k in METRICS}))
            print(summary[-1])
    save(args.output/"summary.csv", summary)
    total = args.rounds * sum(len(lengths) for _, lengths, _ in cases)
    print(f"Matched {total} greedy outputs, {params.max_tokens} tokens each")


def capture_buckets(runner, args):
    keys = BUCKETS if args.buckets else BUCKETS[:1]
    if args.reverse:
        keys = keys[::-1]
    stream = torch.cuda.Stream()
    graphs, pools, rows = {}, set(), []
    pool = None
    for key in keys:
        bucket = FixedPrefill(runner, *key)
        elapsed = bucket.capture(stream, pool)
        graphs[key] = bucket
        handle = bucket.graph.pool()
        if args.share_pool:
            pool = handle
        pools.add(handle)
        if len(pools) != (1 if args.share_pool else len(graphs)):
            raise RuntimeError("实际图内存池数量与实验配置不同")
        # 只统计 Prefill 图池，按池句柄去重。模型、Decode 图和 KV 池不在其中。
        segments = [s for p in pools for s in torch.cuda.memory_snapshot(p)]
        if not segments or any(s["segment_pool_id"] not in pools for s in segments):
            raise RuntimeError("当前分配器无法单独统计图池")
        rows.append(dict(policy="shared" if args.share_pool else "private",
                         bucket=f"{key[0]}x{key[1]}", capture_ms=elapsed, pools=len(pools),
                         reserved_mib=sum(s["total_size"] for s in segments)/2**20,
                         allocated_mib=sum(s["allocated_size"] for s in segments)/2**20))
        print(rows[-1], flush=True)
    save(args.output/"memory.csv", rows)
    for offset in (0, 1):
        for step, key in enumerate(replay_keys(graphs, args.replay_order)):
            bucket = graphs[key]
            bucket.check(runner, ((offset+step) % 2)*bucket.batch)
    print("Changed inputs and KV slots: exact logits and KV match", flush=True)
    return graphs


def main(args):
    torch.manual_seed(94)
    llm = LLM(args.model, linear_backend="w8a8", max_num_seqs=BATCH,
              max_num_batched_tokens=TOKENS, max_model_len=256, decode_first=True,
              num_kvcache_blocks=2*BATCH, gpu_memory_utilization=0.75, enforce_eager=False)
    atexit.unregister(llm.exit)
    try:
        graphs = capture_buckets(llm.model_runner, args)
        if args.trace:
            graphs[BUCKETS[0]].trace(args.trace)
        else:
            compare(llm, PrefillBuckets(llm.model_runner, graphs, share_pool=args.share_pool), args)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--share-pool", action="store_true", help="两张 Prefill 图共享一个私有池")
    parser.add_argument("--reverse", action="store_true", help="先捕获 B，默认也先重放 B")
    parser.add_argument("--replay-order", type=str.upper, help="指定重放顺序，例如 AAABAB，A 为 32×64，B 为 16×128")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--buckets", action="store_true", help="交替测试 32×64、16×128 和变长回退")
    mode.add_argument("--trace", type=int, default=0, help="只跟踪指定对数的前向，排除计时实验")
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 2 or args.trace < 0:
        parser.error("计时轮数应为正偶数，跟踪次数应非负")
    if (args.share_pool or args.reverse or args.replay_order is not None) and not args.buckets:
        parser.error("--share-pool、--reverse 和 --replay-order 需要 --buckets")
    if args.replay_order is not None and (not args.replay_order or set(args.replay_order) - {"A", "B"}):
        parser.error("--replay-order 只能由 A 和 B 组成")
    if args.output is None:
        if args.share_pool or args.reverse:
            policy = "shared" if args.share_pool else "private"
            args.output = Path(".cache/day28/pools") / (policy + ("_ba" if args.reverse else "_ab"))
        else:
            args.output = Path(".cache/day28/buckets" if args.buckets else ".cache/day28/prefill")
        if args.replay_order:
            args.output = args.output / args.replay_order
    args.output.mkdir(parents=True, exist_ok=True)
    main(args)
