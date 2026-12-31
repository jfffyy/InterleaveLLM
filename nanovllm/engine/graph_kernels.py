"""单卡 Transformer 主干的纯 Prefill 与分页混合 CUDA Graph。"""
import torch

from nanovllm.utils.context import get_context, reset_context, set_context

MAX_LEN = 512


class DynamicHeadGraph:
    """在串行引擎准备本轮输入之前捕获。预热不写 KV，重放时再填真实槽位。"""

    @torch.inference_mode()
    def __init__(self, runner, batch=4, tokens=1024):
        if not 1 <= batch <= tokens <= batch * MAX_LEN:
            raise ValueError("每条输入的长度必须在 1 到 MAX_LEN 之间")
        if tokens > runner.kv_cache.size(2) * runner.block_size:
            raise ValueError("捕获所需的 KV 槽位不足")
        self.original = runner.run_model
        self.model = runner.model
        self.replays = 0
        self.graph = torch.cuda.CUDAGraph()
        # 桶大小不一定能整除请求数。用整数分界点确保最后一个位置正好是 tokens。
        boundaries = [i * tokens // batch for i in range(batch + 1)]
        self.ids = torch.zeros(tokens, device="cuda", dtype=torch.long)
        # 其他请求可能正在使用任意物理页。-1 保留图内的写入内核，但跳过所有预热写入。
        self.slots = torch.full((tokens,), -1, device="cuda", dtype=torch.int32)
        self.cu_q = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
        self.cu_k = self.cu_q.clone()
        self.pos = torch.cat([torch.arange(b - a, device="cuda")
                              for a, b in zip(boundaries, boundaries[1:])])

        # FlashAttention 的上限固定，实际分界点在每次重放前写入 cu_q、cu_k。
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        set_context(True, self.cu_q, self.cu_k, MAX_LEN, MAX_LEN, self.slots)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(self.ids, self.pos)
                stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.hidden = self.model(self.ids, self.pos)
                stream.synchronize()
        finally:
            reset_context()

    @torch.inference_mode()
    def __call__(self, input_ids, positions, is_prefill, do_sample=True, *, last_len=None):
        ctx = get_context()
        n = input_ids.numel()
        padding = self.ids.numel() - n
        inputs = ((self.ids[:n], input_ids), (self.pos[:n], positions), (self.slots[:n], ctx.slot_mapping))
        boundaries = ((self.cu_q, ctx.cu_seqlens_q), (self.cu_k, ctx.cu_seqlens_k))
        if (not is_prefill or not ctx.is_prefill or ctx.block_tables is not None
                or ctx.int8_pages is not None or ctx.max_seqlen_q != ctx.max_seqlen_k
                or not 0 < ctx.max_seqlen_q <= MAX_LEN
                or n == 0 or padding < 0
                or (padding and (last_len is None or not 0 < last_len <= MAX_LEN - padding))
                or any(src is None or dst.shape != src.shape or dst.dtype != src.dtype
                       or dst.device != src.device for dst, src in inputs + boundaries)):
            return self.original(input_ids, positions, is_prefill, do_sample)

        for dst, src in inputs:
            dst.copy_(src)
        if padding:
            self.ids[n:].zero_()
            self.pos[n:].zero_()
            self.slots[n:].fill_(-1)
        # 仅更新内部边界。末尾一直是捕获时的桶大小，原始 Context 保留真实边界。
        for dst, src in boundaries:
            dst[:-1].copy_(src[:-1])
        self.graph.replay()
        self.replays += 1
        # 即使没人采样也要执行上面的 KV 写入。LM Head 读取本轮 ctx.sample_token_indices。
        return self.model.compute_logits(self.hidden) if do_sample else None


class MixedGraph:
    """固定真实请求数与 query 容量。桶内多出的 token 使用独立的末行。"""

    bucket_width = 1

    @torch.inference_mode()
    def __init__(self, runner, batch, tokens):
        cfg = runner.config
        self.max_k = cfg.max_model_len
        if (cfg.tensor_parallel_size != 1 or cfg.kv_cache_dtype != "auto"
                or not 2 <= batch <= cfg.max_num_seqs
                or not batch <= tokens <= min(batch*self.max_k, cfg.max_num_batched_tokens)):
            raise ValueError("混合图的形状或 KV 配置不受支持")
        width = cfg.mixed_graph_bucket_size
        if width > 1 and tokens % width == 0:
            self.bucket_width = width
        self.max_q = min(tokens - batch + 1, self.max_k)
        blocks = (self.max_k + runner.block_size - 1) // runner.block_size
        self.original = runner.run_model
        self.model = runner.model
        self.replays = 0
        self.graph = torch.cuda.CUDAGraph()
        self.ids = torch.zeros(tokens, device="cuda", dtype=torch.long)
        self.pos = torch.zeros_like(self.ids)
        # 捕获时不写入任何请求的 KV。全零页表给预热的读操作提供有效物理页。
        self.slots = torch.full((tokens,), -1, device="cuda", dtype=torch.int32)
        boundaries = [i * tokens // batch for i in range(batch + 1)]
        if self.bucket_width > 1:
            # 捕获时是空行。重放时这行最多只读一个有效物理页，不占用调度名额。
            boundaries.append(tokens)
        self.pages = torch.zeros((len(boundaries)-1, blocks), dtype=torch.int32, device="cuda")
        self.cu_q = torch.tensor(boundaries, dtype=torch.int32, device="cuda")
        self.cu_k = self.cu_q.clone()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        set_context(True, self.cu_q, self.cu_k, self.max_q, self.max_k, self.slots, block_tables=self.pages)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(self.ids, self.pos)
                stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.hidden = self.model(self.ids, self.pos)
                stream.synchronize()
        finally:
            reset_context()

    @torch.inference_mode()
    def __call__(self, input_ids, positions, is_prefill, do_sample=True):
        ctx = get_context()
        pages = ctx.block_tables
        n = input_ids.numel()
        padding = self.ids.numel() - n
        bucketed = self.bucket_width > 1
        batch = self.pages.shape[0] - int(bucketed)
        if not 0 <= padding < self.bucket_width or padding > min(n//4, self.max_q) or n < batch:
            return self.original(input_ids, positions, is_prefill, do_sample)
        pairs = ((self.ids[:n], input_ids), (self.pos[:n], positions), (self.slots[:n], ctx.slot_mapping),
                 (self.cu_q[:batch+1], ctx.cu_seqlens_q), (self.cu_k[:batch+1], ctx.cu_seqlens_k))
        if (not is_prefill or not ctx.is_prefill or ctx.int8_pages is not None
                or not 0 < ctx.max_seqlen_q <= self.max_q or not ctx.max_seqlen_q <= ctx.max_seqlen_k <= self.max_k
                or pages is None or pages.ndim != 2 or pages.shape[0] != batch
                or not 0 < pages.shape[1] <= self.pages.shape[1]
                or pages.dtype != self.pages.dtype or pages.device != self.pages.device
                or any(src is None or dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device
                       for dst, src in pairs)):
            return self.original(input_ids, positions, is_prefill, do_sample)
        for dst, src in pairs:
            dst.copy_(src)
        if bucketed:
            # cu_q[-1] 为固定桶容量。cu_k 的末端随历史长度变化，全程留在 GPU。
            torch.add(self.cu_k[batch:batch+1], padding, out=self.cu_k[-1:])
            if padding:
                self.ids[n:].zero_()
                self.pos[n:].zero_()
                self.slots[n:].fill_(-1)
        # 页表变窄时清掉旧列。有效列由当前每条请求的 K 长度决定。
        width = pages.shape[1]
        self.pages[:batch, :width].copy_(pages)
        if width < self.pages.shape[1]:
            self.pages[:, width:].zero_()
        self.graph.replay()
        self.replays += 1
        # sample_token_indices 由本轮 StepPlan 决定，包括未完成 Prefill 的情况。
        hidden = self.hidden[:n] if padding else self.hidden
        return self.model.compute_logits(hidden) if do_sample else None
