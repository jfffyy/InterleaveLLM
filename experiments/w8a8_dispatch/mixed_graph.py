"""单卡 BF16 KV 的混合批次 CUDA Graph。只有 Transformer 主干在图内。"""
import torch

from nanovllm.utils.context import get_context, reset_context, set_context


class MixedGraph:
    """固定请求数和本轮 query 总量，重放前更新各请求的 query、历史长度和页表。"""

    @torch.inference_mode()
    def __init__(self, runner, batch, tokens):
        cfg = runner.config
        self.max_k = cfg.max_model_len
        if (cfg.tensor_parallel_size != 1 or cfg.kv_cache_dtype != "auto"
                or not 2 <= batch <= cfg.max_num_seqs
                or not batch <= tokens <= min(batch*self.max_k, cfg.max_num_batched_tokens)):
            raise ValueError("混合图的形状或 KV 配置不受支持")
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
        self.pages = torch.zeros((batch, blocks), dtype=torch.int32, device="cuda")
        boundaries = [i * tokens // batch for i in range(batch + 1)]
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
        pairs = ((self.ids, input_ids), (self.pos, positions), (self.slots, ctx.slot_mapping),
                 (self.cu_q, ctx.cu_seqlens_q), (self.cu_k, ctx.cu_seqlens_k))
        if (not is_prefill or not ctx.is_prefill or ctx.int8_pages is not None
                or not 0 < ctx.max_seqlen_q <= self.max_q or not ctx.max_seqlen_q <= ctx.max_seqlen_k <= self.max_k
                or pages is None or pages.ndim != 2 or pages.shape[0] != self.pages.shape[0]
                or not 0 < pages.shape[1] <= self.pages.shape[1]
                or pages.dtype != self.pages.dtype or pages.device != self.pages.device
                or any(src is None or dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device
                       for dst, src in pairs)):
            return self.original(input_ids, positions, is_prefill, do_sample)
        for dst, src in pairs:
            dst.copy_(src)
        # 页表变窄时清掉旧列。有效列由当前每条请求的 K 长度决定。
        width = pages.shape[1]
        self.pages[:, :width].copy_(pages)
        if width < self.pages.shape[1]:
            self.pages[:, width:].zero_()
        self.graph.replay()
        self.replays += 1
        # sample_token_indices 由本轮 StepPlan 决定，包括未完成 Prefill 的情况。
        return self.model.compute_logits(self.hidden) if do_sample else None
