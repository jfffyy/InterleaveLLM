import pickle
import warnings
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import SampleResult, Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.models.models import model_dict
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model
from nanovllm.engine.scheduler import StepPlan
from nanovllm.engine.speculative import MAX_DRAFT_BATCH, run_speculative, verification_workspace
from nanovllm.kernels.kv_attention import SPLIT_SIZES
from nanovllm.kernels.kv_batch import METADATA_HEADER, Int8DecodeBatch
from nanovllm.kernels.kv_copy import CudaBlockCopier


def _graph_batch_sizes(max_bs: int) -> list[int]:
    """保留小批量和 16 的倍数，最后补齐实际并发上限。"""
    sizes = [bs for bs in (1, 2, 4, 8) if bs < max_bs]
    sizes.extend(range(16, max_bs, 16))
    sizes.append(max_bs)
    return sizes


def _int8_graph_buckets(max_bs: int, capacity: int) -> dict[int, tuple[int, ...]]:
    """按请求数预选少量分段容量，避免捕获所有可能的组合。"""
    if not 1 <= max_bs <= capacity:
        raise ValueError("每个请求至少需要一个分段")
    buckets = {}
    bs = 1
    while True:
        sizes = (16, 32, 64, 128) if bs <= 8 else (max(64, bs), max(128, 2 * bs))
        buckets[bs] = tuple(sorted({min(size, capacity) for size in sizes}))
        if bs == max_bs:
            return buckets
        bs = min(2 * bs, max_bs)


def _compact_pages(seqs: list[Sequence], block_size: int) -> tuple[list[list[int]], list[list[int]]]:
    """仅收集本轮有效页。共享前缀只还原一次，预分配但未写入的页不参与。"""
    indices: dict[int, int] = {}
    pages: list[list[int]] = []
    tables: list[list[int]] = []
    for seq in seqs:
        length = seq.num_cached_tokens + seq.num_scheduled_tokens
        row = []
        for i in range((length + block_size - 1) // block_size):
            physical = seq.block_table[i]
            valid = min(block_size, length - i * block_size)
            if physical not in indices:
                indices[physical] = len(pages)
                pages.append([physical, valid])
            index = indices[physical]
            pages[index][1] = max(pages[index][1], valid)
            row.append(index)
        tables.append(row)
    width = max(map(len, tables))
    return pages, [row + [-1] * (width - len(row)) for row in tables]


class ModelRunner:
    # 预热期间还没有分配缓存。
    int8_batch: Int8DecodeBatch | None = None
    graph_manager = None
    draft_model = None
    draft_kv_cache = None
    speculative_mark = None  # 仅性能分析时注册，普通推理不创建 CUDA Event。
    draft_graph_replays = 0

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.model_type = hf_config.model_type
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.int8_graph_replays = 0
        self.int8_graph_fallbacks = 0
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        default_device = torch.get_default_device()
        try:
            torch.set_default_dtype(hf_config.dtype)
            torch.set_default_device("cuda")
            self._init_models(config)
        except Exception:
            dist.destroy_process_group()
            raise
        finally:
            torch.set_default_device(default_device)
            torch.set_default_dtype(default_dtype)
        if config.graph_policy != "off":
            from nanovllm.engine.graph_manager import GraphManager
            self.graph_manager = GraphManager(self)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="nanovllm")
                self.loop()

    def _init_models(self, config: Config):
        hf_config = config.hf_config
        self.model = model_dict[self.model_type](hf_config)
        load_model(self.model, config.model)
        if config.draft_model is not None:
            # 两套权重都常驻后再测峰值，两个模型只初始化一次 NCCL。
            self.draft_model = Qwen3ForCausalLM(config.draft_hf_config)
            load_model(self.draft_model, config.draft_model)
        self.w8a8 = None
        if config.linear_backend != "auto":
            from nanovllm.layers.w8a8 import install_w8a8
            self.w8a8 = install_w8a8(
                self.model,
                dispatch=config.linear_backend in ("w8a8_dispatch", "w8a8_v12") and not config.enforce_eager,
                variant="v12" if config.linear_backend == "w8a8_v12" else "v8",
                cache_dir=config.w8a8_cache_dir,
            )
        self.sampler = Sampler()
        self.warmup_model()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()

    def exit(self):
        if self.graph_manager is not None:
            torch.cuda.synchronize()
            try:
                self.graph_manager.save()
            except (OSError, ValueError) as exc:
                warnings.warn(f"未保存图历史：{exc}")
            self.graph_manager = None
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.draft_graphs, self.graph_pool
        torch.cuda.synchronize()
        if self.w8a8 is not None:
            self.w8a8.close()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self._run(seqs, is_prefill=True, do_sample=True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", None) or (hf_config.hidden_size // hf_config.num_attention_heads)
        int8 = config.kv_cache_dtype == "int8"
        dtype = torch.int8 if int8 else hf_config.dtype
        # 每个 K/V 头的 INT8 向量之外还有一个 FP32 scale。
        head_bytes = head_dim * dtype.itemsize + (4 if int8 else 0)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_bytes
        budget = int(total * config.gpu_memory_utilization - used - peak + current)
        if self.draft_model is not None:
            draft = config.draft_hf_config
            dim = getattr(draft, "head_dim", None) or draft.hidden_size // draft.num_attention_heads
            draft_shape = (self.block_size, draft.num_key_value_heads, dim)
            block_bytes += 2 * draft.num_hidden_layers * self.block_size * draft.num_key_value_heads * dim * draft.dtype.itemsize
            budget -= verification_workspace(config)
        if getattr(config, "graph_policy", "off") != "off":
            # 为按需建图预留目标预算及 10% 的 LRU 缓冲。
            budget -= config.graph_budget_mib * (1 << 20) * 11 // 10
        scratch_per_block = 0
        if int8:
            q_heads = hf_config.num_attention_heads // self.world_size
            batch_size = min(config.max_num_seqs, config.max_num_batched_tokens)
            min_split = min(SPLIT_SIZES)
            capacity = min(65535, batch_size * ((config.max_model_len + min_split - 1) // min_split))
            # 每段有两列任务表和三列更新缓冲。每个请求另有三列元数据和一列槽位映射。
            table_bytes = (capacity * (2 + 3) + batch_size * 4 + METADATA_HEADER) * torch.int32.itemsize
            # 一层的分段输出、最大分数与归一化分母，以及 Prefill 的临时 BF16 页。
            workspace_bytes = capacity * q_heads * (head_dim + 2) * torch.float32.itemsize
            budget -= table_bytes + workspace_bytes
            scratch_per_block = 2 * self.block_size * num_kv_heads * head_dim * torch.bfloat16.itemsize
        available = budget // (block_bytes + scratch_per_block)
        if self.world_size > 1:
            # 同一份物理块表会发到所有卡，块号必须在每张卡的池内都有效。
            limit = torch.tensor(available, dtype=torch.int64, device="cuda")
            dist.all_reduce(limit, op=dist.ReduceOp.MIN)
            available = int(limit.item())
        if config.num_kvcache_blocks < 0:
            config.num_kvcache_blocks = available
        if not 1 <= config.num_kvcache_blocks <= available:
            raise RuntimeError(f"KV Cache 显存预算不足，可用块数为 {max(available, 0)}")
        if int8:
            self.int8_batch = Int8DecodeBatch(
                capacity, max_num_seqs=batch_size, kv_heads=num_kv_heads, group_size=q_heads // num_kv_heads,
            )
        shape = (2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads)
        self.kv_cache = torch.empty((*shape, head_dim), dtype=dtype)
        self.kv_scales = torch.empty((*shape, 1), dtype=torch.float32) if int8 else None
        if self.draft_model is not None:
            self.draft_kv_cache = torch.empty(
                (2, draft.num_hidden_layers, config.num_kvcache_blocks, *draft_shape), dtype=draft.dtype,
            )
            self._bind_cache(self.draft_model, self.draft_kv_cache)
        # 只有选择 CUDA 后端时才编译内核并预分配任务缓冲区。
        self.block_copier = None
        if config.cow_backend in ("cuda", "cuda_prefix"):
            options = {"scale_cache": self.kv_scales} if int8 else {}
            self.block_copier = CudaBlockCopier(
                self.kv_cache, config.max_num_seqs, use_prefix=config.cow_backend == "cuda_prefix", **options,
            )
        self._bind_cache(self.model, self.kv_cache, self.kv_scales)

    def _bind_cache(self, model, cache, scales=None):
        layer_id = 0
        for module in model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = cache[0, layer_id]
                module.v_cache = cache[1, layer_id]
                if scales is not None:
                    module.k_scale = scales[0, layer_id]
                    module.v_scale = scales[1, layer_id]
                    module.int8_batch = self.int8_batch
                layer_id += 1

    @torch.inference_mode()
    def copy_blocks(self, copy_tasks: tuple[tuple[int, int, int], ...], *, copy_draft: bool = True):
        """执行 KV Cache 写时复制任务。"""
        if copy_draft and self.draft_kv_cache is not None:
            for src, dst, count in copy_tasks:
                self.draft_kv_cache[:, :, dst, :count].copy_(self.draft_kv_cache[:, :, src, :count])
        if self.block_copier is not None:
            self.block_copier.copy_blocks(copy_tasks)
            return

        for src, dst, count in copy_tasks:
            self.kv_cache[:, :, dst, :count].copy_(
                self.kv_cache[:, :, src, :count]
            )
            if self.kv_scales is not None:
                self.kv_scales[:, :, dst, :count].copy_(self.kv_scales[:, :, src, :count])

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence], token_indices: list[int] | None = None,
                        *, draft_decode: bool = False, draft_ranges: list[tuple[int, int]] | None = None):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for row, seq in enumerate(seqs):
            if draft_ranges is not None:
                start, end = draft_ranges[row]
            elif draft_decode:
                start, end = seq.draft_num_cached_tokens, len(seq)
            else:
                start, end = seq.num_cached_tokens, seq.num_cached_tokens + seq.num_scheduled_tokens
            seqlen_q = end - start
            seqlen_k = end
            if seq.token_ids:
                input_ids.extend(seq[start:end])
            else:
                # 混合批次中的 Decode 在其他 rank 上仅反序列化了最后一个 token。
                assert seqlen_q == 1 and end == len(seq)
                input_ids.append(seq.last_token)
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        int8_pages = None
        if cu_seqlens_k[-1] > cu_seqlens_q[-1] and self.int8_batch is not None:
            pages, tables = _compact_pages(seqs, self.block_size)
            int8_pages = torch.tensor(pages, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            block_tables = torch.tensor(tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        elif cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        sample_token_indices = None
        if token_indices is not None:
            sample_token_indices = torch.tensor(token_indices, dtype=torch.long, pin_memory=True).cuda(non_blocking=True)
        set_context(
            True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping,
            block_tables=block_tables, sample_token_indices=sample_token_indices, int8_pages=int8_pages,
        )
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = torch.tensor(
            [seq.temperature for seq in seqs], dtype=torch.float32, pin_memory=True
        ).cuda(non_blocking=True)
        top_k_list = [seq.top_k for seq in seqs]
        top_ks = (
            torch.tensor(top_k_list, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
            if any(k > 0 for k in top_k_list)
            else None
        )
        top_p_list = [seq.top_p for seq in seqs]
        top_ps = (
            torch.tensor(top_p_list, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
            if any(p < 1.0 for p in top_p_list)
            else None
        )
        max_top_k = max(top_k_list) if top_k_list and all(k > 0 for k in top_k_list) else None
        return temperatures, top_ks, top_ps, max_top_k

    def _decode_graph(self, bs: int, table_width: int, *, draft=False):
        """选择可容纳本轮请求、页表和分段的预捕获图。未命中时不在请求路径捕获。"""
        bucket = next((n for n in self.graph_bs if n >= bs), None)
        if bucket is None or table_width > self.graph_vars["block_tables"].size(1):
            return None
        if draft:
            return self.draft_graphs.get(bucket)
        if self.int8_batch is None:
            return self.graphs.get(bucket)
        splits = self.int8_batch.num_splits
        if not splits:
            raise RuntimeError("请先用 prepare 准备非空批次")
        size = next((n for n in self.graph_split_buckets[bucket] if n >= splits), None)
        return self.graphs.get((bucket, size))

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool, do_sample: bool = True):
        bs = input_ids.size(0)
        context = get_context()
        graph = None
        if not is_prefill and not self.enforce_eager:
            graph = self._decode_graph(bs, context.block_tables.size(1))
            if self.int8_batch is not None and graph is None:
                self.int8_graph_fallbacks += 1
        if graph is None:
            hidden_states = self.model(input_ids, positions)
        else:
            hidden_states = self.replay_decode(graph, input_ids, positions)
            if self.int8_batch is not None:
                self.int8_graph_replays += 1
        return self.model.compute_logits(hidden_states) if do_sample else None

    def replay_decode(self, graph, input_ids, positions, *, draft=False):
        """两套图串行重放，共用输入缓冲。两个模型的隐藏层宽度可能不同。"""
        bs = input_ids.size(0)
        context = get_context()
        buffers = self.graph_vars
        buffers["input_ids"][:bs] = input_ids
        buffers["positions"][:bs] = positions
        buffers["slot_mapping"].fill_(-1)
        buffers["slot_mapping"][:bs] = context.slot_mapping
        if self.int8_batch is None:
            buffers["context_lens"].zero_()
            buffers["context_lens"][:bs] = context.context_lens
        buffers["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        graph.replay()
        if draft:
            self.draft_graph_replays += 1
            return buffers["draft_outputs"][:bs]
        return buffers["outputs"][:bs]

    def run(self, seqs: list[Sequence], plan: StepPlan) -> list[SampleResult] | None:
        # 前向计算之前，完成 KV Cache 写时复制
        if plan.copy_tasks:
            # 只有首次采样的 n 个分支会共享尾页，延迟模式下此时尚未写入草稿尾页。
            self.copy_blocks(plan.copy_tasks, copy_draft=not plan.lazy_draft_prefill)

        if plan.speculative_k:
            return run_speculative(self, seqs, plan.speculative_k, plan.draft_chunks, plan.draft_starts)
        if self.draft_model is not None and plan.prefill_tokens and not plan.lazy_draft_prefill:
            # 同一批中的普通 Decode 可以暂缓补算，Prefill 必须写完两个池再发布前缀。
            prefills = [s for s, item in zip(seqs, plan.items) if not item.is_decode]
            try:
                with torch.inference_mode():
                    self.draft_model(*self.prepare_prefill(prefills))
            finally:
                reset_context()

        # 判断本轮是否包含 Prefill
        is_prefill = plan.prefill_tokens > 0
        if not is_prefill and self.int8_batch is not None:
            # 每个 rank 都收到了同一份计划。只准备一次，全模型各层复用。
            self.int8_batch.prepare([item.seq_id for item in plan.items], [len(seq) for seq in seqs])

        # 获取需要采样的请求及对应位置
        seq_indices, token_indices = plan.get_sample_indices()
        do_sample = bool(seq_indices)
        if is_prefill and self.graph_manager is not None:
            return self.graph_manager.run(self, seqs, plan, do_sample, seq_indices, token_indices)

        return self._run(
            seqs, is_prefill, do_sample,
            seq_indices=seq_indices,
            token_indices=token_indices
        )

    def _run(
        self,
        seqs: list[Sequence],
        is_prefill: bool,
        do_sample: bool,
        seq_indices: list[int] | None = None,
        token_indices: list[int] | None = None,
        *,
        forward=None,
    ) -> list[SampleResult] | None:
        try:
            if is_prefill:
                input_ids, positions = self.prepare_prefill(seqs, token_indices)
            else:
                input_ids, positions = self.prepare_decode(seqs)

            model_forward = self.run_model if forward is None else forward
            logits = model_forward(input_ids, positions, is_prefill, do_sample)
            if not do_sample:
                return [None] * len(seqs)
            if self.rank != 0:
                return None

            # 预热没有调度计划。正常推理按相同的请求顺序取采样参数并回填结果。
            indices = range(len(seqs)) if seq_indices is None else seq_indices
            sample_seqs = [seqs[i] for i in indices]
            sample_args = self.prepare_sample(sample_seqs)
            token_ids: list[SampleResult] = [None] * len(seqs)
            # 纯 Decode 每个分支只取一个 token。混合批次按请求裁掉多余的采样列。
            if is_prefill:
                counts = [seq.num_samples for seq in sample_seqs]
                width = max(counts, default=1)
                if width > 1:
                    rows = self.sampler(logits, *sample_args, num_samples=width).tolist()
                    for i, row, count in zip(indices, rows, counts, strict=True):
                        token_ids[i] = row[:count] if count > 1 else row[0]
                    return token_ids
            sampled_ids = self.sampler(logits, *sample_args).tolist()
            for i, token_id in zip(indices, sampled_ids, strict=True):
                token_ids[i] = token_id
            return token_ids
        finally:
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        if self.int8_batch is not None:
            max_bs = min(max_bs, config.max_num_batched_tokens)
            self.graph_split_buckets = _int8_graph_buckets(max_bs, self.int8_batch.capacity)
            self.graph_bs = list(self.graph_split_buckets)
            keys = [(bs, size) for bs, sizes in self.graph_split_buckets.items() for size in sizes]
        else:
            self.graph_bs = _graph_batch_sizes(max_bs)
            keys = [(bs, None) for bs in self.graph_bs]
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        # 预热时只有首行写入第 0 页，其他行共享这个位置，避免并发写同一槽位。
        slot_mapping = torch.full((max_bs,), -1, dtype=torch.int32)
        slot_mapping[0] = 0
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size, dtype=hf_config.dtype)
        self.graphs = {}
        self.draft_graphs = {}
        draft_outputs = None
        if self.draft_model is not None:
            draft = config.draft_hf_config
            draft_outputs = torch.zeros(min(max_bs, MAX_DRAFT_BATCH), draft.hidden_size, dtype=draft.dtype)
        self.graph_pool = None

        def capture(model, dest, bs):
            graph = torch.cuda.CUDAGraph()
            dest[:bs] = model(input_ids[:bs], positions[:bs])
            with torch.cuda.graph(graph, self.graph_pool):
                dest[:bs] = model(input_ids[:bs], positions[:bs])
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            torch.cuda.synchronize()
            return graph

        try:
            for bs, size in reversed(keys):
                if self.int8_batch is not None:
                    # 捕获时只需合法的占位请求。重放前 prepare 会原地写入真实任务。
                    self.int8_batch.prepare(range(bs), [1] * bs, split_size=1, split_bucket=size)
                set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs],
                            block_tables=block_tables[:bs])
                self.graphs[bs if size is None else (bs, size)] = capture(self.model, outputs, bs)
                if draft_outputs is not None and bs <= MAX_DRAFT_BATCH:
                    self.draft_graphs[bs] = capture(self.draft_model, draft_outputs, bs)
        finally:
            reset_context()
            if self.int8_batch is not None:
                self.int8_batch.prepare([], [])

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
            draft_outputs=draft_outputs,
        )
