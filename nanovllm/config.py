import math
import os
from dataclasses import dataclass, field
from typing import Literal
import torch
from transformers import AutoConfig, PretrainedConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: PretrainedConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    decode_first: bool = False
    enable_kv_reservation: bool = False  # Decode 优先时，为下一轮可能跨块的请求预留空间
    # 仅控制本轮新产生的前缀，之前已完成的 KV 缓存始终可以复用。
    prefix_sharing: Literal["off", "defer", "in_batch"] = "defer"
    # KV Cache 写时复制后端，默认保留 PyTorch 的逐任务复制。
    cow_backend: Literal["torch", "cuda", "cuda_prefix"] = "torch"
    kv_cache_dtype: Literal["auto", "int8"] = "auto"
    # 只替换 Transformer 的投影层，独立于 KV Cache 精度。
    linear_backend: Literal["auto", "w8a8", "w8a8_dispatch", "w8a8_v12"] = "auto"
    w8a8_cache_dir: str | None = None
    # 纯 Decode 图仍由 enforce_eager 控制。以下开关用于纯 Prefill 和混合批次。
    graph_policy: Literal["off", "adaptive", "frequency", "benefit"] = "off"
    graph_history_dir: str = ".cache/nanovllm/graphs"
    graph_budget_mib: int = 300
    graph_mixed: bool = True
    # static 保留原有 decode_first 语义。两个动态策略都以混合调度为基础。
    scheduling_policy: Literal["static", "adaptive", "latency"] = "static"
    prefill_burst_threshold: int = 8
    ttft_target_ms: float = 120.0
    itl_target_ms: float = 40.0
    mixed_graph_bucket_size: int = 1  # 1 表示精确匹配
    draft_model: str | None = None
    speculative_k: int = 4
    speculative_policy: Literal["fixed", "adaptive"] = "fixed"
    lazy_draft_prefill: bool = False
    draft_hf_config: PretrainedConfig | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if type(self.lazy_draft_prefill) is not bool:
            raise ValueError("lazy_draft_prefill 必须是布尔值")
        if self.speculative_policy not in ("fixed", "adaptive"):
            raise ValueError("speculative_policy 必须是 fixed 或 adaptive")
        if type(self.speculative_k) is not int or not 0 <= self.speculative_k <= 32:
            raise ValueError("speculative_k 必须是 0 到 32 的整数")
        if self.draft_model is None or self.speculative_k == 0:
            self.speculative_k = 0
            self.draft_model = None
        if self.scheduling_policy not in ("static", "adaptive", "latency"):
            raise ValueError("未知的 scheduling_policy")
        if self.scheduling_policy != "static":
            self.decode_first = True
        if type(self.prefill_burst_threshold) is not int or self.prefill_burst_threshold < 1:
            raise ValueError("prefill_burst_threshold 必须是正整数")
        for target in (self.ttft_target_ms, self.itl_target_ms):
            if type(target) not in (int, float) or not 0 < target < math.inf:
                raise ValueError("ttft_target_ms 和 itl_target_ms 必须为正的有限毫秒数")
        if (type(self.mixed_graph_bucket_size) is not int
                or not 1 <= self.mixed_graph_bucket_size <= self.kvcache_block_size):
            raise ValueError("混合图桶宽必须是 1 到 KV 块大小之间的整数")
        if self.mixed_graph_bucket_size > 1 and (
            self.graph_policy == "off" or not self.graph_mixed or not self.decode_first
        ):
            raise ValueError("混合图分桶需要启用混合调度和混合 CUDA Graph")
        if self.graph_policy not in ("off", "adaptive", "frequency", "benefit"):
            raise ValueError("未知的 graph_policy")
        if type(self.graph_budget_mib) is not int or self.graph_budget_mib < 1:
            raise ValueError("graph_budget_mib 必须是正整数")
        if type(self.graph_mixed) is not bool:
            raise ValueError("graph_mixed 必须是布尔值")
        if self.graph_policy != "off" and (
            self.enforce_eager or self.tensor_parallel_size != 1 or self.kv_cache_dtype != "auto"
            or self.linear_backend not in ("auto", "w8a8") or not self.graph_history_dir
            or not isinstance(self.graph_history_dir, (str, os.PathLike))
        ):
            raise ValueError("Prefill 图需要单卡、非 Eager、默认 KV、auto 或 w8a8 投影及有效历史目录")
        if self.linear_backend not in ("auto", "w8a8", "w8a8_dispatch", "w8a8_v12"):
            raise ValueError("linear_backend 必须是 auto、w8a8、w8a8_dispatch 或 w8a8_v12")
        if self.kv_cache_dtype not in ("auto", "int8"):
            raise ValueError("kv_cache_dtype 必须是 auto 或 int8")
        if self.prefix_sharing not in ("off", "defer", "in_batch"):
            raise ValueError("prefix_sharing 必须是 off、defer 或 in_batch")
        if self.cow_backend not in ("torch", "cuda", "cuda_prefix"):
            raise ValueError("cow_backend 必须是 torch、cuda 或 cuda_prefix")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        if self.draft_model is not None:
            if not os.path.isdir(self.draft_model):
                raise ValueError("draft_model 需要指向本地草稿模型目录")
            draft = AutoConfig.from_pretrained(self.draft_model)
            if (self.tensor_parallel_size != 1 or self.kv_cache_dtype != "auto"
                    or self.linear_backend != "auto" or self.graph_policy != "off"
                    or any(h.model_type != "qwen3" or h.dtype != torch.bfloat16
                           for h in (self.hf_config, draft))):
                raise ValueError("投机解码需要单卡 BF16 Qwen3、默认投影和 KV，且 graph_policy=off")
            if self.hf_config.vocab_size != draft.vocab_size:
                raise ValueError("草稿模型和目标模型的词表大小不同")
            self.draft_hf_config = draft
            self.max_model_len = min(self.max_model_len, draft.max_position_embeddings)
        if self.graph_policy != "off" and (
            self.hf_config.model_type != "qwen3" or self.hf_config.dtype != torch.bfloat16
        ):
            raise ValueError("Prefill 图目前仅支持 BF16 Qwen3")
        if self.linear_backend != "auto" and (
            self.tensor_parallel_size != 1 or self.hf_config.model_type != "qwen3"
            or self.hf_config.dtype != torch.bfloat16
        ):
            raise ValueError("W8A8 投影层目前只支持单卡 BF16 Qwen3")
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        if self.kv_cache_dtype == "int8":
            hf = self.hf_config
            dim = getattr(hf, "head_dim", None) or hf.hidden_size // hf.num_attention_heads
            if hf.dtype != torch.bfloat16 or dim != 128:
                raise ValueError("INT8 KV Cache 目前需要 BF16 模型且 head_dim=128")
            group, extra = divmod(hf.num_attention_heads, hf.num_key_value_heads)
            if extra or not 1 <= group <= 32 or hf.num_key_value_heads % self.tensor_parallel_size:
                raise ValueError("INT8 KV Cache 需要每卡完整 KV 头，且每个 KV 头对应 1 到 32 个 Q 头")
            if min(self.max_num_seqs, self.max_num_batched_tokens) > 65535:
                raise ValueError("INT8 Decode 的并发数超过 Grid Y 上限")
