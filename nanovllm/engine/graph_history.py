"""跨进程只保存形状统计。复用 W8A8 缓存的环境隔离、格式检查和原子写入。"""
from dataclasses import asdict, dataclass
from importlib.metadata import version
from math import isfinite
from pathlib import Path

import torch

from nanovllm.engine.graph_cache import MIB
from nanovllm.engine.graph_kernels import MAX_LEN
from nanovllm.engine.graph_policy import Shape
from nanovllm.kernels.w8a8.autotune import cache_path, load, save, source_hash


@dataclass(frozen=True)
class Record:
    visits: int
    pool_bytes: int
    eager_ms: float
    replay_ms: float
    capture_ms: float

    @property
    def mib(self):
        return (self.pool_bytes + MIB - 1) // MIB

    @property
    def benefit(self):
        return self.visits * (self.eager_ms - self.replay_ms) - self.capture_ms


def supported(key, cfg):
    if not (1 <= key.batch <= cfg.max_num_seqs and key.batch <= key.tokens <= cfg.max_num_batched_tokens):
        return False
    if cfg.num_kvcache_blocks > 0 and key.tokens > cfg.num_kvcache_blocks * cfg.kvcache_block_size:
        return False
    if key.kind == "mixed":
        return (cfg.graph_mixed and cfg.decode_first and key.batch >= 2
                and key.tokens <= (key.batch-1)*cfg.max_model_len + 1)
    return key.kind == "pure" and key.tokens <= key.batch * min(cfg.max_model_len, MAX_LEN)


def select_graphs(records, budget_mib, policy):
    """V23 按访问量选择。V24 对每个形状至多取一次，最大化预测净节省的毫秒数。"""
    if type(budget_mib) is not int or budget_mib < 0:
        raise ValueError("选图预算必须是非负整数 MiB")
    candidates = sorted((k, r) for k, r in records.items()
                        if r.visits and 0 < r.mib <= budget_mib and r.capture_ms and r.replay_ms)
    if policy == "frequency":
        selected = []
        for key, row in sorted(candidates, key=lambda item: (-item[1].visits, item[1].mib)):
            if row.mib <= budget_mib:
                selected.append(key)
                budget_mib -= row.mib
        return selected
    if policy != "benefit":
        raise ValueError("未知的图选择策略")
    # 私有池向上取整到 MiB。倒序更新避免选中同一张图两次，位集记录最优组合。
    candidates = [(k, r) for k, r in candidates if r.eager_ms and r.benefit > 0]
    capacity = min(budget_mib, sum(r.mib for _, r in candidates))
    dp = [(0.0, 0)] * (capacity+1)
    for i, (_, row) in enumerate(candidates):
        cost, gain = row.mib, row.benefit
        for space in range(capacity, cost-1, -1):
            value, mask = dp[space-cost]
            if value + gain > dp[space][0]:
                dp[space] = value + gain, mask | (1 << i)
    chosen = [k for i, (k, _) in enumerate(candidates) if dp[-1][1] & (1 << i)]
    return sorted(chosen, key=lambda k: -records[k].benefit)


def fingerprint(cfg):
    gpu = torch.cuda.get_device_properties(0)
    profile = dict(schema="prefill-graphs-v1", model=Path(cfg.model).resolve().name,
                model_config=source_hash({"config": Path(cfg.model)/"config.json"}),
                gpu=gpu.name, capability=[gpu.major, gpu.minor], torch=str(torch.__version__),
                cuda=torch.version.cuda, flash=version("flash-attn"), backend=cfg.linear_backend,
                dtype=str(cfg.hf_config.dtype), kv=cfg.kv_cache_dtype, block=cfg.kvcache_block_size,
                max_len=cfg.max_model_len, batch=cfg.max_num_seqs, tokens=cfg.max_num_batched_tokens,
                decode_first=cfg.decode_first, mixed=cfg.graph_mixed)
    # 保留原来精确形状的历史路径。不同宽度的图不能共用统计。
    if cfg.mixed_graph_bucket_size > 1:
        profile["mixed_bucket_size"] = cfg.mixed_graph_bucket_size
    return profile


class History:
    def __init__(self, cfg):
        self.cfg = cfg
        self.profile = fingerprint(cfg)
        self.path = cache_path(Path(cfg.graph_history_dir).expanduser(), self.profile)

    def _valid(self, shape, row):
        tag, batch, tokens = shape
        if tag not in (1, 2) or not supported(Shape("pure" if tag == 1 else "mixed", batch, tokens), self.cfg):
            return False
        if not isinstance(row, dict) or set(row) != set(Record.__annotations__):
            return False
        return (type(row["visits"]) is int and 0 < row["visits"] < 2**53
                and type(row["pool_bytes"]) is int and 0 <= row["pool_bytes"] < 2**50
                and all(type(row[k]) in (int, float) and 0 <= row[k] < 1e9 and isfinite(row[k])
                        for k in ("eager_ms", "replay_ms", "capture_ms")))

    def read(self):
        entries = load(self.path, self.profile, validate=self._valid)
        return {Shape("pure" if tag == 1 else "mixed", batch, tokens): Record(**row)
                for (tag, batch, tokens), row in entries.items()}

    def write(self, records):
        if any(k.kind not in ("pure", "mixed") for k in records):
            raise ValueError("未知的图类型，保留旧快照")
        entries = {(1 if k.kind == "pure" else 2, k.batch, k.tokens): asdict(r) for k, r in records.items()}
        if not all(self._valid(k, v) for k, v in entries.items()):
            raise ValueError("无效的图历史，保留旧快照")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save(self.path, self.profile, entries)
