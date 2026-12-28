"""多请求 INT8 Decode。每轮准备一次分段任务，所有层复用。"""

from collections.abc import Sequence

import torch

from nanovllm.engine.split_task_manager import SplitTaskManager
from .kv_attention import SPLIT_SIZES, _decode, select_attention_config
from .split_table import CudaSplitTable

# 与 kv_attention.cu 一致。表头依次为有效段数、有效请求数和本轮段长。
METADATA_HEADER = 3


def _check_limits(capacity: int, kv_heads: int, group_size: int) -> None:
    if type(capacity) is not int or not 1 <= capacity <= 65535:
        raise ValueError("capacity 应在 CUDA Grid Y 支持的 1 到 65535 之间")
    if type(kv_heads) is not int or kv_heads < 1 or type(group_size) is not int or not 1 <= group_size <= 32:
        raise ValueError("kv_heads 必须为正整数，group_size 须为 1 到 32 的整数")


def select_batch_split_size(
    seq_lens: Sequence[int], *, capacity: int = 65535, kv_heads: int = 8, group_size: int = 2,
) -> int:
    """为全批选择同一段长。头数是每张卡的调度估计，默认按 Qwen3-0.6B 单卡估算。"""
    _check_limits(capacity, kv_heads, group_size)
    if not seq_lens or any(type(n) is not int or not 1 <= n < 2**31 for n in seq_lens):
        raise ValueError("需要非空批次，每个请求的有效长度必须是正的 int32")
    if len(seq_lens) > capacity:
        raise ValueError("每个请求至少需要一段，请增大 capacity")

    def num_splits(size: int) -> int:
        # 不同请求不能拼成一段，各自向上取整后再相加。
        return sum((n - 1) // size + 1 for n in seq_lens)

    # 先保证任务表有足够容量。长上下文可以使用比常规候选更长的段。
    largest = SPLIT_SIZES[0]
    count = num_splits(largest)
    if count > capacity:
        limit = max(seq_lens)
        while count > capacity:
            largest = min(largest * 2, limit)
            count = num_splits(largest)
        return largest

    if len(seq_lens) == 1:
        single, _ = select_attention_config(group_size, kv_heads, seq_lens[0])
        while num_splits(single) > capacity:
            single *= 2
        return single

    # 5070 Ti 上扫描得到的目标 Block 数。大 GQA 分组在低并发下适合较长的段。
    candidates = SPLIT_SIZES
    if group_size < 4:
        target = 512
    elif count * kv_heads <= 256:
        target = 128
        candidates = (512, *SPLIT_SIZES)
    else:
        target = 1024

    # 从长到短遍历，分段总数单调不减。与目标距离相同时优先并行度高的一侧。
    best, distance = largest, abs(count * kv_heads - target)
    for size in candidates:
        splits = count if size == largest else num_splits(size)
        if splits > capacity:
            break
        blocks = splits * kv_heads
        gap = abs(blocks - target)
        if gap < distance or (gap == distance and blocks >= target):
            best, distance = size, gap
        if blocks >= target:
            break
    return best


class Int8DecodeBatch:
    """按请求 ID 跟踪活跃槽位。prepare 与各层 run 应在同一 CUDA 流上依次执行。"""

    def __init__(
        self, capacity: int, device: str | torch.device = "cuda", *, max_num_seqs: int = 512,
        min_saved_bytes: int = 4096, kv_heads: int = 8, group_size: int = 2,
    ):
        _check_limits(capacity, kv_heads, group_size)
        if type(max_num_seqs) is not int or max_num_seqs < 1:
            raise ValueError("max_num_seqs 必须是正整数")
        self._capacity = capacity
        self._max_num_seqs = max_num_seqs
        self._kv_heads = kv_heads
        self._group_size = group_size
        self._slots: dict[int, int] = {}
        self._manager = SplitTaskManager()
        self._table = CudaSplitTable(self._manager, capacity, device, min_saved_bytes=min_saved_bytes)
        # 请求元数据和槽位映射各有固定的显存地址，批次大小只影响本轮的有效范围。
        self._rows = torch.empty((max_num_seqs, 3), device=device, dtype=torch.int32)
        self._metadata = torch.empty(METADATA_HEADER + max_num_seqs, device=device, dtype=torch.int32)
        self._batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._split_size: int | None = None
        self._split_bucket: int | None = None

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def num_splits(self) -> int:
        """本轮有效分段总数，可能小于捕获时的 Grid Y。"""
        return 0 if self._batch is None else self._batch[0].size(0)

    @property
    def split_size(self) -> int | None:
        """本轮实际段长，空批次为 None。"""
        return self._split_size

    def prepare(
        self, seq_ids: Sequence[int], seq_lens: Sequence[int], *,
        split_size: int | None = None, split_bucket: int | None = None,
    ) -> None:
        """按输入行序更新任务。split_bucket 仅在捕获时指定，固定 Grid 和工作区跨度。"""
        if split_size is not None and (type(split_size) is not int or not 1 <= split_size < 2**31):
            raise ValueError("split_size 必须是正的 int32")
        if split_bucket is not None and (type(split_bucket) is not int or not 1 <= split_bucket <= self._capacity):
            raise ValueError("split_bucket 必须为不超过 capacity 的正整数")
        if len(seq_ids) != len(seq_lens):
            raise ValueError("请求编号和长度的数量不一致")
        if len(seq_ids) > self._max_num_seqs:
            raise ValueError(f"请求数 {len(seq_ids)} 超过 max_num_seqs={self._max_num_seqs}")
        if not seq_ids:
            for slot in self._slots.values():
                self._manager.remove_seq(slot)
            self._slots.clear()
            self._batch = None
            self._split_size = None
            self._split_bucket = None
            self._metadata[:METADATA_HEADER].zero_()
            return
        live_ids = set(seq_ids)
        if any(type(s) is not int or s < 0 for s in seq_ids) or len(live_ids) != len(seq_ids):
            raise ValueError("请求编号必须为互不重复的非负整数")
        if split_size is None:
            split_size = select_batch_split_size(
                seq_lens, capacity=self._capacity, kv_heads=self._kv_heads, group_size=self._group_size,
            )
        elif any(type(n) is not int or not 1 <= n < 2**31 for n in seq_lens):
            raise ValueError("每个请求的有效长度必须是正的 int32")
        counts = [(n - 1) // split_size + 1 for n in seq_lens]
        total = sum(counts)
        if total > self._capacity:
            raise ValueError("分段总数超过 capacity")
        if split_bucket is not None and total > split_bucket:
            raise ValueError("分段总数超过 split_bucket")

        # 外部 ID 可以很大。只为活跃请求保留小整数槽位，换行时不必重写所有 Split。
        self._batch = None
        self._split_size = None
        for seq_id in self._slots.keys() - live_ids:
            self._manager.remove_seq(self._slots.pop(seq_id))
        occupied = set(self._slots.values())
        free = (slot for slot in range(len(seq_ids)) if slot not in occupied)
        for seq_id, length in zip(seq_ids, seq_lens):
            if seq_id not in self._slots:
                self._slots[seq_id] = next(free)
            self._manager.update_seq(self._slots[seq_id], length, split_size)

        # 例如各行有 [1, 2, 8, 32] 段，工作区起点为 [0, 1, 3, 11]。
        # 每行按 int3 保存长度、起点和段数。缩批后仍可能有请求占用高编号槽位。
        rows: list[int] = []
        slot_to_row = [-1] * (max(self._slots.values()) + 1)
        first = 0
        for row, (seq_id, length, count) in enumerate(zip(seq_ids, seq_lens, counts)):
            slot_to_row[self._slots[seq_id]] = row
            rows.extend((length, first, count))
            first += count
        tasks = self._table.sync()
        # 表头和槽位映射一起上传，避免单独启动内核写入各个标量。
        host = torch.tensor(rows + [total, len(seq_ids), split_size] + slot_to_row,
                            device="cpu", dtype=torch.int32, pin_memory=True)
        active_rows = self._rows[:len(seq_ids)]
        active_metadata = self._metadata[:METADATA_HEADER + len(slot_to_row)]
        active_rows.copy_(host[:len(rows)].view(-1, 3), non_blocking=True)
        active_metadata.copy_(host[len(rows):], non_blocking=True)
        self._batch = tasks, active_metadata, active_rows
        self._max_len = max(seq_lens)
        self._split_size = split_size
        self._split_bucket = split_bucket

    def run(
        self, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
        k_scale: torch.Tensor, v_scale: torch.Tensor, block_table: torch.Tensor, *,
        softmax_scale: float = 128 ** -0.5, tile_size: int | None = None,
        output_dtype: torch.dtype = torch.bfloat16, check_table: bool = True,
    ) -> torch.Tensor:
        """单层 Q 和输出为 [请求数, Q 头数, 128]，块表为 [请求数, 每行页数]。

        K/V 和 scale 池由整批请求共享。默认校验有效页号，已校验的块表可跳过同步。
        """
        if self._batch is None:
            raise RuntimeError("请先用 prepare 准备非空批次")
        return _decode(q, k_cache, v_cache, k_scale, v_scale, block_table, self._max_len,
                       softmax_scale, self._split_size, tile_size, output_dtype, check_table,
                       self._batch, self._split_bucket)
