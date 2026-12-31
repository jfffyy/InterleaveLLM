"""用近期访问频率和观测到的节省时间决定是否在线捕获。"""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import ceil, isfinite
from statistics import median
from typing import NamedTuple


class Shape(NamedTuple):
    kind: str
    batch: int
    tokens: int

    @property
    def group(self):
        # 复用 V20 的全局 LRU，但分页图与非分页图绝不能共用一个键。
        return ("mixed", self.batch) if self.kind == "mixed" else self.batch


@dataclass
class Costs:
    eager: deque = field(default_factory=lambda: deque(maxlen=9))
    replay: deque = field(default_factory=lambda: deque(maxlen=9))
    captures: deque = field(default_factory=lambda: deque(maxlen=5))
    misses: deque = field(default_factory=deque)


class BreakEven:
    """用最近一个窗口的访问数预测下一窗口。每个含 Prefill 的调度步推进一次。"""

    def __init__(self, window=64, prior_capture_ms=250.0, prior_saving_ratio=0.5):
        if type(window) is not int or window < 2:
            raise ValueError("窗口至少为两个调度步")
        if not isfinite(prior_capture_ms) or prior_capture_ms <= 0 or not 0 < prior_saving_ratio <= 1:
            raise ValueError("初始捕获成本应为正数，初始节省比例应在 (0, 1] 内")
        self.window = window
        self.prior_capture_ms = prior_capture_ms
        self.prior_saving_ratio = prior_saving_ratio
        self.costs = defaultdict(Costs)
        self.step = 0

    def threshold(self, key):
        c = self.costs[key]
        if not c.eager:
            return None
        eager = median(c.eager)
        saved = eager - median(c.replay) if c.replay else eager * self.prior_saving_ratio
        if saved <= 0:
            return None
        cost = median(c.captures) if c.captures else self.prior_capture_ms
        return max(2, ceil(cost / saved))

    def admit(self, key):
        c = self.costs[key]
        while c.misses and c.misses[0] <= self.step - self.window:
            c.misses.popleft()
        c.misses.append(self.step)
        threshold = self.threshold(key)
        return threshold is not None and len(c.misses) >= threshold

    def captured(self, key, elapsed_ms):
        c = self.costs[key]
        c.captures.append(elapsed_ms)
        c.misses.clear()  # 淘汰后需要重新累计频率，实测耗时仍然有效


def mixed_shape(plan, config):
    items = plan.items
    if not (2 <= len(items) <= config.max_num_seqs and plan.prefill_tokens and plan.decode_tokens):
        return None
    if (plan.total_tokens > config.max_num_batched_tokens
            or any(item.count < 1 or item.start < 0 or item.start + item.count > config.max_model_len
                   or (item.is_decode and (item.count != 1 or item.start == 0)) for item in items)):
        return None
    tokens = plan.total_tokens
    width = getattr(config, "mixed_graph_bucket_size", 1)
    if width > 1:
        # 保留真实请求数。补齐最多增加 25% 的 query，放不下就精确匹配。
        rounded = (tokens + width - 1) // width * width
        limit = min(config.max_num_batched_tokens, (len(items)-1)*config.max_model_len + 1,
                    config.num_kvcache_blocks * config.kvcache_block_size)
        if rounded <= limit and rounded-tokens <= min(tokens//4, config.max_model_len):
            tokens = rounded
    return Shape("mixed", len(items), tokens)
