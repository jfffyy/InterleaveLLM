"""V22 单卡实验。按近期频率与回本次数捕获纯 Prefill 图和分页混合图。"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import partial
from math import ceil, isfinite
from statistics import median
from time import perf_counter
from typing import NamedTuple
from unittest.mock import patch

from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.lazy_prefill import LazyPrefill
from experiments.w8a8_dispatch.mixed_graph import MixedGraph
from experiments.w8a8_dispatch.profile_padding import choose_bucket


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
    return Shape("mixed", len(items), plan.total_tokens)


class AdaptivePrefill(LazyPrefill):
    """在原 runner.run 外选择前向路径。调度、写时复制、LM Head 与采样仍由引擎完成。"""

    def __init__(self, runner, *, mixed=True, gate=None, memory_budget_mib=300, memory_limit_mib=None,
                 max_graphs=None, cache_dir=ROOT / "cache", rounds=12):
        super().__init__(runner, cache_dir, rounds, eviction_policy="lru", memory_budget_mib=memory_budget_mib,
                         memory_limit_mib=memory_limit_mib, max_graphs=max_graphs)
        self.runner = runner
        self.mixed = mixed
        self.gate = gate if gate is not None else BreakEven()
        self.stats = Counter()
        self.events = deque(maxlen=512)

    def activate(self):
        """在 with 范围内启用路由，退出时恢复原有 runner.run。"""
        return patch.object(self.runner, "run", self)

    def graphs(self):
        return {(group, size): g for group, graphs in self.cache.by_batch.items() for size, g in graphs.items()}

    def _shape(self, plan):
        if plan.decode_tokens:
            return mixed_shape(plan, self.runner.config) if self.mixed else None
        route = self.routes.get(len(plan.items))
        if route is None:
            return None
        size = choose_bucket(route.sizes, plan, 0, padding_limits=route.padding_limits)
        return Shape("pure", len(plan.items), size) if size is not None else None

    def _capture(self, key):
        create = partial(MixedGraph, self.runner, key.batch, key.tokens) if key.kind == "mixed" else None
        start = perf_counter()
        graph = self.cache.capture(self.runner, key.group, key.tokens, factory=create)
        elapsed = (perf_counter() - start) * 1000
        if graph is None:
            self.stats[self.cache.last_skip] += 1
            return None
        self.events.append(dict(step=self.gate.step, **key._asdict(),
                                hits=len(self.gate.costs[key].misses), threshold=self.gate.threshold(key),
                                capture_ms=elapsed))
        self.gate.captured(key, elapsed)
        self.stats["capture_ms"] += elapsed
        self.stats[key.kind + "_captures"] += 1
        return graph

    def __call__(self, seqs, plan):
        if not plan.prefill_tokens:
            return self.original(seqs, plan)
        self.gate.step += 1
        key = self._shape(plan)
        if key is None:
            return self.original(seqs, plan)
        graph = self.cache.get(key.group, key.tokens)
        if graph is None and self.gate.admit(key):
            graph = self._capture(key)

        # rank 0 采样时会把 token 传回 CPU。无采样步不以异步提交耗时更新成本。
        sample = any(item.needs_sample for item in plan.items)
        start = perf_counter()
        if graph is None:
            result = self.original(seqs, plan)
            replayed = False
        else:
            forward = graph if key.kind == "mixed" else partial(graph, last_len=plan.items[-1].count)
            before = graph.replays
            with patch.object(self.runner, "run_model", forward):
                result = self.original(seqs, plan)
            replayed = graph.replays > before
        elapsed = (perf_counter() - start) * 1000
        if sample:
            costs = self.gate.costs[key]
            (costs.replay if replayed else costs.eager).append(elapsed)
        self.stats[key.kind + ("_replays" if replayed else "_eager")] += 1
        return result
