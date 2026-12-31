"""V22 单卡实验。按近期频率与回本次数捕获纯 Prefill 图和分页混合图。"""
from collections import Counter, deque
from functools import partial
from time import perf_counter
from unittest.mock import patch

from nanovllm.engine.graph_policy import BreakEven, Shape, mixed_shape
from experiments.w8a8_dispatch.autotune_padding import ROOT
from experiments.w8a8_dispatch.lazy_prefill import LazyPrefill
from experiments.w8a8_dispatch.mixed_graph import MixedGraph
from experiments.w8a8_dispatch.profile_padding import choose_bucket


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
