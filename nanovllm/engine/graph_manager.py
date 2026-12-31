"""管理启动预捕获、在线重放与退出时的形状统计。单卡串行执行。"""
from collections import Counter
from functools import partial
from statistics import median
from time import perf_counter
import warnings

from nanovllm.engine.graph_cache import MIB, PrefillGraphCache
from nanovllm.engine.graph_history import History, Record, select_graphs, supported
from nanovllm.engine.graph_kernels import MAX_LEN, MixedGraph
from nanovllm.engine.graph_policy import BreakEven, Shape, mixed_shape


class GraphManager:
    def __init__(self, runner):
        cfg = runner.config
        self.cfg = cfg
        self.cache = PrefillGraphCache(eviction_policy="lru", memory_budget_mib=cfg.graph_budget_mib)
        self.gate = BreakEven()
        self.visits = Counter()
        self.stats = Counter()
        self.history = History(cfg)
        try:
            records = self.history.read()
        except OSError as exc:
            warnings.warn(f"图历史读取失败，将从冷启动开始：{exc}")
            records = {}
        self.stats["history_shapes"] = len(records)
        for key, row in records.items():
            costs = self.gate.costs[key]
            if row.eager_ms:
                costs.eager.append(row.eager_ms)
            if row.replay_ms:
                costs.replay.append(row.replay_ms)
            if row.capture_ms:
                costs.captures.append(row.capture_ms)
            if row.pool_bytes:
                self.cache.memory_history[key.group, key.tokens] = row.pool_bytes
        self.preloaded = []
        if cfg.graph_policy in ("frequency", "benefit"):
            for key in select_graphs(records, cfg.graph_budget_mib, cfg.graph_policy):
                if self._capture(runner, key, preload=True) is not None:
                    self.preloaded.append(tuple(key))

    def _capture(self, runner, key, *, preload=False):
        factory = partial(MixedGraph, runner, key.batch, key.tokens) if key.kind == "mixed" else None
        start = perf_counter()
        graph = self.cache.capture(runner, key.group, key.tokens, factory=factory, preload=preload)
        ms = (perf_counter() - start) * 1000
        if graph is None:
            self.stats["skipped_" + self.cache.last_skip] += 1
            return None
        self.gate.captured(key, ms)
        self.stats["preload_ms" if preload else "capture_ms"] += ms
        self.stats["preloads" if preload else "captures"] += 1
        return graph

    def _shape(self, plan):
        if plan.decode_tokens:
            return mixed_shape(plan, self.cfg) if self.cfg.graph_mixed and self.cfg.decode_first else None
        if any(item.start or not 0 < item.count <= MAX_LEN for item in plan.items):
            return None
        key = Shape("pure", len(plan.items), plan.prefill_tokens)
        return key if supported(key, self.cfg) else None

    def run(self, runner, seqs, plan, do_sample, seq_indices, token_indices):
        self.gate.step += 1
        key = self._shape(plan)
        if key is None:
            return runner._run(seqs, True, do_sample, seq_indices, token_indices)
        graph = self.cache.get(key.group, key.tokens)
        if graph is None and self.gate.admit(key):
            # 首次执行可能包含编译或初始化。至少三次同步观测后才使用中位数建图。
            if len(self.gate.costs[key].eager) >= 3:
                graph = self._capture(runner, key)

        before = graph.replays if graph is not None else 0
        start = perf_counter()
        result = runner._run(seqs, True, do_sample, seq_indices, token_indices, forward=graph)
        elapsed = (perf_counter() - start) * 1000
        replayed = graph is not None and graph.replays > before
        self.visits[key] += 1
        self.stats[key.kind + ("_replays" if replayed else "_eager")] += 1
        if replayed and key.kind == "mixed" and key.tokens > plan.total_tokens:
            self.stats["padded_replays"] += 1
            self.stats["padding_tokens"] += key.tokens - plan.total_tokens
        if do_sample:
            costs = self.gate.costs[key]
            (costs.replay if replayed else costs.eager).append(elapsed)
        return result

    def snapshot(self):
        return dict(self.stats, preloaded=list(self.preloaded), evictions=self.cache.evictions,
                    live_mib=self.cache.used_memory/MIB, shapes=len(self.visits))

    def save(self):
        # 一个快照代表一次实际工作负载。启动预热不能给候选形状增加访问量。
        if not self.visits:
            return None
        records = {}
        for key, count in self.visits.items():
            costs = self.gate.costs[key]
            records[key] = Record(count, self.cache.memory_history.get((key.group, key.tokens), 0),
                                  median(costs.eager) if costs.eager else 0,
                                  median(costs.replay) if costs.replay else 0,
                                  median(costs.captures) if costs.captures else 0)
        self.history.write(records)
        return self.history.path
