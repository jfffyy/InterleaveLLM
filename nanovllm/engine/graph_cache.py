"""独立图私有池的 LRU / FIFO 缓存，供引擎和实验共用。"""
from collections import OrderedDict, defaultdict
from math import ceil

import torch

from nanovllm.engine.graph_kernels import DynamicHeadGraph

MIB = 1 << 20


def graph_pool_bytes(graph):
    """仅计算这张图独占的私有池，不含权重、KV 池和捕获前创建的输入。"""
    pool = graph.graph.pool()
    return sum(seg["total_size"] for seg in torch.cuda.memory_snapshot(pool)
               if seg["segment_pool_id"] == pool)


class PrefillGraphCache:
    """所有请求数共享一份淘汰顺序。左端是下一个要淘汰的键。"""

    def __init__(self, max_graphs=None, *, eviction_policy="fifo",
                 memory_budget_mib=None, memory_limit_mib=None):
        if max_graphs is not None and (type(max_graphs) is not int or max_graphs < 1):
            raise ValueError("图数量上限必须是正整数或 None")
        if eviction_policy not in ("fifo", "lru"):
            raise ValueError("淘汰策略必须是 fifo 或 lru")
        if memory_budget_mib is not None and (type(memory_budget_mib) is not int or memory_budget_mib < 1):
            raise ValueError("私有池预算必须是正整数 MiB")
        if memory_limit_mib is not None and (type(memory_limit_mib) is not int or memory_budget_mib is None
                                              or memory_limit_mib < memory_budget_mib):
            raise ValueError("淘汰触发线必须是大于等于预算的整数 MiB")
        self.max_graphs = max_graphs
        self.eviction_policy = eviction_policy
        self.by_batch = defaultdict(dict)
        self.order = OrderedDict()  # 只存键，图对象仍由 by_batch 持有
        self.evictions = 0
        self.memory_budget = self.memory_limit = None
        if memory_budget_mib is not None:
            self.memory_budget = memory_budget_mib * MIB
            self.memory_limit = (memory_limit_mib * MIB if memory_limit_mib is not None
                                 else self.memory_budget * 11 // 10)
        self.memory_history = {}  # 每个 (batch, size) 上一次的实测字节数，淘汰后保留
        self.used_memory = 0
        self.last_skip = None

    def get(self, batch, size):
        graph = self.by_batch[batch].get(size)
        if graph is not None and self.eviction_policy == "lru":
            self.order.move_to_end((batch, size))
        return graph

    def estimate_memory(self, batch, size):
        # Qwen3-0.6B 的冷启动近似值。size 已包含 padding。
        return self.memory_history.get((batch, size), ceil(0.13 * size * MIB))

    def _make_room(self, incoming, release=0):
        # 超过触发线，回收到目标预算。一次淘汰多张图也只同步一次。
        if self.memory_limit is not None and self.used_memory + incoming > self.memory_limit:
            release = max(release, self.used_memory + incoming - self.memory_budget)
        full = self.max_graphs is not None and len(self.order) >= self.max_graphs
        if not full and release <= 0:
            return
        torch.cuda.current_stream().synchronize()
        while self.order and (full or release > 0):
            (old_batch, old_size), _ = self.order.popitem(last=False)
            del self.by_batch[old_batch][old_size]
            if self.memory_budget is not None:
                freed = self.memory_history[old_batch, old_size]
                self.used_memory -= freed
                release -= freed
            self.evictions += 1
            full = False  # 新图只需要一个数量名额

    def _prepare_capture(self, batch, size, preload=False):
        if self.memory_budget is None:
            self._make_room(0)
            return True
        estimate = self.estimate_memory(batch, size)
        if estimate > self.memory_budget:
            self.last_skip = "oversize"
            return False

        # 设备空闲量与图私有池预算分开检查。20% 余量仅用于判断捕获风险。
        required = ceil(estimate * 1.2)
        free = torch.cuda.mem_get_info()[0]
        if preload:
            # 启动期的选择已统一求解，禁止为后面的候选淘汰先捕获的图。
            if self.used_memory + estimate > self.memory_budget:
                self.last_skip = "preload_budget"
                return False
            if free < required:
                torch.cuda.empty_cache()
                if torch.cuda.mem_get_info()[0] < required:
                    self.last_skip = "low_free"
                    return False
            return True
        if free + self.used_memory < required:
            # 即使淘汰全部图也不够，先尝试归还空闲缓存，避免白白淘汰。
            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info()[0]
            if free + self.used_memory < required:
                self.last_skip = "low_free"
                return False
        self._make_room(estimate, required - free)
        if free < required and torch.cuda.mem_get_info()[0] < required:
            # 从字典删除后，分配器可能仍持有内存，必须重新读取实际空闲量。
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] < required:
                self.last_skip = "low_free"
                return False
        return True

    def capture(self, runner, batch, size, *, factory=None, preload=False):
        graphs = self.by_batch[batch]
        if size in graphs:
            return graphs[size]  # 重复预捕获不算一次访问
        self.last_skip = None
        if not self._prepare_capture(batch, size, preload):
            return None

        try:
            graph = DynamicHeadGraph(runner, batch, size) if factory is None else factory()
        except torch.cuda.OutOfMemoryError:
            if self.memory_budget is None:
                raise
            self.last_skip = "oom"
            return None
        if self.memory_budget is not None:
            actual = graph_pool_bytes(graph)
            if not actual:
                self.last_skip = "unmeasured"
                return None
            self.memory_history[batch, size] = actual
            if preload and self.used_memory + actual > self.memory_budget:
                self.last_skip = "preload_budget_actual"
                return None
            if actual > self.memory_budget:
                self.last_skip = "oversize_actual"
                return None
            # 低估时补做检查，只有最终保留的图才计入 used_memory。
            self._make_room(actual)
            self.used_memory += actual
        graphs[size] = graph
        self.order[batch, size] = None
        return graph
