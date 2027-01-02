"""按并发分桶，根据已完成的纯 Decode 步骤选择投机长度。"""

from collections import defaultdict
from dataclasses import dataclass
from enum import Enum, auto


def get_bucket(batch_size: int) -> int:
    if batch_size < 1:
        raise ValueError("batch_size 必须为正")
    return 1 << (batch_size - 1).bit_length()


@dataclass(slots=True)
class SpeculativeStats:
    ema_accepted: float = 0.0
    ema_latency: float = 0.0
    sample_count: int = 0
    steps: int = 0  # 包括探测预热，方便核对实际执行次数

    def update(self, accepted: float, latency: float, alpha: float = 0.2):
        if self.sample_count == 0:
            self.ema_accepted, self.ema_latency = accepted, latency
        else:
            self.ema_accepted += alpha * (accepted - self.ema_accepted)
            self.ema_latency += alpha * (latency - self.ema_latency)
        self.sample_count += 1


class SpeculativeState(Enum):
    COOLDOWN = auto()
    PROBE = auto()
    ENABLED = auto()


@dataclass(slots=True)
class BucketState:
    state: SpeculativeState = SpeculativeState.COOLDOWN
    current_k: int = 0
    cooldown_count: int = 0
    probe_count: int = 0
    explore_count: int = 0

    def enter_probe(self, k: int):
        self.state = SpeculativeState.PROBE
        self.current_k = k
        self.cooldown_count = 0
        self.probe_count = 0


class SpeculativeController:
    """一个引擎一份历史。choose_k 不推进状态，只有执行成功后才调用 update。"""

    min_samples = 3
    cooldown_steps = 10
    explore_interval = 20
    enable_threshold = 1.05
    disable_threshold = 0.95
    switch_threshold = 0.05

    def __init__(self, max_k: int):
        if type(max_k) is not int or not 1 <= max_k <= 32:
            raise ValueError("自适应投机的最大 K 必须是 1 到 32 的整数")
        self.max_k = max_k
        self.k_values = tuple(k for k in (1, 2, 4, 8, 16, 32) if k < max_k) + (max_k,)
        self.states: dict[int, BucketState] = defaultdict(BucketState)
        self.stats: dict[tuple[int, int], SpeculativeStats] = defaultdict(SpeculativeStats)

    def predict_speedup(self, bucket: int, k: int) -> float:
        if k == 0:
            return 1.0
        baseline, stats = self.stats.get((bucket, 0)), self.stats.get((bucket, k))
        if baseline is None or stats is None:
            return 0.0
        if min(baseline.sample_count, stats.sample_count) < self.min_samples or stats.ema_latency <= 0:
            return 0.0
        return (1 + stats.ema_accepted) * baseline.ema_latency / stats.ema_latency

    def get_explore_k(self, bucket: int, max_k: int) -> int | None:
        candidate = None
        fewest = self.min_samples
        for k in self.k_values:
            if k > max_k:
                break
            stats = self.stats.get((bucket, k))
            samples = stats.sample_count if stats else 0
            if samples < fewest:
                candidate, fewest = k, samples
        return candidate

    def choose_k(self, batch_size: int, max_k: int | None = None) -> int:
        """返回本轮建议值。调度器还需核对可用 KV 页。"""
        bucket = get_bucket(batch_size)
        state = self.states.get(bucket)
        limit = self.max_k if max_k is None else min(max_k, self.max_k)
        if limit <= 0 or state is None or state.state == SpeculativeState.COOLDOWN:
            return 0
        if limit < state.current_k:
            return limit
        if state.state == SpeculativeState.ENABLED and state.explore_count >= self.explore_interval:
            candidate = self.get_explore_k(bucket, limit)
            if candidate is not None:
                return candidate
        return state.current_k

    def _select(self, bucket: int, state: BucketState):
        best = max(self.k_values, key=lambda k: self.predict_speedup(bucket, k))
        score = self.predict_speedup(bucket, best)
        if state.state == SpeculativeState.ENABLED:
            current = self.predict_speedup(bucket, state.current_k)
            if score > current * (1 + self.switch_threshold) and score >= self.enable_threshold:
                state.current_k = best
                return
            if current >= self.disable_threshold:
                return
        elif score >= self.enable_threshold:
            state.state = SpeculativeState.ENABLED
            state.current_k = best
            state.explore_count = 0
            return
        state.state = SpeculativeState.COOLDOWN
        state.current_k = 0
        state.cooldown_count = 0
        state.explore_count = 0

    def update(self, batch_size: int, k: int, accepted: float, latency: float, *, limit: int | None = None):
        """accepted 是每行平均有效额外输出数，latency 是整批毫秒数。k 为实际执行值。"""
        bucket = get_bucket(batch_size)
        state, stats = self.states[bucket], self.stats[bucket, k]
        stats.steps += 1
        if not k:
            stats.update(0, latency)
            # 预算或显存不足时的强制回退只更新基线，不能当成一次探测。
            if state.state != SpeculativeState.COOLDOWN:
                return
            if stats.sample_count == self.min_samples:
                state.enter_probe(min(2, self.max_k))
            elif stats.sample_count > self.min_samples:
                state.cooldown_count += 1
                if state.cooldown_count >= self.cooldown_steps:
                    # 冷却结束时也让缺少样本的 K 获得机会，避免只反复尝试 K=2。
                    k_probe = self.get_explore_k(bucket, self.max_k) or min(2, self.max_k)
                    state.enter_probe(k_probe)
            return

        if state.state == SpeculativeState.PROBE:
            state.probe_count += 1
            if state.probe_count == 1:
                # 前面连续走了普通 Decode，首个探测步骤往往需要额外补算 KV。
                return
            stats.update(accepted, latency)
            # 限额可能一直低于探测目标。按完成的轮数结束探测，按实际 K 的样本数准入。
            if state.probe_count >= 1 + self.min_samples:
                self._select(bucket, state)
            return

        # 限额临时截短的步骤仍按真实 K 统计，但不能覆盖桶的推荐值。
        stats.update(accepted, latency)
        if k != state.current_k:
            if state.explore_count < self.explore_interval or (limit is not None and limit < state.current_k):
                return
            state.explore_count = 0
        else:
            state.explore_count += 1
        self._select(bucket, state)

    def snapshot(self) -> dict:
        result = {}
        for bucket, state in self.states.items():
            result[bucket] = dict(
                state=state.state.name, current_k=state.current_k,
                cooldown_count=state.cooldown_count, probe_count=state.probe_count,
                explore_count=state.explore_count, by_k={},
            )
        for (bucket, k), stats in self.stats.items():
            if stats.steps:
                result[bucket]["by_k"][k] = dict(
                    steps=stats.steps, samples=stats.sample_count,
                    ema_accepted=stats.ema_accepted, ema_latency_ms=stats.ema_latency,
                    speedup=self.predict_speedup(bucket, k),
                )
        return result
