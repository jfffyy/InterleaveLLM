"""单进程 HTTP 服务的准入和指标。所有状态都由同一个 asyncio 事件循环更新。"""

import asyncio
import math
import os
from collections import Counter, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from statistics import quantiles
from time import monotonic

import anyio
from pydantic import BaseModel, ConfigDict, Field


class ServiceLimits(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    max_active_requests: int = Field(8, ge=1)
    max_waiting_requests: int = Field(64, ge=0)
    rate_limit_rps: float = Field(10.0, ge=0)
    rate_limit_burst: int = Field(20, ge=1)
    queue_timeout_s: float = Field(10.0, gt=0)
    first_token_timeout_s: float = Field(30.0, gt=0)
    request_timeout_s: float = Field(120.0, gt=0)

    @classmethod
    def from_env(cls):
        values = {}
        for name in cls.model_fields:
            value = os.getenv("LLM_" + name.upper())
            if value is not None:
                values[name] = value
        return cls.model_validate(values)


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status: int, retry_after: int | None = None):
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after


class TokenBucket:
    """每接纳一次生成请求消耗一枚令牌，按经过的时间补充，无需后台定时任务。"""

    def __init__(self, rate: float, burst: int):
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.updated = monotonic()

    def take(self) -> None:
        if self.rate == 0:
            return
        now = monotonic()
        self.tokens = min(self.burst, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens < 1:
            retry = math.ceil((1 - self.tokens) / self.rate)
            raise ServiceError("rate_limited", "请求速率超出上限", 429, retry)
        self.tokens -= 1


@dataclass(slots=True)
class RequestTiming:
    arrived: float = field(default_factory=monotonic)
    admitted: float = 0.0
    first: float | None = None
    last: float = 0.0
    tokens: int = 0

    def record(self, count: int):
        if count:
            self.last = monotonic()
            if self.first is None:
                self.first = self.last
            self.tokens += count


def _summary(samples: deque[float]) -> dict:
    if not samples:
        return {"count": 0, "p50": None, "p95": None, "p99": None}
    cuts = quantiles(samples, n=100, method="inclusive") if len(samples) > 1 else [samples[0]] * 99
    return {"count": len(samples), "p50": cuts[49], "p95": cuts[94], "p99": cuts[98]}


class ServiceControl:
    def __init__(self, limits: ServiceLimits):
        self.limits = limits
        self.bucket = TokenBucket(limits.rate_limit_rps, limits.rate_limit_burst)
        self._slots = asyncio.BoundedSemaphore(limits.max_active_requests)
        self.active = 0
        self.waiting = 0
        self.started = monotonic()
        self.requests = 0
        self.output_tokens = 0
        self.outcomes: Counter[str] = Counter()
        self.latencies = {k: deque(maxlen=1024) for k in ("queue", "ttft", "tpot", "e2e")}

    @asynccontextmanager
    async def admit(self, timing: RequestTiming):
        # 在首次 await 前完成容量检查和排队登记，防止并发请求超额入队。
        if self._slots.locked() and self.waiting >= self.limits.max_waiting_requests:
            raise ServiceError("overloaded", "等待队列已满", 429, 1)
        self.bucket.take()
        self.waiting += 1
        try:
            with anyio.move_on_after(self.limits.queue_timeout_s) as timeout:
                await self._slots.acquire()
            if timeout.cancelled_caught:
                raise ServiceError("queue_timeout", "排队超时", 504)
        finally:
            self.waiting -= 1
        self.active += 1
        timing.admitted = monotonic()
        try:
            yield
        finally:
            self.active -= 1
            self._slots.release()

    def finish(self, timing: RequestTiming, outcome: str):
        self.outcomes[outcome] += 1
        if outcome != "completed" or timing.first is None:
            return
        self.latencies["queue"].append((timing.admitted - timing.arrived) * 1000)
        self.latencies["ttft"].append((timing.first - timing.arrived) * 1000)
        self.latencies["e2e"].append((timing.last - timing.arrived) * 1000)
        if timing.tokens > 1:
            self.latencies["tpot"].append((timing.last - timing.first) * 1000 / (timing.tokens - 1))

    def snapshot(self):
        uptime = monotonic() - self.started
        return {
            "limits": self.limits.model_dump(),
            "active": self.active, "waiting": self.waiting,
            "requests_total": self.requests, "outcomes": dict(self.outcomes),
            "output_tokens_total": self.output_tokens, "uptime_s": uptime,
            "throughput_tok_s": self.output_tokens / uptime if uptime else 0.0,
            "latency_ms": {name: _summary(samples) for name, samples in self.latencies.items()},
        }
