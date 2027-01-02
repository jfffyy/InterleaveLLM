"""共用一个 LLM 的异步 token 流。事件循环管理队列，单个工作线程持有引擎。"""

import asyncio
from collections import OrderedDict
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from typing import Literal
from uuid import uuid4

from nanovllm.engine.sequence import Sequence
from nanovllm.llm import LLM
from nanovllm.sampling_params import SamplingParams


@dataclass(frozen=True, slots=True)
class ChatPrompt:
    """保存有序的 (角色, 文本) 对，等工作线程接收请求后再套用模型自己的模板。"""

    messages: tuple[tuple[str, str], ...]

    def encode(self, tokenizer) -> list[int]:
        from jinja2 import TemplateError

        if not self.messages:
            raise ValueError("对话至少需要一条消息")
        try:
            return tokenizer.apply_chat_template(
                [{"role": role, "content": text} for role, text in self.messages],
                tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
            )
        except (ValueError, TemplateError) as exc:
            raise ValueError("无法为当前对话应用模型的聊天模板") from exc


_Prompt = str | list[int] | ChatPrompt
_Finish = Literal["length", "stop", "cancelled"]
_ADMISSIONS_PER_STEP = 16  # 分批分词，给已在生成的请求留出推进机会。


@dataclass(frozen=True, slots=True)
class StreamOutput:
    """一次 step 新增的全部 token。最后一次输出同时携带结束原因。"""

    request_id: str
    token_ids: tuple[int, ...]
    finish_reason: _Finish | None = None
    prompt_tokens: int = 0


@dataclass(eq=False, slots=True)
class _Request:
    # 按对象身份区分两次提交，防止取消后复用同一个 request_id 收到旧结果。
    request_id: str
    output: asyncio.Queue[StreamOutput | Exception]


class _Worker:
    """只有同一个执行线程会调用这里的方法，包括加载模型和回收 KV。"""

    def __init__(self):
        self.llm: LLM | None = None
        self.active: dict[_Request, tuple[Sequence, int]] = {}

    def start(self, model, kwargs):
        self.llm = LLM(model, **kwargs)
        return self.llm.tokenizer, self.snapshot()

    def snapshot(self) -> dict[str, int]:
        """在工作线程的步骤边界采样，HTTP 查询不直接遍历调度器。"""
        assert self.llm is not None
        scheduler = self.llm.scheduler
        pool = scheduler.block_manager
        return {
            "waiting": len(scheduler.waiting),
            "running": len(scheduler.running),
            "kv_blocks_used": len(pool.used_block_ids),
            "kv_blocks_free": len(pool.free_block_ids),
        }

    def cancel(self, req: _Request):
        state = self.active.pop(req, None)
        if state is not None:
            assert self.llm is not None
            self.llm.scheduler.cancel(state[0])

    def close(self):
        if self.llm is not None:
            try:
                for req in list(self.active):
                    self.cancel(req)
            finally:
                self.llm.exit()
                self.llm = None

    def step(self, incoming: list[tuple[_Request, tuple[_Prompt, SamplingParams]]], cancelled: set[_Request]):
        llm = self.llm
        assert llm is not None
        scheduler = llm.scheduler
        events: list[tuple[_Request, StreamOutput | Exception]] = []
        for req in cancelled:
            self.cancel(req)
        for req, (prompt, params) in incoming:
            try:
                if isinstance(prompt, ChatPrompt):
                    ids = prompt.encode(llm.tokenizer)
                elif isinstance(prompt, str):
                    ids = llm.tokenizer.encode(prompt)
                else:
                    ids = prompt
                if not ids:
                    raise ValueError("输入至少需要一个 token")
                if isinstance(prompt, list):
                    vocab = llm.model_runner.config.hf_config.vocab_size
                    if any(type(t) is not int or not 0 <= t < vocab for t in ids):
                        raise ValueError("输入 token ID 超出词表范围")
                pool = scheduler.block_manager
                capacity = min(scheduler.max_model_len, len(pool.blocks) * pool.block_size)
                if len(ids) + params.max_tokens - 1 > capacity:
                    raise ValueError("输入与生成预算超出模型上下文或 KV 池容量")
                self.active[req] = (llm.add_request(ids, params), 0)
            except ValueError as error:
                events.append((req, error))

        if self.active:
            llm.step()
        for req, (seq, sent) in list(self.active.items()):
            count = seq.num_completion_tokens
            if count == sent:
                continue  # 仍在排队，或只处理了一段 Prompt。
            tokens = tuple(seq.token_ids[seq.num_prompt_tokens + sent:])
            reason: _Finish | None = None
            if seq.is_finished:
                reason = "stop" if not seq.ignore_eos and seq.last_token == scheduler.eos else "length"
                del self.active[req]
            else:
                self.active[req] = (seq, count)
            events.append((req, StreamOutput(req.request_id, tokens, reason, seq.num_prompt_tokens)))
        return events, self.snapshot()


class AsyncLLM:
    """用 async with 管理一个引擎。同一事件循环内，每条流只生成一个回答。"""

    def __init__(self, model: str, *, queue_size: int = 32, max_requests: int = 256, **kwargs):
        if any(type(n) is not int or n < 1 for n in (queue_size, max_requests)):
            raise ValueError("queue_size 和 max_requests 必须是正整数")
        self._model, self._kwargs = model, kwargs
        self._queue_size, self._max_requests = queue_size, max_requests
        self._worker = _Worker()
        self._requests: dict[str, _Request] = {}
        self._pending: OrderedDict[_Request, tuple[_Prompt, SamplingParams]] = OrderedDict()
        self._cancelled: set[_Request] = set()
        self._pump: asyncio.Task | None = None
        self._open = False
        self._snapshot: dict[str, int] = {}

    @property
    def is_ready(self) -> bool:
        """加载完成后可接收请求，关闭或工作线程失败后不可用。"""
        return self._open

    @property
    def engine_stats(self) -> dict[str, int]:
        """上个已完成步骤的 GPU 调度状态，以及事件循环中尚未提交的请求数。"""
        return {**self._snapshot, "pending": len(self._pending), "streams": len(self._requests)}

    async def __aenter__(self):
        if hasattr(self, "_executor"):
            raise RuntimeError("每个 AsyncLLM 实例只能启动一次")
        self._loop = asyncio.get_running_loop()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nanovllm")
        try:
            # 复用引擎的分词器。各个读者自行维护增量解码状态。
            self.tokenizer, self._snapshot = await self._loop.run_in_executor(
                self._executor, self._worker.start, self._model, self._kwargs,
            )
        except BaseException:
            await self._shutdown()
            raise
        self._open = True
        return self

    async def _shutdown(self):
        try:
            await self._loop.run_in_executor(self._executor, self._worker.close)
        finally:
            self._executor.shutdown(wait=True)
            self._snapshot.clear()

    async def __aexit__(self, *exc):
        self._open = False
        for request_id in list(self._requests):
            self.cancel(request_id)
        try:
            if self._pump is not None:
                await self._pump
        finally:
            await self._shutdown()
            self._cancelled.clear()

    def _remove(self, req: _Request):
        del self._requests[req.request_id]
        if self._pending.pop(req, None) is None:
            self._cancelled.add(req)

    def cancel(self, request_id: str) -> bool:
        """立即停止分发新 token，在当前 GPU 步骤完成后释放该请求。"""
        req = self._requests.get(request_id)
        if req is None:
            return False
        self._remove(req)
        req.output.put_nowait(StreamOutput(request_id, (), "cancelled"))
        return True

    async def stream(
        self, prompt: _Prompt, sampling_params: SamplingParams, *, request_id: str | None = None,
    ) -> AsyncGenerator[StreamOutput, None]:
        """第一次迭代时提交。提前停止消费时请 aclose() 或用 request_id 取消。"""
        if not self._open or asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("请在 AsyncLLM 的 async with 上下文及同一事件循环内提交请求")
        if not isinstance(prompt, (str, list, ChatPrompt)):
            raise TypeError("prompt 必须是文本、token ID 列表或 ChatPrompt")
        if sampling_params.n != 1:
            raise ValueError("每条异步流只支持 n=1")
        if type(sampling_params.max_tokens) is not int or sampling_params.max_tokens < 1:
            raise ValueError("max_tokens 必须是正整数")
        if request_id is None:
            request_id = uuid4().hex
        if not isinstance(request_id, str) or not request_id or request_id in self._requests:
            raise ValueError("request_id 不能为空或与活动请求重复")
        if len(self._requests) >= self._max_requests:
            raise BufferError("请求数已达上限")

        # 多留一个位置给结束或失败事件，避免慢消费者阻塞其他流。
        req = _Request(request_id, asyncio.Queue(maxsize=self._queue_size + 1))
        self._requests[request_id] = req
        self._pending[req] = (copy(prompt), copy(sampling_params))
        if self._pump is None or self._pump.done():
            self._pump = asyncio.create_task(self._drive())
        try:
            while True:
                event = await req.output.get()
                if isinstance(event, Exception):
                    raise event
                yield event
                if event.finish_reason is not None:
                    return
        finally:
            if self._requests.get(request_id) is req:
                self._remove(req)

    async def _drive(self):
        """有请求才运行。每次等一个 step，就给新请求和取消操作一次进入的机会。"""
        try:
            while self._open and (self._requests or self._cancelled):
                cancelled, self._cancelled = self._cancelled, set()
                count = min(_ADMISSIONS_PER_STEP, len(self._pending))
                incoming = [self._pending.popitem(last=False) for _ in range(count)]
                events, self._snapshot = await self._loop.run_in_executor(
                    self._executor, self._worker.step, incoming, cancelled,
                )
                for req, event in events:
                    if self._requests.get(req.request_id) is not req:
                        continue
                    if isinstance(event, Exception) or event.finish_reason is not None:
                        del self._requests[req.request_id]
                    elif req.output.qsize() >= self._queue_size:
                        self._remove(req)
                        event = BufferError("消费过慢，输出队列已满，请求已取消")
                    req.output.put_nowait(event)
        except Exception as error:
            self._open = False
            for req in self._requests.values():
                req.output.put_nowait(RuntimeError(f"推理引擎执行失败: {error}"))
            self._requests.clear()
            self._pending.clear()
            # 前向失败后不再接收新请求。无需等待外层服务退出才释放模型。
            await self._loop.run_in_executor(self._executor, self._worker.close)
            self._snapshot.clear()
