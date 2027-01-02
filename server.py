"""单进程推理服务。运行 python -m uvicorn server:app --host 127.0.0.1 --port 8000"""

import json
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from time import time
from uuid import uuid4

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import Receive, Scope, Send
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from nanovllm import AsyncLLM, SamplingParams, StreamOutput
from nanovllm.openai_api import ChatCompletionRequest, CompletionRequest, OpenAIOutput, data_frame, error_payload
from nanovllm.serving import RequestTiming, ServiceControl, ServiceError, ServiceLimits


logger = logging.getLogger(__name__)
_TOKEN_BUDGET = 512


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1)
    temperature: float = Field(default=0.0, ge=0)
    stream: bool = False
    timeout_ms: int | None = Field(default=None, gt=0, description="缩短本次请求的总时限，包含排队")


def _sse(event: str, request_id: str, **data) -> str:
    # JSON 转义换行，防止模型生成的文本打断 SSE 帧。
    payload = json.dumps({"request_id": request_id, **data}, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


async def _events(first: StreamOutput, source: AsyncGenerator[StreamOutput, None], tokenizer: Tokenizer,
                  api: OpenAIOutput | None = None):
    # 只有词表和分词器共享。每条流单独保留尚未拼完整的字符及解码上下文。
    decoder = DecodeStream(skip_special_tokens=True)
    ids: list[int] = []
    sent: list[str] = []
    step = first
    if api and api.chat:
        yield api.chunk(role=True)
    while True:
        for i, token in enumerate(step.token_ids):
            ids.append(token)
            if step.finish_reason and i + 1 == len(step.token_ids):
                # DecodeStream 对不完整的 UTF-8 或字面量 � 可能暂不输出。
                # 只在最后核对一次完整解码，取出还未发送的尾部。
                full = tokenizer.decode(ids, skip_special_tokens=True)
                prefix = "".join(sent)
                if not full.startswith(prefix):
                    raise ValueError("增量文本与完整解码的前缀不一致")
                delta = full[len(prefix):]
            else:
                delta = decoder.step(tokenizer, token) or ""
                sent.append(delta)
            if api is None:
                yield _sse("token", first.request_id, index=len(ids) - 1, token_id=token, text=delta)
            elif delta:
                yield api.chunk(delta)
        if step.finish_reason:
            if api is None:
                yield _sse("done", first.request_id, finish_reason=step.finish_reason, output_tokens=len(ids))
            else:
                yield api.finish(step.finish_reason, first.prompt_tokens, len(ids))
            return
        step = await anext(source)


class GenerationResponse(Response):
    """在首 token、流式输出和普通 JSON 等待期间，都能响应连接断开。"""

    def __init__(self, engine: AsyncLLM, body: GenerateRequest | ChatCompletionRequest | CompletionRequest,
                 control: ServiceControl):
        super().__init__()
        if isinstance(body, GenerateRequest):
            self.api = None
            self.params = SamplingParams(temperature=body.temperature, max_tokens=body.max_tokens)
        else:
            self.api = OpenAIOutput(body)
            self.params = SamplingParams(temperature=body.temperature, top_p=body.top_p, max_tokens=body.output_limit)
        self.request_id = self.api.request_id if self.api else uuid4().hex
        self.engine = engine
        self.prompt = body.prompt
        self.streaming = body.stream
        self.control = control
        self.timeout_s = control.limits.request_timeout_s
        if body.timeout_ms is not None:
            self.timeout_s = min(body.timeout_ms, self.timeout_s * 1000) / 1000
        self.timing = RequestTiming()
        self.started = False
        self.outcome = "disconnected"

    async def _observe(self, source):
        # 每轮验证可能交付多个 token。计数按 token 数，时间按服务端收到该批的时刻。
        async for step in source:
            count = len(step.token_ids)
            self.timing.record(count)
            self.control.output_tokens += count
            if step.finish_reason == "cancelled":
                raise ServiceError("cancelled", "请求已取消", 503)
            yield step
        raise RuntimeError("未收到结束事件")

    async def _serve(self, scope: Scope, receive: Receive, send: Send):
        async def send_response(message):
            # 流结束时，Starlette 会在成功发送 done 后再写一个空包。
            # 即使这个空包阻塞，也不能给已完成的流再发 error。
            if self.streaming and message["type"] == "http.response.body" and not message.get("more_body", False):
                self.outcome = "completed"
            await send(message)
            self.started = True

        async with self.control.admit(self.timing):
            if not self.engine.is_ready:
                raise ServiceError("unavailable", "引擎不可用", 503)
            tokenizer = self.engine.tokenizer.backend_tokenizer
            headers = {"X-Request-ID": self.request_id}
            source = self.engine.stream(self.prompt, self.params, request_id=self.request_id)
            async with aclosing(source), aclosing(self._observe(source)) as steps:
                # 等首个 token 再发 HTTP 头，JSON 和 SSE 都能返回 429 或 504。
                with anyio.move_on_after(self.control.limits.first_token_timeout_s) as first_timeout:
                    first = await anext(steps)
                if first_timeout.cancelled_caught:
                    raise ServiceError("first_token_timeout", "等待首个 token 超时", 504)
                # 首 token 已到达，现在可以把本次排队和引擎等待时间发给客户端。
                timing = self.timing
                assert timing.first is not None
                headers["Server-Timing"] = (
                    f"queue;dur={(timing.admitted - timing.arrived) * 1000:.3f}, "
                    f"engine;dur={(timing.first - timing.admitted) * 1000:.3f}"
                )
                if self.streaming:
                    headers.update({"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
                    async with aclosing(_events(first, steps, tokenizer, self.api)) as events:
                        response = StreamingResponse(events, media_type="text/event-stream", headers=headers)
                        await response.stream_response(send_response)
                else:
                    ids = list(first.token_ids)
                    step = first
                    while not step.finish_reason:
                        step = await anext(steps)
                        ids.extend(step.token_ids)
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    if self.api:
                        payload = self.api.completion(text, step.finish_reason, first.prompt_tokens, len(ids))
                    else:
                        payload = {"request_id": self.request_id, "token_ids": ids, "text": text,
                                   "finish_reason": step.finish_reason, "output_tokens": len(ids)}
                    response = JSONResponse(payload, headers=headers)
                    await response(scope, receive, send_response)
                self.outcome = "completed"

    async def _run(self, scope: Scope, receive: Receive, send: Send):
        try:
            with anyio.move_on_after(self.timeout_s) as deadline:
                await self._serve(scope, receive, send)
            if deadline.cancelled_caught and self.outcome != "completed":
                raise ServiceError("request_timeout", "请求总耗时超出时限", 504)
            return
        except ServiceError as exc:
            error = exc
        except BufferError as exc:
            if self.timing.tokens:
                error = ServiceError("slow_consumer", "输出积压，请求已取消", 429)
            else:
                error = ServiceError("overloaded", str(exc), 429, 1)
        except ValueError as exc:
            if self.timing.tokens:
                logger.exception("解码失败 %s", self.request_id)
                error = ServiceError("failed", "解码失败", 503)
            else:
                error = ServiceError("invalid", str(exc), 400 if self.api else 422)
        except OSError:
            # 客户端在发送期间离开。
            return
        except Exception:
            logger.exception("生成失败 %s", self.request_id)
            error = ServiceError("failed", "推理服务暂不可用", 503)

        self.outcome = error.code
        # 错误响应不再占用推理名额。慢客户端也不能一直阻塞错误通知。
        with anyio.move_on_after(1):
            if not self.started:
                headers = {"X-Request-ID": self.request_id}
                if error.retry_after is not None:
                    headers["Retry-After"] = str(error.retry_after)
                payload = (error_payload(error.status, error.code, str(error)) if self.api
                           else {"detail": str(error), "code": error.code})
                response = JSONResponse(payload, status_code=error.status, headers=headers)
                await response(scope, receive, send)
            elif self.streaming:
                if self.api:
                    frame = data_frame(error_payload(error.status, error.code, str(error)))
                else:
                    frame = _sse("error", self.request_id, code=error.code, message=str(error))
                await send({"type": "http.response.body", "body": frame.encode(), "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        async def watch_disconnect():
            while (await receive())["type"] != "http.disconnect":
                pass
            group.cancel_scope.cancel()

        self.control.requests += 1
        try:
            async with anyio.create_task_group() as group:
                group.start_soon(watch_disconnect)
                try:
                    await self._run(scope, receive, send)
                except OSError:
                    pass
                finally:
                    group.cancel_scope.cancel()
        finally:
            self.control.finish(self.timing, self.outcome)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = os.path.expanduser(os.getenv("MODEL", "/mnt/d/sdxx/models/Qwen3-0.6B"))
    limits = ServiceLimits.from_env()
    async with AsyncLLM(
        model, max_requests=limits.max_active_requests, decode_first=True,
        # 每条序列至少使用一个 token，调度上限同时受生成名额和单步预算约束。
        max_num_seqs=min(limits.max_active_requests, _TOKEN_BUDGET), max_num_batched_tokens=_TOKEN_BUDGET,
        max_model_len=4096, gpu_memory_utilization=float(os.getenv("GPU_MEMORY_UTILIZATION", "0.6")),
    ) as engine:
        app.state.engine = engine
        app.state.control = ServiceControl(limits)
        app.state.model = {
            "id": os.getenv("SERVED_MODEL_NAME") or Path(model).resolve().name,
            "object": "model", "created": int(time()), "owned_by": "interleavellm",
        }
        yield


app = FastAPI(title="InterleaveLLM", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if not request.url.path.startswith("/v1/"):
        return await request_validation_exception_handler(request, exc)
    issue = exc.errors()[0]
    param = ".".join(str(key) for key in issue["loc"] if key != "body") or None
    payload = error_payload(400, "invalid_request", issue["msg"], param)
    return JSONResponse(payload, status_code=400, headers={"X-Request-ID": uuid4().hex})


@app.get("/v1/models")
async def models(request: Request):
    return {"object": "list", "data": [request.app.state.model]}


def _completion(body: ChatCompletionRequest | CompletionRequest, request: Request):
    state = request.app.state
    if body.model != state.model["id"]:
        payload = error_payload(404, "model_not_found", "未加载该模型，请通过 /v1/models 查询模型名", "model")
        return JSONResponse(payload, status_code=404, headers={"X-Request-ID": uuid4().hex})
    return GenerationResponse(state.engine, body, state.control)


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionRequest, request: Request):
    return _completion(body, request)


@app.post("/v1/completions")
async def completions(body: CompletionRequest, request: Request):
    return _completion(body, request)


@app.get("/health")
async def health(request: Request):
    if not request.app.state.engine.is_ready:
        raise HTTPException(status_code=503, detail="引擎不可用")
    return {"status": "ok"}


@app.get("/metrics")
async def metrics(request: Request):
    state = request.app.state
    return {**state.control.snapshot(), "ready": state.engine.is_ready, "engine": state.engine.engine_stats}


@app.post("/generate", responses={200: {"content": {"text/event-stream": {}}},
                                  429: {"description": "限流或过载"}, 504: {"description": "等待或生成超时"}})
async def generate(body: GenerateRequest, request: Request):
    state = request.app.state
    return GenerationResponse(state.engine, body, state.control)
