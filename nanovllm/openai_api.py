"""OpenAI Python 客户端使用的文本请求及响应格式，不依赖客户端 SDK。"""

import json
from time import time
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nanovllm.async_llm import ChatPrompt


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class StreamOptions(_StrictModel):
    include_usage: bool = False


class _CompletionBase(_StrictModel):
    model: str = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0.0, ge=0, le=2)
    top_p: float = Field(default=1.0, gt=0, le=1)
    n: int = Field(default=1, ge=1, le=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    timeout_ms: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_stream(self):
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options 需要设置 stream=true")
        return self

    @property
    def output_limit(self) -> int:
        return self.max_tokens or 64


class CompletionRequest(_CompletionBase):
    prompt: str = Field(min_length=1)


class ChatMessage(_StrictModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str


class ChatCompletionRequest(_CompletionBase):
    messages: list[ChatMessage] = Field(min_length=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def check_limits(self):
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("max_tokens 和 max_completion_tokens 只能指定一个")
        return self

    @property
    def output_limit(self) -> int:
        return self.max_completion_tokens or super().output_limit

    @property
    def prompt(self) -> ChatPrompt:
        # Qwen3 的对话模板没有 developer 角色。
        return ChatPrompt(tuple(
            ("system" if msg.role == "developer" else msg.role, msg.content) for msg in self.messages
        ))


def error_payload(status: int, code: str, message: str, param: str | None = None) -> dict:
    if status == 429:
        kind = "rate_limit_error"
    elif status >= 500:
        kind = "server_error"
    else:
        kind = "invalid_request_error"
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def data_frame(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n\n"


def _usage(prompt: int, output: int) -> dict:
    return {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}


class OpenAIOutput:
    """一条请求的所有分片共用同一个 id、创建时间和模型名。"""

    def __init__(self, body: ChatCompletionRequest | CompletionRequest):
        self.chat = isinstance(body, ChatCompletionRequest)
        self.include_usage = bool(body.stream_options and body.stream_options.include_usage)
        self.request_id = ("chatcmpl-" if self.chat else "cmpl-") + uuid4().hex
        self.metadata = {"id": self.request_id, "created": int(time()), "model": body.model}

    def completion(self, text: str, reason: str, prompt: int, output: int) -> dict:
        content = {"message": {"role": "assistant", "content": text}} if self.chat else {"text": text}
        return {
            **self.metadata, "object": "chat.completion" if self.chat else "text_completion",
            "choices": [{"index": 0, **content, "logprobs": None, "finish_reason": reason}],
            "usage": _usage(prompt, output),
        }

    def _frame(self, choices: list[dict], usage: dict | None = None) -> str:
        obj = "chat.completion.chunk" if self.chat else "text_completion"
        payload = {**self.metadata, "object": obj, "choices": choices}
        if self.include_usage:
            payload["usage"] = usage
        return data_frame(payload)

    def chunk(self, text: str = "", *, role: bool = False, reason: str | None = None) -> str:
        choice = {"index": 0, "logprobs": None, "finish_reason": reason}
        if self.chat:
            delta = {} if reason else {"content": text}
            if role:
                delta["role"] = "assistant"
            choice["delta"] = delta
        else:
            choice["text"] = text
        return self._frame([choice])

    def finish(self, reason: str, prompt: int, output: int) -> str:
        # 结束原因、可选用量和 [DONE] 是独立的 SSE 帧，一次写出。
        frames = self.chunk(reason=reason)
        if self.include_usage:
            frames += self._frame([], _usage(prompt, output))
        return frames + "data: [DONE]\n\n"
