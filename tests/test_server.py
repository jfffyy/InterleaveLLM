"""HTTP、SSE 分帧和客户端断开的回归测试，不需要本地模型。"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import fastapi
    import httpx
except ImportError as exc:
    raise unittest.SkipTest("HTTP 测试需要安装 .[server]") from exc

try:
    import openai
except ImportError:
    openai = None

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from nanovllm import ChatPrompt, StreamOutput
from nanovllm.serving import RequestTiming, ServiceControl, ServiceError, ServiceLimits, TokenBucket
from server import GenerationResponse, GenerateRequest, app


def byte_tokenizer():
    # 不合并字节，确保汉字分到 3 个 token，Emoji 分到 4 个 token。
    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<eos>"])
    return tokenizer


class FakeEngine:
    def __init__(self):
        self.backend = byte_tokenizer()
        self.tokenizer = SimpleNamespace(backend_tokenizer=self.backend)
        self.is_ready = True
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.engine_stats = {"kv_blocks_used": 0}
        self.closed = set()
        self.active = set()
        self.calls = 0
        self.inputs = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.is_ready = False

    async def stream(self, prompt, params, *, request_id):
        self.calls += 1
        self.inputs.append((prompt, params))
        # 测试桩将最后一句原样输出，模拟套用聊天模板后的输入长度。
        if isinstance(prompt, ChatPrompt):
            prompt = prompt.messages[-1][1]
            prompt_tokens = 42
        else:
            prompt_tokens = len(self.backend.encode(prompt).ids)
        self.active.add(request_id)
        try:
            self.entered.set()
            if prompt == "pause":
                await self.resume.wait()
            if prompt == "stall":
                yield StreamOutput(request_id, (32,))
                await self.resume.wait()
            if prompt == "backlog":
                yield StreamOutput(request_id, (32,))
                raise BufferError("slow")
            if prompt == "overload":
                raise BufferError("overload")
            if prompt == "too long":
                raise ValueError("too long")
            if prompt == "broken":
                yield StreamOutput(request_id, (32,))
                raise RuntimeError("internal failure")
            ids = self.backend.encode(prompt).ids[:params.max_tokens]
            size = 3 if prompt.endswith("<eos>") else 1
            for i in range(0, len(ids), size):
                await asyncio.sleep(0)
                batch = tuple(ids[i:i + size])
                reason = None
                if i + size >= len(ids):
                    reason = "stop" if batch[-1] == 256 else "length"
                yield StreamOutput(request_id, batch, reason, prompt_tokens)
        finally:
            self.active.remove(request_id)
            self.closed.add(request_id)


def frames(response):
    result = []
    for frame in response.text.removesuffix("\n\n").split("\n\n"):
        event, data = frame.split("\n")
        result.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return result


class ServiceControlTest(unittest.TestCase):
    def test_token_bucket_refills_fractionally_and_caps_burst(self):
        with patch("nanovllm.serving.monotonic") as clock:
            clock.return_value = 0
            bucket = TokenBucket(0.25, 2)
            bucket.take()
            bucket.take()
            clock.return_value = 1
            with self.assertRaises(ServiceError) as failure:
                bucket.take()
            self.assertEqual(failure.exception.retry_after, 3)
            clock.return_value = 4
            bucket.take()
            clock.return_value = 400
            bucket.take()
            bucket.take()
            with self.assertRaises(ServiceError):
                bucket.take()

    def test_latency_samples_are_bounded_and_exclude_timeouts(self):
        control = ServiceControl(ServiceLimits())
        timing = RequestTiming(arrived=0, admitted=0.125, first=0.25, last=1.25, tokens=5)
        for _ in range(1025):
            control.finish(timing, "completed")
        control.finish(RequestTiming(first=5, last=5, tokens=1), "request_timeout")
        ms = control.snapshot()["latency_ms"]
        for name, value in (("queue", 125), ("ttft", 250), ("tpot", 250), ("e2e", 1250)):
            self.assertEqual(ms[name], dict(count=1024, p50=value, p95=value, p99=value))

    def test_env_validation(self):
        with patch.dict("os.environ", LLM_MAX_WAITING_REQUESTS="0", LLM_RATE_LIMIT_RPS="0.25"):
            limits = ServiceLimits.from_env()
            self.assertEqual((limits.max_waiting_requests, limits.rate_limit_rps), (0, 0.25))
        for name, value in (("rate_limit_rps", -1), ("first_token_timeout_s", 0),
                            ("request_timeout_s", float("inf")), ("max_active_requests", 0)):
            with self.assertRaises(ValueError):
                ServiceLimits(**{name: value})


class _ServerCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = FakeEngine()
        loader = patch("server.AsyncLLM", return_value=self.engine)
        self.loader = loader.start()
        self.addCleanup(loader.stop)
        self.lifespan = app.router.lifespan_context(app)
        with (patch.object(ServiceLimits, "from_env", return_value=ServiceLimits()),
              patch.dict("os.environ", SERVED_MODEL_NAME="local-model")):
            await self.lifespan.__aenter__()
        self.addAsyncCleanup(self.lifespan.__aexit__, None, None, None)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def asyncTearDown(self):
        self.assertFalse(self.engine.active)
        self.loader.assert_called_once()
        control = app.state.control
        self.assertEqual((control.active, control.waiting), (0, 0))
        self.assertEqual(sum(control.outcomes.values()), control.requests)

    async def post(self, prompt, stream=True, **options):
        return await self.client.post("/generate", json=dict(prompt=prompt, stream=stream, **options))

    def configure(self, **options):
        app.state.control = ServiceControl(ServiceLimits(**options))

    async def metrics(self):
        result = await self.client.get("/metrics")
        self.assertEqual(result.status_code, 200)
        return result.json()

    async def wait_queued(self):
        async def wait():
            while not app.state.control.waiting:
                await asyncio.sleep(0)
        await asyncio.wait_for(wait(), 2)


class ServerTest(_ServerCase):
    async def test_full_queue_and_queue_timeout_never_enter_engine(self):
        self.configure(max_active_requests=1, max_waiting_requests=1, queue_timeout_s=0.15)
        running = asyncio.create_task(self.post("pause"))
        await asyncio.wait_for(self.engine.entered.wait(), 2)
        queued = asyncio.create_task(self.post("second"))
        await self.wait_queued()
        snapshot = await self.metrics()
        self.assertEqual((snapshot["active"], snapshot["waiting"]), (1, 1))
        rejected = await self.post("third")
        self.assertEqual((rejected.status_code, rejected.json()["code"]), (429, "overloaded"))
        self.assertIn("retry-after", rejected.headers)
        timeout = await queued
        self.assertEqual((timeout.status_code, timeout.json()["code"]), (504, "queue_timeout"))
        self.assertEqual(self.engine.calls, 1)
        self.engine.resume.set()
        self.assertEqual((await running).status_code, 200)
        self.assertEqual((await self.metrics())["outcomes"], {"completed": 1, "overloaded": 1, "queue_timeout": 1})

    async def test_disconnect_while_queued_frees_waiting_slot(self):
        self.configure(max_active_requests=1, max_waiting_requests=1)
        running = asyncio.create_task(self.post("pause"))
        await asyncio.wait_for(self.engine.entered.wait(), 2)
        queued = asyncio.create_task(self.post("second"))
        await self.wait_queued()
        queued.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await queued
        self.assertEqual((await self.metrics())["waiting"], 0)
        replacement = asyncio.create_task(self.post("next"))
        await self.wait_queued()
        self.engine.resume.set()
        self.assertEqual([r.status_code for r in await asyncio.gather(running, replacement)], [200, 200])
        self.assertEqual(self.engine.calls, 2)
        self.assertEqual((await self.metrics())["outcomes"], {"completed": 2, "disconnected": 1})

    async def test_total_deadline_counts_queue_wait(self):
        self.configure(max_active_requests=1, max_waiting_requests=1)
        running = asyncio.create_task(self.post("pause"))
        await asyncio.wait_for(self.engine.entered.wait(), 2)
        try:
            queued = await self.post("second", timeout_ms=10)
            self.assertEqual((queued.status_code, queued.json()["code"]), (504, "request_timeout"))
            self.assertEqual(self.engine.calls, 1)
            self.assertEqual((await self.metrics())["waiting"], 0)
        finally:
            self.engine.resume.set()
            await running

    async def test_no_error_after_done_if_connection_stalls(self):
        response = GenerationResponse(self.engine, GenerateRequest(prompt="A", stream=True, timeout_ms=100),
                                      app.state.control)
        bodies = []

        async def send(message):
            if message["type"] == "http.response.body":
                if message["body"]:
                    bodies.append(message["body"].splitlines()[0])
                else:
                    # Starlette 发出 done 后还要发送空的结束帧。
                    await asyncio.Event().wait()

        await asyncio.wait_for(response({}, asyncio.Queue().get, send), 2)
        self.assertEqual(bodies, [b"event: token", b"event: done"])
        self.assertEqual((await self.metrics())["outcomes"], {"completed": 1})

    async def test_first_token_and_total_timeouts_release_capacity(self):
        self.configure(max_active_requests=1, max_waiting_requests=0,
                       first_token_timeout_s=0.05, request_timeout_s=0.12)
        for stream in (True, False):
            result = await self.post("pause", stream)
            self.assertEqual((result.status_code, result.json()["code"]), (504, "first_token_timeout"))
            self.assertFalse(self.engine.active)
        shortened = await self.post("pause", timeout_ms=5)
        self.assertEqual(shortened.json()["code"], "request_timeout")
        plain = await self.post("stall", False, timeout_ms=5000)
        self.assertEqual((plain.status_code, plain.json()["code"]), (504, "request_timeout"))
        response = await self.post("stall", True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual([name for name, _ in frames(response)], ["token", "error"])
        self.assertEqual(frames(response)[-1][1]["code"], "request_timeout")
        slow = await self.post("backlog")
        self.assertEqual(frames(slow)[-1][1]["code"], "slow_consumer")
        self.assertFalse(self.engine.active)
        self.assertEqual((await self.post("B")).status_code, 200)
        self.assertEqual((await self.metrics())["outcomes"],
                         {"completed": 1, "first_token_timeout": 2, "request_timeout": 3, "slow_consumer": 1})

    async def test_rate_limit_and_metrics(self):
        self.configure(rate_limit_rps=0.01, rate_limit_burst=2)
        self.assertEqual((await self.post("你<eos>")).status_code, 200)
        self.assertEqual((await self.post("A", False)).status_code, 200)
        limited = await self.post("B")
        self.assertEqual((limited.status_code, limited.json()["code"]), (429, "rate_limited"))
        self.assertGreater(int(limited.headers["retry-after"]), 1)
        self.assertEqual(self.engine.calls, 2)
        self.assertEqual((await self.client.get("/health")).status_code, 200)
        snapshot = await self.metrics()
        self.assertEqual(snapshot["outcomes"], {"completed": 2, "rate_limited": 1})
        self.assertEqual(snapshot["requests_total"], 3)
        self.assertEqual(snapshot["output_tokens_total"], 5)
        self.assertEqual(snapshot["latency_ms"]["ttft"]["count"], 2)
        self.assertEqual(snapshot["latency_ms"]["tpot"]["count"], 1)

    async def test_response_timing_excludes_generation_after_first_token(self):
        for stream in (True, False):
            self.configure()
            response = await self.post("hello", stream=stream)
            queue, engine = response.headers["server-timing"].split(", ")
            queue_ms = float(queue.removeprefix("queue;dur="))
            engine_ms = float(engine.removeprefix("engine;dur="))
            latency = (await self.metrics())["latency_ms"]
            self.assertAlmostEqual(queue_ms, latency["queue"]["p50"], delta=0.001)
            self.assertAlmostEqual(queue_ms + engine_ms, latency["ttft"]["p50"], delta=0.002)

    async def test_health_and_invalid_requests(self):
        self.assertEqual((await self.client.get("/health")).json(), {"status": "ok"})
        for payload in ({"prompt": ""}, {"prompt": "x", "max_tokens": 0},
                        {"prompt": "x", "temperature": -1}, {"prompt": "x", "max_tokens": 1.5},
                        {"prompt": "x", "stream": "false"}, {"prompt": "x", "extra": True}):
            response = await self.client.post("/generate", json=payload)
            self.assertEqual(response.status_code, 422)
        self.assertEqual(self.engine.calls, 0)
        self.engine.is_ready = False
        self.assertEqual((await self.client.get("/health")).status_code, 503)
        self.assertEqual((await self.post("x")).status_code, 503)

    async def test_simultaneous_streams_match_full_decode(self):
        prompts = ["你🥳好\n\ndata: fake\n", "我是中文🫡", " 👩‍💻 ", "abc你🥳<eos>", "真实的�"]
        responses = await asyncio.gather(*(self.post(text) for text in prompts))
        self.assertEqual(len({r.headers["x-request-id"] for r in responses}), len(prompts))
        for prompt, response in zip(prompts, responses):
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            self.assertTrue(response.text.endswith("\n\n"))
            records = frames(response)
            ids = self.engine.backend.encode(prompt).ids
            self.assertEqual([name for name, _ in records], ["token"] * len(ids) + ["done"])
            parts = [part for name, part in records if name == "token"]
            self.assertEqual([part["index"] for part in parts], list(range(len(ids))))
            self.assertEqual([part["token_id"] for part in parts], ids)
            self.assertEqual({obj["request_id"] for _, obj in records}, {response.headers["x-request-id"]})
            normal = (await self.post(prompt, stream=False)).json()
            self.assertEqual(normal["token_ids"], ids)
            self.assertEqual(normal["text"], prompt.removesuffix("<eos>"))
            self.assertEqual("".join(part["text"] for part in parts), normal["text"])
            done = records[-1][1]
            self.assertEqual(done["output_tokens"], len(ids))
            self.assertEqual(done["finish_reason"], "stop" if prompt.endswith("<eos>") else "length")
        self.assertEqual([d["text"] for _, d in frames(responses[0])[:3]], ["", "", "你"])

    async def test_truncated_utf8_tail_matches_tokenizer(self):
        response = await self.post("A🥳", max_tokens=3)
        text = "".join(obj["text"] for tag, obj in frames(response) if tag == "token")
        self.assertEqual(text, "A�")

    async def test_errors_before_headers_and_after_first_token(self):
        for stream in (True, False):
            for prompt, code in (("overload", 429), ("too long", 422)):
                result = await self.post(prompt, stream)
                self.assertEqual(result.status_code, code)
                self.assertIn("detail", result.json())
        with self.assertLogs("server", level="ERROR"):
            result = await self.post("broken")
            self.assertEqual([name for name, _ in frames(result)], ["token", "error"])
            self.assertNotIn("internal failure", result.text)
            self.assertEqual((await self.post("broken", False)).status_code, 503)

    async def test_disconnect_before_first_token_and_while_sending(self):
        for stream, prompt in ((False, "pause"), (True, "pause"), (True, "streaming")):
            self.engine.entered.clear()
            messages = asyncio.Queue()
            payload = json.dumps({"prompt": prompt, "stream": stream}).encode()
            messages.put_nowait({"type": "http.request", "body": payload, "more_body": False})
            sent = asyncio.Event()
            async def send(message):
                if message["type"] == "http.response.body":
                    sent.set()
                    await asyncio.Event().wait()

            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                     "http_version": "1.1", "method": "POST", "path": "/generate", "query_string": b"",
                     "headers": [(b"content-type", b"application/json")]}
            task = asyncio.create_task(app(scope, messages.get, send))
            ready = sent if prompt == "streaming" else self.engine.entered
            await asyncio.wait_for(ready.wait(), 2)
            self.assertEqual(len(self.engine.active), 1)
            messages.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(task, 2)
            self.assertFalse(self.engine.active)
        self.assertEqual(len(self.engine.closed), 3)


class EngineCapacityTest(unittest.IsolatedAsyncioTestCase):
    async def test_batch_size_follows_admission_up_to_the_token_budget(self):
        for active, batch in ((1, 1), (8, 8), (16, 16), (1024, 512)):
            limits = ServiceLimits(max_active_requests=active)
            with (self.subTest(active=active), patch.object(ServiceLimits, "from_env", return_value=limits),
                  patch("server.AsyncLLM", return_value=FakeEngine()) as loader):
                async with app.router.lifespan_context(app):
                    kwargs = loader.call_args.kwargs
                    self.assertEqual(kwargs["max_requests"], active)
                    self.assertEqual(kwargs["max_num_seqs"], batch)
                    self.assertEqual(kwargs["max_num_batched_tokens"], 512)


class OpenAIServiceTest(_ServerCase):
    async def chat(self, text, **options):
        body = {"model": "local-model", "messages": [{"role": "user", "content": text}], **options}
        return await self.client.post("/v1/chat/completions", json=body)

    async def test_chat_role_deltas_finish_usage_and_done(self):
        text = "你好🥳\n\ndata: [DONE]"
        response = await self.chat(text + "<eos>", stream=True, stream_options={"include_usage": True})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        frames = response.text.removesuffix("\n\n").split("\n\n")
        self.assertEqual(frames.pop(), "data: [DONE]")
        chunks = [json.loads(f.removeprefix("data: ")) for f in frames]
        self.assertTrue(all(c["id"] == response.headers["x-request-id"] for c in chunks))
        self.assertEqual(len({c["created"] for c in chunks}), 1)
        self.assertTrue(all(c["object"] == "chat.completion.chunk" for c in chunks))
        self.assertTrue(all(c["usage"] is None for c in chunks[:-1]))
        self.assertEqual(chunks[-1]["choices"], [])
        choices = [c["choices"][0] for c in chunks[:-1]]
        self.assertEqual(choices[0]["delta"], {"role": "assistant", "content": ""})
        self.assertEqual("".join(c["delta"].get("content", "") for c in choices), text)
        self.assertTrue(all(c["finish_reason"] is None for c in choices[:-1]))
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(choices[-1]["delta"], {})
        count = len(text.encode()) + 1
        expected = {"prompt_tokens": 42, "completion_tokens": count, "total_tokens": 42 + count}
        self.assertEqual(chunks[-1]["usage"], expected)
        plain = (await self.chat(text + "<eos>")).json()
        self.assertEqual(plain["usage"], expected)
        self.assertEqual(plain["choices"][0]["message"], {"role": "assistant", "content": text})
        self.assertEqual(plain["choices"][0]["finish_reason"], "stop")

    async def test_history_and_sampling_parameters(self):
        history = [("developer", "简答"), ("user", "1+1"), ("assistant", "2"), ("user", "ABC")]
        result = await self.chat("", messages=[dict(role=r, content=t) for r, t in history],
                                 temperature=0.5, top_p=0.7, max_completion_tokens=2)
        self.assertEqual(result.json()["choices"][0]["message"]["content"], "AB")
        prompt, params = self.engine.inputs[0]
        self.assertEqual(prompt.messages, (("system", "简答"), *history[1:]))
        self.assertEqual((params.temperature, params.top_p, params.max_tokens), (0.5, 0.7, 2))
        self.assertEqual(result.json()["usage"]["completion_tokens"], 2)
        short = await self.chat("ABC", stream=True, max_tokens=1)
        self.assertNotIn('"usage"', short.text)
        self.assertIn('"finish_reason":"length"', short.text)

    async def test_invalid_requests_are_rejected_before_generation(self):
        missing = await self.chat("hi", model="missing")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["code"], "model_not_found")
        for options in ({"messages": []}, {"n": 2}, {"tools": []}, {"top_p": 0},
                        {"stream_options": {"include_usage": True}}, {"temperature": 3},
                        {"max_tokens": 2, "max_completion_tokens": 2},
                        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]}):
            failed = await self.chat("hi", **options)
            self.assertEqual(failed.status_code, 400, options)
            self.assertEqual(failed.json()["error"]["type"], "invalid_request_error")
        self.assertEqual(self.engine.calls, 0)
        self.assertEqual((await self.metrics())["requests_total"], 0)
        for stream in (True, False):
            failed = await self.chat("too long", stream=stream)
            self.assertEqual(failed.status_code, 400)
            self.assertIn("error", failed.json())

    async def test_capacity_and_deadlines_shared_with_generate(self):
        self.configure(max_active_requests=1, max_waiting_requests=0, rate_limit_burst=2, rate_limit_rps=0.01)
        running = asyncio.create_task(self.post("pause"))
        await asyncio.wait_for(self.engine.entered.wait(), 2)
        try:
            overloaded = await self.chat("B")
            self.assertEqual(overloaded.status_code, 429)
            self.assertEqual(overloaded.json()["error"]["code"], "overloaded")
            self.assertIn("retry-after", overloaded.headers)
        finally:
            self.engine.resume.set()
            await running
        self.engine.resume.clear()
        timeout = await self.chat("stall", stream=True, timeout_ms=50, stream_options={"include_usage": True})
        self.assertNotIn("[DONE]", timeout.text)
        error = json.loads(timeout.text.strip().split("\n\n")[-1].removeprefix("data: "))
        self.assertEqual(error["error"]["code"], "request_timeout")
        limited = await self.chat("C")
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.json()["error"]["type"], "rate_limit_error")
        self.assertEqual((await self.metrics())["outcomes"],
                         {"completed": 1, "overloaded": 1, "request_timeout": 1, "rate_limited": 1})

    async def test_official_sdk_with_in_process_transport(self):
        if openai is None:
            self.skipTest("可选 SDK 测试需要安装 .[client]")
        sdk = openai.AsyncOpenAI(api_key="local", base_url="http://test/v1",
                                 http_client=self.client, max_retries=0)
        model = (await sdk.models.list()).data[0].id
        self.assertEqual(model, "local-model")
        messages = [{"role": "user", "content": "你好"}]
        normal = await sdk.chat.completions.create(model=model, messages=messages)
        self.assertEqual(normal.choices[0].message.content, "你好")
        self.assertEqual(normal.id, normal._request_id)
        stream = await sdk.chat.completions.create(model=model, messages=messages, stream=True,
                                                   stream_options={"include_usage": True})
        parts = [chunk async for chunk in stream]
        self.assertEqual("".join(c.choices[0].delta.content or "" for c in parts if c.choices), "你好")
        self.assertEqual(parts[-1].usage, normal.usage)
        raw = await sdk.completions.create(model=model, prompt="hello", max_tokens=2)
        self.assertEqual((raw.choices[0].text, raw.usage.prompt_tokens), ("he", 5))
        stream = await sdk.completions.create(model=model, prompt="hello", stream=True)
        self.assertEqual("".join([chunk.choices[0].text async for chunk in stream]), "hello")
        with self.assertRaises(openai.NotFoundError):
            await sdk.chat.completions.create(model="unknown", messages=messages)
        with self.assertRaises(openai.BadRequestError):
            await sdk.chat.completions.create(model=model, messages=messages, n=2)
        stream = await sdk.chat.completions.create(model=model, messages=[{"role": "user", "content": "backlog"}],
                                                   stream=True)
        with self.assertRaises(openai.APIError):
            async for _ in stream:
                pass


if __name__ == "__main__":
    unittest.main()
