"""HTTP 压测只需要客户端依赖，使用内存传输检查分帧、延迟和失败统计。"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

try:
    import httpx
except ImportError as exc:
    raise unittest.SkipTest("HTTP 压测需要安装 .[server]") from exc

from bench_http import load_prompts, read_stream, run_round, server_timings, summarize_http


def frame(event, **data):
    return f"event: {event}\ndata: " + json.dumps({"request_id": "a", **data}) + "\n\n"


TOKEN = frame("token", index=0, token_id=123, text="")
DONE = frame("done", output_tokens=1, finish_reason="length")


def response(body):
    return httpx.Response(200, text=body, headers={
        "x-request-id": "a", "server-timing": "queue;dur=1.234, engine;dur=4.500",
    })


class HTTPBenchmarkTest(unittest.IsolatedAsyncioTestCase):
    def test_jsonl_preserves_template_whitespace_and_rejects_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.jsonl"
            texts = ["问\n答\n", " 待续 "]
            path.write_text("\n".join(json.dumps(t) for t in texts), encoding="utf-8")
            self.assertEqual(load_prompts(path), texts)
            for content in ("", "{}", "null"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_prompts(path)

    async def test_scheduled_arrivals_survive_a_saturated_client(self):
        async def serve(request):
            await asyncio.sleep(0.03)
            return response(TOKEN + DONE)

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve), base_url="http://test") as client:
            rows = await run_round(client, ["a", "b"], rate=100, concurrency=1, max_tokens=1, timeout=2)
        self.assertEqual([row["arrival_ms"] for row in rows], [0, 10])
        self.assertGreaterEqual(rows[1]["sent_ms"], rows[0]["finish_ms"])
        self.assertGreater(summarize_http(rows)["latency_ms"]["client_wait"]["p95"], 10)

    async def test_token_arrival_is_separate_from_done(self):
        row = {"token_times": []}
        events = TOKEN + frame("token", index=1, token_id=2, text="你")
        events += frame("done", output_tokens=2, finish_reason="stop")
        clock = iter([9, 11, 15])
        self.assertEqual(await read_stream(response(events), row, lambda: next(clock)), "completed")
        self.assertEqual(row["token_times"], [9, 11])
        self.assertEqual((row["queue"], row["engine"]), (1.234, 4.5))
        self.assertEqual(server_timings("queue;dur=nan, engine;dur=xxx"), {})
        self.assertEqual(server_timings(""), {})

    async def test_incomplete_and_mismatched_streams_do_not_count(self):
        for body, outcome in [
            (TOKEN, "incomplete_stream"),
            (TOKEN + TOKEN + DONE, "invalid_stream"),
            (TOKEN + DONE + TOKEN, "invalid_stream"),
            (TOKEN + frame("done", output_tokens=3, finish_reason="stop"), "invalid_stream"),
            (TOKEN + frame("done", request_id="b", output_tokens=1, finish_reason="stop"), "invalid_stream"),
            (TOKEN + frame("error", code="slow_consumer"), "slow_consumer"),
        ]:
            row = {"token_times": []}
            self.assertEqual(await read_stream(response(body), row, lambda: 5), outcome)

    async def test_client_limit_and_error_classification(self):
        active = peak = 0

        async def serve(request):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                data = json.loads(request.content)
                self.assertTrue(data["stream"])
                await asyncio.sleep(0)
                if data["prompt"] == "slow":
                    await asyncio.Event().wait()
                if data["prompt"] == "reject":
                    return httpx.Response(429, json={"code": "rate_limited"})
                if data["prompt"] == "down":
                    raise httpx.ConnectError("failed")
                return response(TOKEN + DONE)
            finally:
                active -= 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(serve), base_url="http://test") as client:
            rows = await run_round(client, ["ok", "reject", "slow", "down"], rate=0,
                                   concurrency=2, max_tokens=1, timeout=0.1)
        self.assertEqual(peak, 2)
        self.assertEqual([r["outcome"] for r in rows],
                         ["completed", "rate_limited", "client_timeout", "transport_error"])
        self.assertTrue(all(r["arrival_ms"] == 0 for r in rows))
        self.assertIsNone(summarize_http(rows)["latency_ms"]["tpot"])

    def test_failures_extend_the_window_without_contributing_partial_tokens(self):
        rows = [
            dict(arrival_ms=0, sent_ms=3, finish_ms=32, outcome="completed", token_times=[10, 13, 30]),
            dict(arrival_ms=10, sent_ms=10, finish_ms=50, outcome="request_timeout", token_times=[15]),
            dict(arrival_ms=20, sent_ms=20, finish_ms=25, outcome="overloaded", token_times=[]),
        ]
        summary = summarize_http(rows)
        self.assertEqual((summary["completed"], summary["output_tokens"]), (1, 3))
        self.assertEqual((summary["completed_rps"], summary["throughput_tok_s"]), (20, 60))
        ms = summary["latency_ms"]
        self.assertEqual((ms["ttft"]["p99"], ms["tpot"]["p99"], ms["e2e"]["p99"]), (10, 10, 32))
        self.assertEqual(ms["itl"]["count"], 2)
        self.assertIsNone(ms["queue"])
        failed = summarize_http(rows[1:])
        self.assertEqual(failed["throughput_tok_s"], 0)
        self.assertIsNone(failed["latency_ms"]["ttft"])
