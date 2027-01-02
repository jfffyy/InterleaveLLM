"""用真实调度器和可控的模型前向验证异步步骤边界。"""

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from nanovllm import AsyncLLM, ChatPrompt, LLM, SamplingParams
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler


async def collect(stream):
    return [event async for event in stream]


class AsyncLLMTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.calls = []
        self.threads = set()
        self.engine = LLM.__new__(LLM)
        self.engine.decode_first = True
        self.engine.tokenizer = Mock()
        self.engine.tokenizer.encode.side_effect = lambda text: [ord(c) for c in text]
        self.engine.model_runner = SimpleNamespace(
            config=SimpleNamespace(hf_config=SimpleNamespace(vocab_size=1024)),
            call=self.forward,
        )
        self.engine.exit = Mock(side_effect=lambda: self.threads.add(threading.get_ident()))
        loader = patch("nanovllm.async_llm.LLM", side_effect=self.load)
        loader.start()
        self.addCleanup(loader.stop)

    def load(self, model, **kwargs):
        self.threads.add(threading.get_ident())
        with patch.object(Config, "__post_init__", return_value=None):
            config = Config(model, num_kvcache_blocks=8, max_num_seqs=4, eos=0, **kwargs)
        self.engine.scheduler = Scheduler(config)
        return self.engine

    def forward(self, method, seqs, plan):
        self.threads.add(threading.get_ident())
        self.calls.append([s.token_ids[0] for s in seqs])
        return [s.token_ids[0] if item.needs_sample else None for s, item in zip(seqs, plan.items)]

    def check_empty(self):
        scheduler = self.engine.scheduler
        self.assertTrue(scheduler.is_finished())
        self.assertFalse(scheduler.block_manager.used_block_ids)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 8)
        self.engine.exit.assert_called_once()

    async def test_dynamic_admission_and_single_executor(self):
        ready = asyncio.Event()
        done = []
        async with AsyncLLM(".") as llm:
            async def read(name, length):
                if name == "B":
                    await ready.wait()
                ids = []
                async for event in llm.stream(name, SamplingParams(max_tokens=length), request_id=name):
                    self.assertEqual(event.request_id, name)
                    ids.extend(event.token_ids)
                    ready.set()
                    if event.finish_reason:
                        done.append((name, event.finish_reason))
                return ids

            answers = await asyncio.wait_for(asyncio.gather(read("A", 64), read("B", 8)), 5)
        self.assertEqual(answers, [[65] * 64, [66] * 8])
        self.assertEqual(done, [("B", "length"), ("A", "length")])
        self.assertEqual(self.calls[0], [65])
        self.assertIn([65, 66], self.calls)
        self.assertEqual(len(self.threads), 1)
        self.assertNotIn(threading.get_ident(), self.threads)
        self.check_empty()

    async def test_stats_are_snapshots_across_cancellation(self):
        async with AsyncLLM(".") as llm:
            self.assertEqual(llm.engine_stats["kv_blocks_free"], 8)
            stream = llm.stream("A", SamplingParams(max_tokens=32))
            await anext(stream)
            busy = llm.engine_stats
            self.assertEqual((busy["running"], busy["kv_blocks_used"], busy["streams"]), (1, 1, 1))
            await stream.aclose()
            await asyncio.wait_for(llm._pump, 2)
            self.assertEqual(llm.engine_stats, dict(waiting=0, running=0, streams=0, pending=0,
                                                   kv_blocks_used=0, kv_blocks_free=8))
            self.assertEqual(busy["kv_blocks_used"], 1)
        self.check_empty()

    async def test_chat_template_is_applied_once_and_counts_prompt_tokens(self):
        messages = (("system", "请简答"), ("user", "你好"))
        tokenizer = self.engine.tokenizer
        tokenizer.apply_chat_template.return_value = [65, 1, 2, 3, 4]
        async with AsyncLLM(".", max_num_batched_tokens=3) as llm:
            outputs = await collect(llm.stream(ChatPrompt(messages), SamplingParams(max_tokens=2)))
            self.assertEqual([step.prompt_tokens for step in outputs], [5, 5])
            self.assertEqual([step.token_ids for step in outputs], [(65,), (65,)])
        tokenizer.apply_chat_template.assert_called_once_with(
            [{"role": "system", "content": "请简答"}, {"role": "user", "content": "你好"}],
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
        )
        tokenizer.encode.assert_not_called()
        self.check_empty()

    async def test_template_error_only_rejects_one_request(self):
        self.engine.tokenizer.apply_chat_template.side_effect = ValueError("missing template")
        async with AsyncLLM(".") as llm:
            params = SamplingParams(max_tokens=1)
            bad, good = await asyncio.gather(
                collect(llm.stream(ChatPrompt((("user", "你好"),)), params)),
                collect(llm.stream("abc", params)), return_exceptions=True,
            )
            self.assertIsInstance(bad, ValueError)
            self.assertEqual(good[0].prompt_tokens, 3)
            self.assertTrue(llm.is_ready)
        self.check_empty()

    async def test_empty_prefill_steps_and_speculative_deltas(self):
        self.engine.model_runner.call = Mock(side_effect=[[None], [11], [[12, 13, 0, 15]]])
        async with AsyncLLM(".", max_num_batched_tokens=5, draft_model="draft") as llm:
            events = await collect(llm.stream([1] * 6, SamplingParams(max_tokens=8)))
        self.assertEqual([e.token_ids for e in events], [(11,), (12, 13, 0)])
        self.assertEqual([e.finish_reason for e in events], [None, "stop"])
        self.check_empty()

    async def test_slow_reader_does_not_block_another_stream(self):
        async with AsyncLLM(".", queue_size=1) as llm:
            slow = llm.stream("A", SamplingParams(max_tokens=32), request_id="A")
            await anext(slow)
            fast = await collect(llm.stream("B", SamplingParams(max_tokens=8)))
            self.assertEqual([e.token_ids for e in fast], [(66,)] * 8)
            with self.assertRaises(BufferError):
                await collect(slow)
            self.assertFalse(llm.cancel("A"))
        self.check_empty()

    async def test_cancel_mid_prefill_and_reuse_id(self):
        entered, release = threading.Event(), threading.Event()
        def pause(method, seqs, plan):
            result = self.forward(method, seqs, plan)
            if len(self.calls) == 1:
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("测试中的工作线程没有被唤醒")
            return result

        self.engine.model_runner.call = pause
        async with AsyncLLM(".", max_num_batched_tokens=4) as llm:
            params = SamplingParams(max_tokens=2)
            original = asyncio.create_task(collect(llm.stream("A" * 9, params, request_id="id")))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                with self.assertRaises(ValueError):
                    await anext(llm.stream("B", params, request_id="id"))
                self.assertTrue(llm.cancel("id"))
                self.assertFalse(llm.cancel("id"))
                self.assertEqual(len(self.engine.scheduler.block_manager.used_block_ids), 1)
                replacement = asyncio.create_task(collect(llm.stream("B", params, request_id="id")))
                await asyncio.sleep(0)
            finally:
                release.set()
            events = await original
            self.assertEqual([(e.token_ids, e.finish_reason) for e in events], [((), "cancelled")])
            self.assertEqual([e.token_ids for e in await replacement], [(66,), (66,)])
        self.assertEqual(self.calls, [[65], [66], [66]])
        self.check_empty()

    async def test_shared_prefix_cancel_releases_only_one_reference(self):
        async with AsyncLLM(".", prefix_sharing="in_batch") as llm:
            for _ in range(20):
                params = SamplingParams(max_tokens=8)
                a = llm.stream([1] * 257, params, request_id="A")
                b = llm.stream([1] * 256 + [2], params, request_id="B")
                await asyncio.gather(anext(a), anext(b))
                await a.aclose()
                self.assertEqual(len(await collect(b)), 7)
                self.assertFalse(self.engine.scheduler.block_manager.used_block_ids)
        self.check_empty()

    async def test_close_sends_one_terminal_event_and_reclaims_pages(self):
        async with AsyncLLM(".", max_requests=1) as llm:
            stream = llm.stream("A", SamplingParams(max_tokens=64), request_id="A")
            await anext(stream)
            with self.assertRaises(BufferError):
                await anext(llm.stream("B", SamplingParams()))
        events = await collect(stream)
        self.assertEqual([e.finish_reason for e in events if e.finish_reason], ["cancelled"])
        self.check_empty()

    async def test_error_wakes_readers(self):
        self.engine.model_runner.call = Mock(side_effect=RuntimeError("device error"))
        async with AsyncLLM(".") as llm:
            streams = [collect(llm.stream(name, SamplingParams())) for name in ("A", "B")]
            errors = await asyncio.wait_for(asyncio.gather(*streams, return_exceptions=True), 3)
            for error in errors:
                self.assertIsInstance(error, RuntimeError)
                self.assertIn("device error", str(error))
        self.check_empty()

    async def test_invalid_params_and_idle_restart(self):
        async with AsyncLLM(".") as llm:
            for params in (SamplingParams(n=2), SamplingParams(max_tokens=0)):
                with self.assertRaises(ValueError):
                    await anext(llm.stream("A", params))
            for _ in range(2):
                params = SamplingParams(max_tokens=1)
                events = await collect(llm.stream([0], params, request_id="same"))
                self.assertEqual([e.finish_reason for e in events], ["stop"])
        self.check_empty()

    async def test_invalid_input_only_fails_its_own_stream(self):
        async with AsyncLLM(".") as llm:
            params = SamplingParams(max_tokens=1)
            streams = [collect(llm.stream(prompt, params)) for prompt in ("", [-1], "B", [1] * 2049)]
            events = await asyncio.gather(*streams, return_exceptions=True)
            for i in (0, 1, 3):
                self.assertIsInstance(events[i], ValueError)
            self.assertEqual(events[2][0].token_ids, (66,))
        self.check_empty()


if __name__ == "__main__":
    unittest.main()
