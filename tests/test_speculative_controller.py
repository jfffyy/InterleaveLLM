"""固定耗时测试控制器，使用真实调度器和模拟前向检查反馈路径。"""
import unittest
from unittest.mock import Mock, patch

from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.speculative_controller import (
    SpeculativeController, SpeculativeState, SpeculativeStats, get_bucket,
)
from nanovllm.sampling_params import SamplingParams


def baseline(ctrl, batch=1):
    for _ in range(3):
        assert ctrl.choose_k(batch) == 0
        ctrl.update(batch, 0, 0, 12)


def probe(ctrl, batch=1, latency=24):
    baseline(ctrl, batch)
    for ms in (150, latency, latency, latency):
        assert ctrl.choose_k(batch) == 2
        ctrl.update(batch, 2, 2, ms)


class ControllerTest(unittest.TestCase):
    def test_read_only_queries_and_initial_failure_create_no_history(self):
        c = SpeculativeController(8)
        self.assertEqual(c.choose_k(3), 0)
        self.assertEqual(c.predict_speedup(4, 2), 0)
        self.assertEqual(c.get_explore_k(4, 8), 1)
        self.assertEqual(c.snapshot(), {})
        self.assertEqual(c.stats, {})
        llm = engine()
        llm.add_request([1], SamplingParams())
        step(llm, [11])
        llm.model_runner.call.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            llm.step()
        self.assertEqual(llm.speculative_stats, {})

    def test_buckets_and_valid_limits(self):
        self.assertEqual([get_bucket(i) for i in (1, 2, 3, 7, 8, 9, 33, 512)],
                         [1, 2, 4, 8, 8, 16, 64, 512])
        self.assertEqual(SpeculativeController(3).k_values, (1, 2, 3))
        for k in (0, -1, 33, True):
            with self.assertRaises(ValueError):
                SpeculativeController(k)
        with self.assertRaises(ValueError):
            get_bucket(0)
        with self.assertRaisesRegex(ValueError, "speculative_policy"):
            Config(".", speculative_policy="unknown")

    def test_ema_initial_zero_is_a_real_sample(self):
        stats = SpeculativeStats()
        stats.update(0, 10)
        stats.update(2, 20)
        self.assertEqual((stats.ema_accepted, stats.ema_latency, stats.sample_count), (0.4, 12, 2))

    def test_cold_start_and_probe_warmup(self):
        c = SpeculativeController(8)
        baseline(c)
        self.assertEqual(c.choose_k(1), 2)
        c.update(1, 2, 0, 900)
        stats = c.stats[1, 2]
        self.assertEqual((stats.steps, stats.sample_count), (1, 0))
        for _ in range(2):
            c.update(1, 2, 2, 24)
        self.assertEqual(c.predict_speedup(1, 2), 0)
        self.assertEqual(c.states[1].state, SpeculativeState.PROBE)
        c.update(1, 2, 2, 24)
        self.assertEqual(c.predict_speedup(1, 2), 1.5)
        self.assertEqual(c.states[1].state, SpeculativeState.ENABLED)
        self.assertEqual(c.choose_k(1), 2)

    def test_cooldown_only_counts_this_bucket_and_keeps_history(self):
        c = SpeculativeController(8)
        probe(c, batch=7, latency=40)
        self.assertEqual(c.states[8].state, SpeculativeState.COOLDOWN)
        for _ in range(10):
            c.update(1, c.choose_k(1), 0, 12)
        self.assertEqual(c.states[8].cooldown_count, 0)
        for _ in range(10):
            self.assertEqual(c.choose_k(8), 0)
            c.update(8, 0, 0, 12)
        self.assertEqual(c.choose_k(5), 1)
        self.assertEqual(c.states[8].probe_count, 0)
        self.assertEqual(c.stats[8, 2].sample_count, 3)
        c.update(8, 1, 1, 100)
        self.assertEqual(c.stats[8, 1].sample_count, 0)

    def test_thresholds_prevent_flapping(self):
        c = SpeculativeController(8)
        probe(c, latency=36)  # 1.0 不足以从关闭切到开启
        self.assertEqual(c.choose_k(1), 0)
        c = SpeculativeController(8)
        probe(c, latency=24)
        for _ in range(3):
            c.stats[1, 4].update(2.6, 28)  # 1.543 比 1.5 高不到 5%
        c.update(1, 2, 2, 24)
        self.assertEqual(c.choose_k(1), 2)
        c.stats[1, 4].update(4, 20)
        c.update(1, 2, 2, 24)
        self.assertEqual(c.choose_k(1), 4)
        c = SpeculativeController(2)
        probe(c)
        c.update(1, 2, 2, 84)  # EMA 耗时 36 ms，收益回落到 1.0
        self.assertEqual(c.choose_k(1), 2)
        c.update(1, 2, 2, 48)
        self.assertEqual(c.choose_k(1), 0)

    def test_exploration_and_shortened_step(self):
        c = SpeculativeController(8)
        probe(c)
        c.update(1, 1, 1, 2, limit=1)
        self.assertEqual(c.stats[1, 1].sample_count, 1)
        self.assertEqual(c.states[1].current_k, 2)
        for _ in range(20):
            self.assertEqual(c.choose_k(1), 2)
            c.update(1, 2, 2, 24)
        self.assertEqual(c.choose_k(1, 3), 1)
        self.assertEqual(c.choose_k(1, 8), 4)
        self.assertEqual(c.choose_k(1, 8), 4)  # 仅查询不消耗探索机会
        c.update(1, 4, 4, 5, limit=8)
        self.assertEqual(c.choose_k(1), 2)  # 一个样本不能换挡
        self.assertEqual(c.states[1].explore_count, 0)

    def test_capped_probe_cannot_get_stuck_or_credit_larger_k(self):
        c = SpeculativeController(8)
        baseline(c)
        for _ in range(4):
            self.assertEqual(c.choose_k(1, 1), 1)
            c.update(1, 1, 1, 15, limit=1)
        self.assertEqual(c.states[1].state, SpeculativeState.ENABLED)
        self.assertEqual(c.stats[1, 2].sample_count, 0)
        self.assertEqual(c.choose_k(1), 1)
        self.assertEqual(c.choose_k(1, 0), 0)


def engine(policy="adaptive", blocks=8, k=8):
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(model="", draft_model="draft", speculative_k=k, speculative_policy=policy,
                        num_kvcache_blocks=blocks, max_num_batched_tokens=512, eos=99)
    llm = LLMEngine.__new__(LLMEngine)
    llm.scheduler = Scheduler(config)
    llm.decode_first = True
    llm.model_runner = Mock()
    return llm


def step(llm, tokens, ms=12):
    llm.model_runner.call.return_value = tokens
    with patch("nanovllm.engine.llm_engine.perf_counter", side_effect=[0, ms / 1000]):
        result = llm.step()
    return llm.model_runner.call.call_args.args[2], result


class EngineFeedbackTest(unittest.TestCase):
    def test_probe_after_ordinary_decode_exceeds_draft_budget(self):
        llm = engine()
        llm.scheduler.max_num_batched_tokens = 6
        seqs = [llm.add_request([i], SamplingParams()) for i in (1, 2)]
        step(llm, [3, 4])
        for _ in range(3):
            step(llm, [5, 6])
        # 首次探测验证 2 * (2 + 1) 个位置，草稿首步却有 2 * (3 + 1) 个输入。
        self.assertEqual([len(s) - s.draft_num_cached_tokens for s in seqs], [4, 4])
        llm.model_runner.call.side_effect = lambda _, batch, plan: [[7], [8]] if plan.speculative_k else [7, 8]
        llm.step()
        plan = llm.model_runner.call.call_args.args[2]
        self.assertEqual(plan.speculative_k, 2)
        self.assertEqual(plan.draft_chunks, ())
        self.assertEqual(llm.speculative_stats[2]["probe_count"], 1)
        self.assertEqual(llm.scheduler_stats["draft_backfill_tokens"], 6)
        self.assertEqual([s.draft_num_cached_tokens for s in seqs], [5, 5])

    def test_prefill_and_mixed_batches_do_not_count(self):
        llm = engine()
        for i in range(2):
            llm.add_request([i], SamplingParams())
            plan, _ = step(llm, [42] * (i + 1))
            self.assertIsNone(plan.speculative_limit)
        self.assertEqual(llm.speculative_stats, {})

    def test_effective_outputs_after_eos_and_whole_batch_latency(self):
        llm = engine()
        for i in (1, 2):
            llm.add_request([i], SamplingParams())
        step(llm, [3, 4])
        for _ in range(3):
            plan, _ = step(llm, [5, 6])
            self.assertEqual(plan.speculative_k, 0)
        step(llm, [[7], [8]], 100)
        plan, (_, _, emitted) = step(llm, [[99, 22, 23], [10, 11, 12]], 30)
        self.assertEqual((plan.speculative_k, emitted), (2, 4))
        snap = llm.speculative_stats[2]["by_k"][2]
        self.assertEqual((snap["ema_accepted"], snap["ema_latency_ms"]), (1, 30))
        self.assertEqual((snap["steps"], snap["samples"]), (2, 1))

    def test_forced_fallback_and_failed_step_do_not_complete_probe(self):
        llm = engine(blocks=1)
        llm.add_request([1] * 252, SamplingParams())
        step(llm, [10])
        for _ in range(3):
            step(llm, [11])
        plan, _ = step(llm, [12])
        self.assertEqual(plan.speculative_k, 0)
        self.assertEqual(llm.speculative_stats[1]["probe_count"], 0)
        llm = engine()
        llm.add_request([1], SamplingParams())
        step(llm, [10])
        for _ in range(3):
            step(llm, [11])
        snapshot = llm.speculative_stats
        llm.model_runner.call.side_effect = RuntimeError("failed")
        with self.assertRaisesRegex(RuntimeError, "failed"):
            llm.step()
        self.assertEqual(llm.speculative_stats, snapshot)
        self.assertEqual(len(llm.scheduler.block_manager.free_block_ids), 8)

    def test_fixed_and_disabled_paths_do_not_collect_timing(self):
        for mode, k in (("fixed", 4), ("adaptive", 0)):
            llm = engine(mode, k=k)
            llm.add_request([1], SamplingParams())
            step(llm, [11])
            plan, _ = step(llm, [[12]] if k else [12])
            self.assertEqual(plan.speculative_k, k)
            self.assertIsNone(plan.speculative_limit)
            self.assertEqual(llm.speculative_stats, {})


if __name__ == "__main__":
    unittest.main()
