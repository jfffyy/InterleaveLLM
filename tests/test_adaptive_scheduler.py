"""V27/V28 的时间由测试推进。调度、采样分支和 KV 块管理沿用真实引擎。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from nanovllm import SamplingParams
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


def scheduler(policy="latency", **options):
    cfg = dict(model="", scheduling_policy=policy, max_num_seqs=4, max_num_batched_tokens=512,
               prefill_burst_threshold=2, num_kvcache_blocks=16)
    with patch.object(Config, "__post_init__", return_value=None):
        return Scheduler(Config(**(cfg | options)))


def add(s, count=1, length=5, outputs=6, n=1):
    rows = []
    for _ in range(count):
        seq = Sequence([1]*length, SamplingParams(max_tokens=outputs, ignore_eos=True, n=n))
        s.add(seq)
        rows.append(seq)
    return rows


def step(s):
    seqs, plan = s.schedule()
    samples = [None if not item.needs_sample else ([3]*seq.num_samples if seq.num_samples > 1 else 3)
               for seq, item in zip(seqs, plan.items, strict=True)]
    s.postprocess(seqs, samples, plan)
    return plan


class AdaptiveSchedulerTest(unittest.TestCase):
    def setUp(self):
        mock = patch("nanovllm.engine.scheduler.monotonic", return_value=0.0)
        self.clock = mock.start()
        self.addCleanup(mock.stop)

    def test_config_defaults_and_invalid_options(self):
        hf = SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16, max_position_embeddings=1024)
        with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=hf):
            self.assertFalse(Config(".").decode_first)
            self.assertTrue(Config(".", scheduling_policy="adaptive").decode_first)
            for cfg in (dict(scheduling_policy="fast"), dict(prefill_burst_threshold=0),
                        dict(ttft_target_ms=float("nan")), dict(itl_target_ms=float("inf")),
                        dict(itl_target_ms=True), dict(mixed_graph_bucket_size=257),
                        dict(mixed_graph_bucket_size=32), dict(mixed_graph_bucket_size=0)):
                with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                    Config(".", **cfg)

    def test_burst_then_decode_under_continuous_pressure(self):
        s = scheduler("adaptive")
        old = add(s, 3)
        step(s)
        add(s, 9, outputs=1)
        plan = step(s)
        self.assertEqual((len(plan.items), plan.decode_tokens), (4, 0))
        self.assertEqual(s.stats["burst"], 1)
        self.assertEqual(step(s).decode_tokens, 3)
        self.assertTrue(all(seq.num_completion_tokens == 2 for seq in old))
        self.clock.assert_not_called()

    def test_itl_priority_then_waiting_head_advances(self):
        s = scheduler()
        add(s, 4)
        step(s)
        new = add(s)[0]
        self.clock.return_value = .15
        self.assertEqual(step(s).decode_tokens, 4)
        self.assertEqual(s.stats["itl"], 1)
        self.clock.return_value = .20
        self.assertEqual(step(s).decode_tokens, 0)
        self.assertEqual(new.num_completion_tokens, 1)
        self.assertEqual(s.stats["ttft"], 1)

    def test_below_threshold_still_mixes(self):
        s = scheduler()
        add(s, 3)
        step(s)
        self.clock.return_value = .01
        add(s)
        plan = step(s)
        self.assertEqual((plan.decode_tokens, plan.prefill_tokens), (3, 5))
        self.assertEqual(s.stats, {"mixed": 2})

    def test_latency_rotates_decode_and_handles_branch_timestamps(self):
        s = scheduler(max_num_seqs=2)
        add(s, n=3)
        self.clock.return_value = .031
        step(s)
        group = list(s.running)
        self.assertTrue(all(seq.last_token_at == .031 for seq in group))
        self.assertEqual(step(s).decode_tokens, 2)
        self.assertIs(s.running[0], group[2])
        self.assertEqual(step(s).items[0].seq_id, group[2].seq_id)

    def test_reservation_prevents_burst_from_taking_last_block(self):
        s = scheduler("adaptive", num_kvcache_blocks=2, enable_kv_reservation=True)
        old = add(s, length=256)[0]
        step(s)
        add(s, 2)
        self.assertEqual(step(s).decode_tokens, 1)
        self.assertEqual(s.stats["blocked"], 1)
        self.assertEqual(len(old.block_table), 2)

    def test_unfinished_chunks_keep_arrival_time(self):
        s = scheduler(max_num_batched_tokens=8)
        add(s, outputs=15)
        step(s)
        self.clock.return_value = .01
        long = add(s, length=30)[0]
        self.assertEqual(step(s).prefill_tokens, 7)
        self.assertEqual(long.last_token_at, 0.0)
        self.clock.return_value = .17
        step(s)
        self.assertEqual(step(s).prefill_tokens, 8)
        self.assertEqual(s.stats["ttft"], 1)
        self.assertEqual(long.enqueued_at, .01)

    def test_last_decode_preempted_with_a_partial_prompt_behind_blocked_head(self):
        for policy in ("adaptive", "latency"):
            s = scheduler(policy, num_kvcache_blocks=2)
            old = add(s, length=256)[0]
            step(s)
            blocked = add(s, length=257)[0]
            partial = add(s, length=64, outputs=1)[0]
            s.block_manager.allocate(partial, [])
            partial.num_cached_tokens = 1
            item, = step(s).items
            self.assertEqual((item.seq_id, item.start, item.count), (partial.seq_id, 1, 63))
            self.assertTrue(partial.is_finished)
            self.assertEqual(list(s.waiting), [old, blocked])
            self.assertEqual(len(s.block_manager.free_block_ids), 2)

    def test_load_drains_with_tiny_budgets(self):
        for policy in ("adaptive", "latency"):
            for limit in (1, 2, 4):
                s = scheduler(policy, max_num_batched_tokens=limit, max_num_seqs=limit,
                              num_kvcache_blocks=6)
                rows = add(s, 16, length=3, outputs=4)
                for i in range(256):
                    if s.is_finished():
                        break
                    self.clock.return_value = .05*(i+1)
                    plan = step(s)
                    self.assertLessEqual(plan.total_tokens, limit)
                    self.assertLessEqual(len(plan.items), limit)
                self.assertTrue(s.is_finished(), (policy, limit))
                self.assertTrue(all(seq.num_completion_tokens == 4 for seq in rows))
                self.assertEqual(len(s.block_manager.free_block_ids), 6)
