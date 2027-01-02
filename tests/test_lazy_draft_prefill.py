"""延迟草稿 Prefill 的调度、补算、前缀复用和失败回收。"""

import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative import run_speculative
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, set_context


def scheduler(*, budget=512, blocks=8, policy="fixed", lazy=True):
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(".", draft_model="draft", speculative_k=4, speculative_policy=policy,
                        lazy_draft_prefill=lazy, prefix_sharing="in_batch",
                        num_kvcache_blocks=blocks, max_num_batched_tokens=budget)
    return Scheduler(config)


def request(s, prompt, **kwargs):
    seq = Sequence(prompt, SamplingParams(**kwargs))
    s.add(seq)
    return seq


def complete(s, samples):
    seqs, plan = s.schedule()
    s.postprocess(seqs, samples, plan)
    return plan


class LazyDraftTest(unittest.TestCase):
    def test_no_draft_forward_when_output_budget_forces_k_zero(self):
        s = scheduler()
        seq = request(s, [1, 2], max_tokens=2)
        r = ModelRunner.__new__(ModelRunner)
        r.draft_model = Mock()
        r._run = Mock(return_value=[3])
        for _ in range(2):
            seqs, plan = s.schedule()
            self.assertEqual(plan.speculative_k, 0)
            s.postprocess(seqs, r.run(seqs, plan), plan)
        r.draft_model.assert_not_called()
        self.assertTrue(seq.is_finished)
        self.assertEqual(s.stats["draft_deferred_tokens"], 2)
        self.assertEqual(s.stats["draft_backfill_tokens"], 0)

    def test_adaptive_first_probe_fills_prompt_and_ordinary_decode(self):
        s = scheduler(policy="adaptive")
        seq = request(s, [1, 2, 3])
        complete(s, [4])
        for _ in range(3):
            self.assertEqual(complete(s, [5]).speculative_k, 0)
            s.speculative_controller.update(1, 0, 0, 10)
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (6, 0))
        plan = complete(s, [[6]])
        self.assertEqual((plan.speculative_k, plan.draft_starts, plan.draft_chunks), (2, (0,), ()))
        self.assertEqual(seq.draft_num_cached_tokens, 7)
        self.assertEqual(s.stats["draft_backfill_tokens"], 6)

    def test_shared_page_has_one_writer_and_is_ready_only_after_commit(self):
        s = scheduler()
        a, b = [request(s, [1] * 256 + [token]) for token in (2, 3)]
        plan = complete(s, [4, 5])
        self.assertEqual(plan.prefill_tokens, 258)
        self.assertEqual(a.block_table[0], b.block_table[0])
        page = s.block_manager.blocks[a.block_table[0]]
        self.assertFalse(page.draft_ready)
        seqs, plan = s.schedule()
        self.assertEqual(plan.draft_chunks, ((0, 0, 256),))
        self.assertEqual(plan.draft_starts, (256, 256))
        self.assertFalse(page.draft_ready)
        s.postprocess(seqs, [[6], [7]], plan)
        self.assertTrue(page.draft_ready)
        self.assertEqual(s.stats["draft_backfill_tokens"], 258)
        c = request(s, [1] * 256 + [8])
        complete(s, [9])
        self.assertEqual((c.num_cached_tokens, c.draft_num_cached_tokens), (257, 256))

    def test_aborted_backfill_keeps_target_cache_without_publishing_draft(self):
        s = scheduler()
        a = request(s, [2] * 257, max_tokens=1)
        complete(s, [3])
        self.assertTrue(a.is_finished)
        b = request(s, [2] * 256 + [4])
        self.assertEqual(complete(s, [5]).prefill_tokens, 1)
        page = s.block_manager.blocks[b.block_table[0]]
        seqs, plan = s.schedule()
        self.assertEqual(plan.draft_chunks, ((0, 0, 256),))
        s.abort_step(seqs)
        self.assertFalse(page.draft_ready)
        self.assertEqual(len(s.block_manager.free_block_ids), 8)
        complete(s, [6])
        self.assertEqual(b.draft_num_cached_tokens, 0)
        self.assertEqual(complete(s, [[7]]).draft_chunks, ((0, 0, 256),))

    def test_recycle_clears_readiness(self):
        s = scheduler(blocks=2)
        request(s, [3] * 255, max_tokens=3)
        complete(s, [1])
        complete(s, [[2, 3]])
        page = s.block_manager.blocks[0]
        self.assertTrue(page.draft_ready)
        request(s, [4] * 257)  # 两页都重用，包含刚刚完成的第 0 页
        complete(s, [5])
        self.assertFalse(page.draft_ready)

    def test_fork_copies_only_target_tail(self):
        s = scheduler()
        request(s, [1, 2], n=2)
        complete(s, [[3, 4]])
        seqs, plan = s.schedule()
        self.assertEqual(plan.copy_tasks, ((0, 1, 2),))
        self.assertEqual(plan.draft_starts, (0, 0))
        r = ModelRunner.__new__(ModelRunner)
        r.kv_cache = torch.tensor([[[[1, 2], [0, 0]]]])
        r.draft_kv_cache = torch.tensor([[[[3, 4], [0, 0]]]])
        r.kv_scales = r.block_copier = None
        with patch("nanovllm.engine.model_runner.run_speculative", return_value=[[5], [6]]):
            s.postprocess(seqs, r.run(seqs, plan), plan)
        self.assertEqual(r.kv_cache[0, 0, 1].tolist(), [1, 2])
        self.assertEqual(r.draft_kv_cache[0, 0, 1].tolist(), [0, 0])

    def test_full_accept_leaves_one_slot_at_page_boundary(self):
        s = scheduler()
        seq = request(s, [7] * 251)
        complete(s, [8])
        complete(s, [[1, 2, 3, 4, 5]])
        page = s.block_manager.blocks[seq.block_table[0]]
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (256, 255))
        self.assertFalse(page.draft_ready)
        self.assertEqual(complete(s, [[6]]).draft_chunks, ((0, 255, 256),))
        self.assertTrue(page.draft_ready)

    def test_chunked_prompt_over_budget_still_reaches_speculation(self):
        s = scheduler(budget=128)
        seq = request(s, [7] * 593)
        for _ in range(4):
            complete(s, [None])
        complete(s, [8])
        self.assertEqual(seq.draft_num_cached_tokens, 0)
        plan = complete(s, [[9]])
        self.assertEqual(plan.speculative_k, 4)
        self.assertEqual(plan.draft_chunks, tuple((0, i, i + 128) for i in range(0, 512, 128)))
        self.assertEqual(plan.draft_starts, (512,))
        self.assertEqual(s.stats["draft_backfill_tokens"], 593)

    def test_private_tails_also_respect_budget(self):
        s = scheduler(budget=8)
        seqs = [request(s, [7] * 6) for _ in range(2)]
        complete(s, [8])
        complete(s, [9])
        plan = complete(s, [[10], [11]])
        self.assertEqual(plan.draft_chunks, ((0, 0, 6),))
        self.assertEqual(plan.draft_starts, (6, 0))
        self.assertEqual([seq.draft_num_cached_tokens for seq in seqs], [7, 7])

    def test_draft_chunk_failure_clears_context(self):
        r = Mock()
        r.prepare_prefill.return_value = (1, 2)
        r.draft_model.side_effect = RuntimeError("failed")
        set_context(True, slot_mapping=torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            run_speculative(r, [Sequence([1, 2])], 1, ((0, 0, 1),), (1,))
        self.assertIsNone(get_context().slot_mapping)
        r.draft_model.compute_logits.assert_not_called()


if __name__ == "__main__":
    unittest.main()
