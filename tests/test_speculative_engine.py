"""不加载权重，检查投机解码与调度、缓存、采样及逐步计时的衔接。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from bench_online import run_requests
from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.speculative import _catch_up_draft, _probabilities, _verify_greedy, run_speculative
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import get_context, reset_context, set_context


def make_scheduler(blocks=4, budget=512):
    with patch.object(Config, "__post_init__", return_value=None):
        config = Config(model="", draft_model="draft", speculative_k=4, eos=99,
                        max_num_batched_tokens=budget, num_kvcache_blocks=blocks)
    return Scheduler(config)


def prefill(scheduler, length, **params):
    seq = Sequence([7] * length, SamplingParams(**params))
    scheduler.add(seq)
    seqs, plan = scheduler.schedule()
    scheduler.postprocess(seqs, [11], plan)
    return seq


class SpeculativeSchedulerTest(unittest.TestCase):
    def test_full_accept_delays_prefix_until_draft_catches_up(self):
        scheduler = make_scheduler()
        seq = prefill(scheduler, 251)
        manager = scheduler.block_manager
        seqs, plan = scheduler.schedule()
        self.assertEqual((plan.speculative_k, plan.decode_tokens), (4, 5))
        scheduler.postprocess(seqs, [[12, 13, 14, 15, 16]], plan)
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (256, 255))
        reader = Sequence([7] * 251 + [11, 12, 13, 14, 15, 42])
        self.assertEqual(manager.can_allocate(reader), [])
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [[17]], plan)
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (257, 257))
        self.assertEqual(manager.can_allocate(reader), [seq.block_table[0]])
        self.assertEqual(seq.completion_token_ids, list(range(11, 18)))

    def test_reject_releases_unused_page(self):
        scheduler = make_scheduler(blocks=2)
        seq = prefill(scheduler, 254)
        seqs, plan = scheduler.schedule()
        self.assertEqual(len(seq.block_table), 2)
        scheduler.postprocess(seqs, [[12]], plan)
        self.assertEqual(len(seq.block_table), 1)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 1)
        self.assertEqual(seq.num_cached_tokens, 255)
        self.assertFalse(scheduler.block_manager.hash_to_block_id)

    def test_abort_releases_both_pages_then_recomputes(self):
        scheduler = make_scheduler(blocks=2)
        seq = prefill(scheduler, 254)
        seqs, _ = scheduler.schedule()
        scheduler.abort_step(seqs)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 2)
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (0, 0))
        _, plan = scheduler.schedule()
        self.assertEqual((plan.prefill_tokens, plan.speculative_k), (255, 0))

    def test_no_extra_page_falls_back(self):
        scheduler = make_scheduler(blocks=1)
        seq = prefill(scheduler, 254)
        seqs, plan = scheduler.schedule()
        self.assertEqual(plan.speculative_k, 0)
        scheduler.postprocess(seqs, [12], plan)
        self.assertEqual((seq.num_cached_tokens, seq.draft_num_cached_tokens), (255, 254))

    def test_eos_or_length_stops_and_releases(self):
        for ignore, expected in [(False, [11, 12, 99]), (True, [11, 12, 99, 14])]:
            with self.subTest(ignore_eos=ignore):
                scheduler = make_scheduler()
                seq = prefill(scheduler, 254, max_tokens=4, ignore_eos=ignore)
                seqs, plan = scheduler.schedule()
                self.assertEqual(plan.speculative_k, 2)
                self.assertEqual(scheduler.postprocess(seqs, [[12, 99, 14]], plan), [seq])
                self.assertEqual(seq.completion_token_ids, expected)
                self.assertEqual(scheduler.stats["speculative_outputs"], len(expected) - 1)
                self.assertEqual(len(scheduler.block_manager.free_block_ids), 4)

    def test_mixed_step_then_verify_under_token_budget(self):
        scheduler = make_scheduler(budget=6)
        a = prefill(scheduler, 3)
        b = Sequence([3, 4])
        scheduler.add(b)
        seqs, plan = scheduler.schedule(decode_first=True)
        self.assertEqual((plan.speculative_k, plan.prefill_tokens), (0, 2))
        scheduler.postprocess(seqs, [12, 21], plan)
        self.assertEqual((a.draft_num_cached_tokens, b.draft_num_cached_tokens), (3, 2))
        seqs, plan = scheduler.schedule()
        self.assertEqual((plan.speculative_k, plan.total_tokens), (2, 6))
        self.assertEqual(plan.get_sample_indices(), ([0, 0, 0, 1, 1, 1], list(range(6))))
        scheduler.postprocess(seqs, [[13], [22, 23, 24]], plan)
        self.assertEqual(scheduler.stats["speculative_steps"], 1)
        self.assertEqual(scheduler.stats["speculative_rows"], 2)
        self.assertEqual(scheduler.stats["draft_tokens"], 4)
        self.assertEqual(scheduler.stats["speculative_outputs"], 4)
        self.assertEqual((a.num_cached_tokens, a.draft_num_cached_tokens), (5, 5))
        self.assertEqual((b.num_cached_tokens, b.draft_num_cached_tokens), (5, 4))

    def test_single_row_catches_up_after_mixed_steps(self):
        scheduler = make_scheduler(budget=2)
        a = prefill(scheduler, 1)
        for _ in range(3):
            scheduler.add(Sequence([3], SamplingParams(max_tokens=1)))
            seqs, plan = scheduler.schedule(decode_first=True)
            scheduler.postprocess(seqs, [12, 21], plan)

        seqs, plan = scheduler.schedule()
        self.assertEqual(plan.speculative_k, 1)
        self.assertEqual(plan.draft_chunks, ((0, 1, 3),))
        self.assertEqual(plan.draft_starts, (3,))
        scheduler.postprocess(seqs, [[13]], plan)
        self.assertEqual((a.num_cached_tokens, a.draft_num_cached_tokens), (5, 5))

    def test_branches_own_separate_pages_before_verification(self):
        scheduler = make_scheduler()
        parent = Sequence([1, 2], SamplingParams(n=2, max_tokens=4))
        scheduler.add(parent)
        seqs, plan = scheduler.schedule()
        scheduler.postprocess(seqs, [[10, 20]], plan)
        seqs, plan = scheduler.schedule()
        self.assertEqual(plan.copy_tasks, ((0, 1, 2),))
        self.assertEqual([s.draft_num_cached_tokens for s in seqs], [2, 2])
        scheduler.postprocess(seqs, [[11, 12, 13], [21, 22, 23]], plan)
        self.assertEqual([s.completion_token_ids for s in seqs], [[10, 11, 12, 13], [20, 21, 22, 23]])
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 4)

    def test_invalid_output_budget_rejected_before_enqueue(self):
        scheduler = make_scheduler()
        for limit in (0, 4097):
            with self.assertRaises(ValueError):
                scheduler.add(Sequence([7], SamplingParams(max_tokens=limit)))
        self.assertTrue(scheduler.is_finished())

    def test_benchmark_counts_emitted_tokens_only(self):
        engine = LLMEngine.__new__(LLMEngine)
        engine.decode_first = False
        engine.scheduler = make_scheduler()
        engine.model_runner = Mock()
        engine.model_runner.call.side_effect = [[11], [[12, 13, 99, 15]]]
        report = run_requests(engine, [[7]], SamplingParams(max_tokens=8))
        row = report["requests"][0]
        self.assertEqual(row["token_ids"], [11, 12, 13, 99])
        self.assertEqual(row["itl"][1:], [0, 0])
        self.assertEqual(report["steps"][-1]["decode_tokens"], 3)
        self.assertEqual(report["summary"]["output_tokens"], 4)


class SpeculativeGraphTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        runner = self.runner = ModelRunner.__new__(ModelRunner)
        runner.config = SimpleNamespace(max_num_batched_tokens=512)
        runner.enforce_eager = False
        runner.block_size = 256
        runner.graph_bs = [1, 2, 4]
        runner.graphs = {4: Mock()}
        runner.draft_graphs = {4: Mock()}
        runner.graph_vars = dict(input_ids=torch.zeros(4, dtype=torch.long),
                                 positions=torch.zeros(4, dtype=torch.long),
                                 slot_mapping=torch.zeros(4, dtype=torch.int32),
                                 context_lens=torch.ones(4, dtype=torch.int32),
                                 block_tables=torch.zeros(4, 2, dtype=torch.int32),
                                 outputs=torch.zeros(4, 8), draft_outputs=torch.ones(4, 3))

    def test_catch_up_skips_current_and_padded_rows_at_page_boundary(self):
        runner = self.runner
        tables = torch.tensor([[1, -1], [3, 0], [2, -1]], dtype=torch.int32)
        cu = torch.tensor([0, 1, 3, 4], dtype=torch.int32)
        slots = torch.tensor([261, 1023, 0, 515], dtype=torch.int32)
        set_context(True, cu_seqlens_q=cu, slot_mapping=slots)
        graph = runner._decode_graph(3, 2, draft=True)
        _catch_up_draft(runner, graph, torch.tensor([11, 21, 22, 31]),
                        torch.tensor([5, 255, 256, 3]), cu[1:] - 1, tables)
        runner.draft_graphs[4].replay.assert_called_once()
        runner.graphs[4].replay.assert_not_called()
        self.assertEqual(runner.graph_vars["slot_mapping"].tolist(), [-1, 1023, -1, -1])
        self.assertEqual(runner.graph_vars["context_lens"].tolist(), [0, 256, 0, 0])
        self.assertEqual(runner.graph_vars["input_ids"][1].item(), 21)
        self.assertEqual(slots.tolist(), [261, 1023, 0, 515])
        self.assertIsNone(runner._decode_graph(3, 3, draft=True))
        self.assertIsNone(runner._decode_graph(5, 1, draft=True))

    def test_first_draft_forward_respects_budget_per_microbatch(self):
        self.runner.config.max_num_batched_tokens = 6
        seqs = [Sequence([i] * 5) for i in range(3)]
        for seq, cached in zip(seqs, (1, 2, 2)):
            seq.draft_num_cached_tokens = cached

        def verify(runner, batch, k, starts):
            return torch.tensor([[s.last_token] for s in batch])

        with patch("nanovllm.engine.speculative._run_batch", side_effect=verify) as run:
            self.assertEqual(run_speculative(self.runner, seqs, 1), [[0], [1], [2]])
        self.assertEqual([c.args[1] for c in run.call_args_list], [seqs[:1], seqs[1:]])

    def test_long_backlog_prefills_first_then_replays(self):
        runner = self.runner
        runner.draft_graphs[1] = Mock()
        runner.draft_model = Mock(return_value=torch.zeros(3, 3))
        runner.draft_model.compute_logits.return_value = torch.tensor([[1., 2.]])
        runner.model = Mock()
        runner.model.compute_logits.return_value = torch.tensor([[1., 2.], [1., 2.], [2., 1.]])
        runner.prepare_prefill = Mock(return_value=(torch.tensor([2, 3, 4]), torch.tensor([1, 2, 3])))
        set_context(True, cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32),
                    max_seqlen_q=3, block_tables=torch.tensor([[1]], dtype=torch.int32))
        seq = Sequence([7, 2, 3, 4], SamplingParams(temperature=0))
        self.assertEqual(run_speculative(runner, [seq], 2), [[1, 1, 0]])
        runner.draft_model.assert_called_once()
        runner.draft_graphs[1].replay.assert_called_once()
        self.assertEqual(runner.draft_model.compute_logits.call_args.args[0].shape, (1, 3))
        self.assertEqual(runner.graph_vars["slot_mapping"][0].item(), 260)
        self.assertIsNone(get_context().slot_mapping)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    @torch.inference_mode()
    def test_two_graphs_share_inputs_but_keep_distinct_outputs(self):
        runner = self.runner
        runner.config = SimpleNamespace(
            max_num_seqs=4, max_model_len=512, hf_config=SimpleNamespace(hidden_size=2, dtype=torch.float32),
            draft_hf_config=SimpleNamespace(hidden_size=3, dtype=torch.float32),
        )
        runner.model = lambda ids, pos: torch.stack([ids, pos], 1).float()
        runner.draft_model = lambda ids, pos: torch.stack([ids, pos, get_context().slot_mapping], 1).float()
        with torch.device("cuda"):
            runner.capture_cudagraph()
            ids, pos = torch.tensor([1, 2, 3]), torch.tensor([10, 11, 12])
            set_context(False, slot_mapping=torch.tensor([18, 19, 20], dtype=torch.int32),
                        context_lens=pos.int() + 1, block_tables=torch.zeros(3, 1, dtype=torch.int32))
            draft = runner.replay_decode(runner._decode_graph(3, 1, draft=True), ids, pos, draft=True)
            target = runner.replay_decode(runner._decode_graph(3, 1), ids + 4, pos + 1)
            self.assertEqual(draft.tolist(), [[1, 10, 18], [2, 11, 19], [3, 12, 20]])
            self.assertEqual(target.tolist(), [[5, 11], [6, 12], [7, 13]])
            self.assertEqual(runner.draft_graph_replays, 1)


class SpeculativeSamplingTest(unittest.TestCase):
    def test_greedy_first_mismatch_or_bonus(self):
        draft = torch.tensor([[1, 2, 3]] * 3)
        target = torch.tensor([[9, 2, 3, 4], [1, 8, 3, 4], [1, 2, 3, 4]])
        self.assertEqual(_verify_greedy(draft, target).tolist(),
                         [[9, -1, -1, -1], [1, 8, -1, -1], [1, 2, 3, 4]])

    def test_mixed_filters_repeat_per_request_in_vocab_order(self):
        logits = torch.tensor([[0., 2., 1.], [2., 0., 1.]] * 3)
        params = (torch.tensor([0., 1., 1.]), torch.tensor([-1, 2, -1]),
                  torch.tensor([1., 1., 0.5]), None)
        probs = _probabilities(logits, params, steps=2)
        one_hot = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
        torch.testing.assert_close(probs[:2], one_hot)
        torch.testing.assert_close(probs[4:], one_hot)
        torch.testing.assert_close(probs[2:4], logits[:2].masked_fill(logits[:2] == 0, -torch.inf).softmax(-1))

    def test_config_validates_k_and_vocab(self):
        for k in (-1, 33, True, 2.5):
            with self.assertRaisesRegex(ValueError, "speculative_k"):
                Config(".", speculative_k=k)
        target = SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16,
                                 max_position_embeddings=4096, vocab_size=100)
        draft = SimpleNamespace(**vars(target))
        draft.vocab_size += 1
        with patch("nanovllm.config.AutoConfig.from_pretrained", side_effect=[target, target, draft]):
            self.assertIsNone(Config(".", draft_model="missing", speculative_k=0).draft_model)
            with self.assertRaisesRegex(ValueError, "词表"):
                Config(".", draft_model=".")


if __name__ == "__main__":
    unittest.main()
