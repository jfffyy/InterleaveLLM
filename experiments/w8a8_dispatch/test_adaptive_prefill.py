"""用 CPU 缓冲区和模拟时钟验证混合图、频率预测与回退。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.w8a8_dispatch import adaptive_prefill as adaptive
from nanovllm.engine import graph_kernels as mixed_graph
from nanovllm.engine import graph_cache
from experiments.w8a8_dispatch import lazy_prefill as lazy
from experiments.w8a8_dispatch.adaptive_prefill import AdaptivePrefill, BreakEven, Shape, mixed_shape
from nanovllm.engine.scheduler import StepItem, StepPlan
from nanovllm.utils.context import Context

KEY = Shape("mixed", 32, 95)
CONFIG = SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=4096, max_model_len=1024,
                         tensor_parallel_size=1, linear_backend="w8a8", kv_cache_dtype="auto", model="dummy")


class TestBreakEven(unittest.TestCase):
    def test_first_cost_then_use_actual_costs_after_eviction(self):
        gate = BreakEven(prior_capture_ms=200)
        costs = gate.costs[KEY]
        costs.eager.append(20)
        self.assertEqual(gate.threshold(KEY), 20)
        for i in range(1, 21):
            gate.step = i
            self.assertEqual(gate.admit(KEY), i == 20)
        gate.captured(KEY, 100)
        costs.replay.append(4)
        self.assertEqual(gate.threshold(KEY), 7)
        self.assertFalse(costs.misses)
        gate.step += 1
        self.assertFalse(gate.admit(KEY))

    def test_wait_for_measurement_and_ignore_slow_replays(self):
        gate = BreakEven()
        c = gate.costs[KEY]
        self.assertIsNone(gate.threshold(KEY))
        c.eager.append(30)
        c.replay.append(31)
        self.assertIsNone(gate.threshold(KEY))
        for gate.step in range(80):
            self.assertFalse(gate.admit(KEY))
        self.assertEqual(len(c.misses), gate.window)

    def test_sparse_shapes_age_out_and_do_not_share_history(self):
        gate = BreakEven(window=4, prior_capture_ms=10)
        gate.costs[KEY].eager.append(20)
        for gate.step in (1, 5, 10):
            self.assertFalse(gate.admit(KEY))
        gate.step += 1
        self.assertTrue(gate.admit(KEY))
        self.assertFalse(gate.admit(Shape("pure", 32, 95)))
        self.assertFalse(gate.admit(Shape("mixed", 31, 95)))

    def test_invalid_gate_arguments(self):
        for args in (dict(window=True), dict(window=1), dict(prior_capture_ms=0),
                     dict(prior_capture_ms=float("nan")), dict(prior_saving_ratio=1.1)):
            with self.assertRaises(ValueError):
                BreakEven(**args)


def plan(start=63, decode_count=1, prefill_start=0, prefill_count=64):
    return StepPlan((StepItem(1, start, decode_count, True, True),
                     StepItem(2, prefill_start, prefill_count, False, False)))


class TestMixedRoute(unittest.TestCase):
    def test_mixed_shape_requires_history_and_valid_bounds(self):
        self.assertEqual(mixed_shape(plan(prefill_start=256), CONFIG), Shape("mixed", 2, 65))
        for bad in (plan(start=0), plan(decode_count=2), plan(prefill_start=1000),
                    plan(prefill_count=0), StepPlan(plan().items[:1]), StepPlan(plan().items[1:])):
            self.assertIsNone(mixed_shape(bad, CONFIG))

    def test_mixed_and_pure_use_distinct_lru_entries(self):
        runner = Mock()
        runner.config = CONFIG
        runner.run.side_effect = lambda *args: runner.run_model("ids", "pos", True)
        original = runner.run_model

        class Graph:
            def __init__(self, *args):
                self.replays = 0

            def __call__(self, *args, **kwargs):
                self.replays += 1
                return "replayed"

        pure = StepPlan(tuple(StepItem(i, 0, n, False, True) for i, n in enumerate((80, 80, 96))))
        mixed = StepPlan((StepItem(0, 63, 1, True, True), StepItem(1, 7, 1, True, True),
                          StepItem(2, 0, 254, False, False)))
        with patch.object(lazy, "profile", return_value={}), patch.object(lazy, "load", return_value={}), \
             patch.object(adaptive, "MixedGraph", Graph), patch.object(graph_cache, "DynamicHeadGraph", Graph), \
             patch.object(adaptive, "perf_counter", side_effect=range(100)), \
             patch.object(lazy.torch.cuda, "current_stream"):
            route = AdaptivePrefill(runner, memory_budget_mib=None, max_graphs=2)
            for task in (pure, mixed):
                self.assertIs(route([], task), original.return_value)
                self.assertEqual(route([], task), "replayed")
            self.assertEqual(len(route.graphs()), 2)
            self.assertEqual(route([], pure), "replayed")
            route([], plan())
            route([], plan())
            self.assertEqual(list(route.cache.order), [(3, 256), (("mixed", 2), 65)])
            self.assertEqual(route.stats["mixed_captures"], 2)
            self.assertIs(runner.run_model, original)

    def test_mixed_disable_and_decode_passthrough(self):
        runner = Mock()
        runner.config = CONFIG
        with patch.object(lazy, "profile", return_value={}), patch.object(lazy, "load", return_value={}):
            route = AdaptivePrefill(runner, mixed=False)
            for task in (plan(), StepPlan(plan().items[:1])):
                self.assertIs(route([], task), runner.run.return_value)
            self.assertFalse(route.gate.costs)
            self.assertEqual(route.gate.step, 1)

    def test_activation_restores_runner_on_error(self):
        runner = Mock()
        runner.config = CONFIG
        original = runner.run
        with patch.object(lazy, "profile", return_value={}), patch.object(lazy, "load", return_value={}):
            route = AdaptivePrefill(runner)
        with self.assertRaisesRegex(RuntimeError, "stop"), route.activate():
            self.assertIs(runner.run, route)
            self.assertIs(runner.run([], StepPlan(plan().items[:1])), original.return_value)
            raise RuntimeError("stop")
        self.assertIs(runner.run, original)

    def test_graph_buffers_and_fallback(self):
        g = mixed_graph.MixedGraph.__new__(mixed_graph.MixedGraph)
        g.original, g.model, g.graph = Mock(), Mock(), Mock()
        g.replays, g.max_q, g.max_k = 0, 64, 1024
        g.ids, g.pos = torch.zeros(65, dtype=torch.long), torch.zeros(65, dtype=torch.long)
        g.cu_q, g.cu_k = torch.zeros(3, dtype=torch.int32), torch.zeros(3, dtype=torch.int32)
        g.slots = torch.zeros(65, dtype=torch.int32)
        g.pages = torch.full((2, 4), 9, dtype=torch.int32)
        g.hidden = torch.ones(65, 4)
        ctx = Context(True, torch.tensor([0, 1, 65], dtype=torch.int32),
                      torch.tensor([0, 128, 192], dtype=torch.int32), 64, 128,
                      torch.arange(65, dtype=torch.int32),
                      block_tables=torch.tensor([[4], [1]], dtype=torch.int32))
        ids = torch.arange(65)
        with patch.object(mixed_graph, "get_context", return_value=ctx):
            self.assertIsNone(g(ids, ids, True, False))
            self.assertEqual(g.pages.tolist(), [[4, 0, 0, 0], [1, 0, 0, 0]])
            self.assertEqual(g.cu_q.tolist(), [0, 1, 65])
            self.assertEqual(g.cu_k.tolist(), [0, 128, 192])
            g.model.compute_logits.assert_not_called()
            ctx.block_tables = torch.tensor([[4, 3], [1, -1]], dtype=torch.int32)
            g(ids, ids, True)
            self.assertEqual(g.pages.tolist(), [[4, 3, 0, 0], [1, -1, 0, 0]])
            g.model.compute_logits.assert_called_once_with(g.hidden)
            for fields in (dict(block_tables=None), dict(max_seqlen_k=1025), dict(max_seqlen_q=65),
                           dict(block_tables=torch.zeros(2, 5, dtype=torch.int32)), dict(int8_pages=ids),
                           dict(slot_mapping=ids.int()[:-1])):
                with patch.multiple(ctx, **fields):
                    self.assertIs(g(ids, ids, True), g.original.return_value)
            self.assertEqual(g.replays, 2)
