"""V23–V25 在 CPU 上验证选图、持久化、预捕获和引擎路由。"""
from dataclasses import replace
import json
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.config import Config
from nanovllm.engine.graph_cache import MIB, PrefillGraphCache
from nanovllm.engine.graph_history import History, Record, select_graphs
from nanovllm.engine.graph_manager import GraphManager
from nanovllm.engine.graph_policy import Shape
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.scheduler import StepItem, StepPlan

PURE = Shape("pure", 3, 256)
MIXED = Shape("mixed", 3, 256)
ROW = Record(10, 3*MIB, 12, 2, 40)


class SelectionTest(unittest.TestCase):
    def test_hot_large_graph_or_two_smaller_graphs(self):
        large = Shape("pure", 32, 2048)
        records = {large: Record(40, 6*MIB, 5, 2, 20), PURE: ROW, MIXED: ROW}
        self.assertEqual(select_graphs(records, 6, "frequency"), [large])
        self.assertEqual(set(select_graphs(records, 6, "benefit")), {PURE, MIXED})
        self.assertEqual(select_graphs(records, 0, "benefit"), [])

    def test_fractional_cost_nonpositive_and_incomplete_observations(self):
        for row in (replace(ROW, pool_bytes=3*MIB+1), replace(ROW, capture_ms=100),
                    replace(ROW, pool_bytes=0), replace(ROW, replay_ms=0), replace(ROW, capture_ms=0)):
            self.assertEqual(select_graphs({PURE: row}, 3, "benefit"), [])
        with self.assertRaises(ValueError):
            select_graphs({}, -1, "benefit")
        with self.assertRaises(ValueError):
            select_graphs({}, 1, "other")

    def test_knapsack_matches_exhaustive_search(self):
        rng = Random(24)
        for _ in range(40):
            rows = {Shape("pure", 3, i+3): Record(rng.randint(1, 25), rng.randint(1, 8)*MIB, 5, 2, 10)
                    for i in range(7)}
            budget = rng.randrange(20)
            selected = select_graphs(rows, budget, "benefit")
            self.assertEqual(len(selected), len(set(selected)))
            self.assertLessEqual(sum(rows[k].mib for k in selected), budget)
            best = 0
            for mask in range(1 << len(rows)):
                choice = [r for i, r in enumerate(rows.values()) if mask & (1 << i)]
                if sum(r.mib for r in choice) <= budget:
                    best = max(best, sum(r.benefit for r in choice))
            self.assertEqual(sum(rows[k].benefit for k in selected), best)


class HistoryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=4096, max_model_len=1024,
                                   num_kvcache_blocks=64, kvcache_block_size=256, graph_mixed=True,
                                   graph_history_dir=tmp.name, graph_policy="benefit",
                                   decode_first=True, graph_budget_mib=10)
        fingerprint = patch("nanovllm.engine.graph_history.fingerprint", return_value={"gpu": "test"})
        self.profile = fingerprint.start()
        self.addCleanup(fingerprint.stop)
        self.history = History(self.cfg)
        self.runner = ModelRunner.__new__(ModelRunner)
        self.runner.config = self.cfg
        self.runner._run = Mock(return_value=[7])
        self.plan = StepPlan(tuple(StepItem(i, 0, n, False, True) for i, n in enumerate((80, 80, 96))))

    def test_roundtrip_and_isolation(self):
        self.history.write({PURE: ROW, MIXED: ROW})
        self.assertEqual(History(self.cfg).read(), {PURE: ROW, MIXED: ROW})
        self.cfg.graph_mixed = False
        self.assertEqual(self.history.read(), {PURE: ROW})
        self.profile.return_value = {"gpu": "other"}
        self.assertEqual(History(self.cfg).read(), {})

    def test_invalid_entry_and_unparseable_file(self):
        self.history.write({PURE: ROW, MIXED: ROW})
        path = self.history.path
        data = json.loads(path.read_text())
        data["results"]["2,3,256"]["replay_ms"] = float("nan")
        data["results"]["1,1,513"] = data["results"]["1,3,256"]
        path.write_text(json.dumps(data))
        self.assertEqual(self.history.read(), {PURE: ROW})
        path.write_text("{")
        with self.assertWarns(UserWarning):
            self.assertEqual(self.history.read(), {})

    def test_bad_write_preserves_history_and_smaller_kv_pool_skips_oversize(self):
        big = Shape("pure", 3, 512)
        self.history.write({big: ROW})
        with self.assertRaises(ValueError):
            self.history.write({PURE: replace(ROW, visits=-1)})
        self.assertEqual(self.history.read(), {big: ROW})
        self.cfg.num_kvcache_blocks = 1
        self.assertEqual(self.history.read(), {})

    @patch("torch.cuda.mem_get_info", return_value=(100*MIB, 200*MIB))
    @patch("nanovllm.engine.graph_cache.graph_pool_bytes", side_effect=[6*MIB, 5*MIB])
    def test_preload_actual_size_cannot_evict_previous_selection(self, *args):
        cache = PrefillGraphCache(memory_budget_mib=10)
        cache.memory_history.update({(3, 256): 5*MIB, (3, 512): 4*MIB})
        first = cache.capture(self.runner, 3, 256, factory=object, preload=True)
        self.assertIsNone(cache.capture(self.runner, 3, 512, factory=object, preload=True))
        self.assertEqual(cache.last_skip, "preload_budget_actual")
        self.assertIs(cache.get(3, 256), first)
        self.assertEqual((cache.used_memory, cache.evictions), (6*MIB, 0))

    @patch("torch.cuda.mem_get_info", return_value=(100*MIB, 200*MIB))
    @patch("nanovllm.engine.graph_cache.graph_pool_bytes", return_value=3*MIB)
    @patch("nanovllm.engine.graph_cache.DynamicHeadGraph")
    @patch("nanovllm.engine.graph_manager.MixedGraph")
    def test_preload_is_not_a_visit_and_replay_counts_actual_execution(self, mixed, pure, *args):
        self.history.write({PURE: ROW, MIXED: ROW})
        mixed.return_value.replays = pure.return_value.replays = 0
        manager = self.runner.graph_manager = GraphManager(self.runner)
        self.assertEqual(set(manager.snapshot()["preloaded"]), {PURE, MIXED})
        self.assertIsNone(manager.save())
        self.assertEqual(self.history.read(), {PURE: ROW, MIXED: ROW})
        self.runner.run([], self.plan)
        self.assertIs(self.runner._run.call_args.kwargs["forward"], pure.return_value)
        self.assertEqual(manager.snapshot()["pure_eager"], 1)
        def replay(*args, forward):
            forward.replays += 1
        self.runner._run.side_effect = replay
        mixed_plan = StepPlan((StepItem(0, 1, 1, True, True), StepItem(1, 0, 127, False, False),
                               StepItem(2, 0, 128, False, True)))
        self.runner.run([], mixed_plan)
        self.assertEqual(mixed.return_value.replays, 1)
        self.assertEqual(manager.snapshot()["mixed_replays"], 1)
        manager.save()
        self.assertEqual({k: r.visits for k, r in self.history.read().items()}, {PURE: 1, MIXED: 1})

    def test_first_slow_observation_does_not_trigger_capture(self):
        manager = self.runner.graph_manager = GraphManager(self.runner)
        manager.gate.costs[PURE].eager.append(1500)
        manager.gate.costs[PURE].misses.append(0)
        with patch.object(manager, "_capture") as capture:
            self.runner.run([], self.plan)
            capture.assert_not_called()
        self.assertEqual(manager.snapshot()["pure_eager"], 1)

    def test_decode_bypasses_manager_and_cached_prefill_falls_back(self):
        manager = self.runner.graph_manager = GraphManager(self.runner)
        self.runner.run([], StepPlan((StepItem(0, 8, 1, True, True),)))
        self.assertEqual(manager.gate.step, 0)
        self.runner.run([], StepPlan((StepItem(0, 8, 64, False, False),)))
        self.assertEqual(manager.gate.step, 1)
        self.assertEqual(manager.snapshot()["shapes"], 0)
        self.assertEqual(self.runner._run.call_count, 2)


class EngineConfigTest(unittest.TestCase):
    def test_options_are_explicit(self):
        hf = SimpleNamespace(model_type="qwen3", dtype=torch.bfloat16, max_position_embeddings=1024)
        with patch("nanovllm.config.AutoConfig.from_pretrained", return_value=hf):
            self.assertEqual(Config(".").graph_policy, "off")
            self.assertEqual(Config(".", graph_policy="frequency").graph_budget_mib, 300)
            for invalid in (dict(graph_budget_mib=0), dict(enforce_eager=True), dict(tensor_parallel_size=2),
                            dict(kv_cache_dtype="int8"), dict(graph_mixed="false"), dict(graph_history_dir=""),
                            dict(linear_backend="w8a8_v12")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    Config(".", graph_policy="benefit", **invalid)
            hf.dtype = torch.float16
            with self.assertRaises(ValueError):
                Config(".", graph_policy="adaptive")

    def test_disabled_and_idempotent_exit(self):
        llm = LLMEngine.__new__(LLMEngine)
        runner = llm.model_runner = Mock(graph_manager=None)
        llm.ps = []
        self.assertEqual(llm.graph_stats, {})
        self.assertIsNone(llm.save_graph_history())
        llm.exit()
        llm.exit()
        runner.call.assert_called_once_with("exit")
