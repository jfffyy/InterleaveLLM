"""V20 只用 CPU 测试预算边界、设备余量和回退。"""
import unittest
from contextlib import ExitStack
from math import ceil
from unittest.mock import Mock, patch
from weakref import ref

from nanovllm.engine import graph_cache
from experiments.w8a8_dispatch import lazy_prefill as lazy
from experiments.w8a8_dispatch.lazy_prefill import MIB, PrefillGraphCache
from experiments.w8a8_dispatch.test_lazy_prefill import plan

A, B, C, S = (3, 896), (32, 2048), (3, 256), (3, 512)


class FakeGraph:
    def __init__(self, mib):
        self.nbytes = mib * MIB

    def __call__(self, *args, **kwargs):
        return "graph"


class TestBudgetPrefill(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.sizes = {A: 116, B: 262, C: 30, S: 60}
        self.cache = PrefillGraphCache(eviction_policy="lru", memory_budget_mib=300)
        self.runner = Mock()
        self.runner.run.side_effect = lambda *args: self.runner.run_model("ids", "pos", True)
        self.runner.run_model.return_value = "eager"
        self.build = stack.enter_context(patch.object(graph_cache, "DynamicHeadGraph",
            side_effect=lambda runner, batch, size: FakeGraph(self.sizes[batch, size])))
        # 用普通函数，避免 Mock 的调用记录意外持有被测对象。
        stack.enter_context(patch.object(graph_cache, "graph_pool_bytes", lambda g: g.nbytes))
        cuda = lazy.torch.cuda
        self.stream = stack.enter_context(patch.object(cuda, "current_stream"))
        self.empty = stack.enter_context(patch.object(cuda, "empty_cache"))
        self.info = stack.enter_context(patch.object(cuda, "mem_get_info", return_value=(1000*MIB, 2000*MIB)))

    def capture(self, key):
        return self.cache.capture(self.runner, *key)

    def test_multi_eviction_releases_before_capture_and_keeps_history(self):
        a, c = ref(self.capture(A)), ref(self.capture(C))
        self.cache.get(*A)
        self.assertEqual(list(self.cache.order), [C, A])

        def build(*args):
            self.assertIsNone(a())
            self.assertIsNone(c())
            self.assertEqual(self.cache.used_memory, 0)
            return FakeGraph(262)

        self.build.side_effect = build
        self.capture(B)
        self.assertEqual(self.cache.evictions, 2)
        self.assertEqual(list(self.cache.order), [B])
        self.assertEqual(self.cache.used_memory, 262*MIB)
        self.assertEqual(self.cache.estimate_memory(*A), 116*MIB)
        self.assertEqual(self.cache.estimate_memory(2, 896), ceil(896*0.13*MIB))
        self.stream.return_value.synchronize.assert_called_once_with()
        self.empty.assert_not_called()

    def test_at_limit_can_stay_then_trim_to_target(self):
        self.sizes[S] = 68
        self.capture(B)
        self.capture(S)
        self.assertEqual(self.cache.used_memory, 330*MIB)
        self.assertEqual(self.cache.evictions, 0)
        self.cache.get(*B)  # S B，加 C 后触发回收，删除 S 便能回到 292。
        self.capture(C)
        self.assertEqual(list(self.cache.order), [B, C])
        self.assertEqual(self.cache.used_memory, 292*MIB)

    def test_recheck_underestimate_and_reclaim_to_target(self):
        self.sizes.update({C: 20, A: 210, S: 110})
        self.capture(C)
        self.capture(A)
        # 预估 296.56，实测 340。只删 20 已低于 330，仍需继续回到 300 以内。
        self.capture(S)
        self.assertEqual(list(self.cache.order), [S])
        self.assertEqual(self.cache.used_memory, 110*MIB)
        self.assertEqual(self.cache.evictions, 2)

    def test_reject_oversize_without_changing_existing_graphs(self):
        self.capture(A)
        self.assertIsNone(self.capture((32, 3072)))
        self.assertEqual(self.cache.last_skip, "oversize")
        self.sizes[C] = 301
        self.assertIsNone(self.capture(C))
        self.assertEqual(self.cache.last_skip, "oversize_actual")
        self.assertIsNone(self.capture(C))  # 记住了 301，不再重复捕获
        self.assertEqual(self.cache.last_skip, "oversize")
        self.assertEqual(self.build.call_count, 2)
        self.assertEqual(list(self.cache.order), [A])
        self.assertEqual(self.cache.used_memory, 116*MIB)
        self.stream.assert_not_called()

    def test_padding_uses_bucket_and_fallback_retries_after_pressure(self):
        route = lazy.LazyBuckets(self.runner, 3, {896: 96}, capture_threshold=2, cache=self.cache)
        padded = plan(200, 300, 300)
        # 130 能放下 800 的预估量加余量，但放不下 896 的。
        self.info.return_value = (130*MIB, 2000*MIB)
        self.assertEqual(route([], padded), "eager")
        self.assertEqual(route([], padded), "eager")
        self.assertEqual(self.cache.last_skip, "low_free")
        self.assertFalse(route.capture_ms)
        self.assertFalse(self.cache.memory_history)
        self.build.assert_not_called()
        self.empty.assert_called_once_with()
        self.info.return_value = (140*MIB, 2000*MIB)
        self.assertEqual(route([], padded), "graph")
        self.assertFalse(route.pending_hits)
        self.info.reset_mock()
        self.assertEqual(route([], padded), "graph")
        self.info.assert_not_called()

    def test_pressure_rechecks_real_free_even_after_eviction(self):
        self.capture(C)
        self.info.return_value = (120*MIB, 2000*MIB)
        self.assertIsNone(self.capture(A))
        self.assertEqual(self.cache.last_skip, "low_free")
        self.assertEqual(self.cache.used_memory, 0)
        self.assertEqual(self.cache.evictions, 1)
        self.build.assert_called_once_with(self.runner, *C)
        self.empty.assert_called_once_with()

    def test_pressure_can_recover_without_evicting_cached_graphs(self):
        self.capture(C)
        self.info.side_effect = [(10*MIB, 2000*MIB), (160*MIB, 2000*MIB)]
        self.capture(A)
        self.assertEqual(list(self.cache.order), [C, A])
        self.empty.assert_called_once_with()
        self.assertEqual(self.cache.used_memory, 146*MIB)

    def test_oom_can_retry_without_hiding_other_errors(self):
        self.build.side_effect = [lazy.torch.cuda.OutOfMemoryError("oom"), RuntimeError("bug"), FakeGraph(116)]
        self.assertIsNone(self.capture(A))
        self.assertEqual(self.cache.last_skip, "oom")
        with self.assertRaisesRegex(RuntimeError, "bug"):
            self.capture(A)
        self.assertFalse(self.cache.order)
        self.assertFalse(self.cache.memory_history)
        self.assertEqual(self.cache.used_memory, 0)
        self.capture(A)
        self.assertEqual(self.cache.used_memory, 116*MIB)
        self.assertIsNone(self.cache.last_skip)

    def test_combined_count_cap_and_measured_size_on_recapture(self):
        self.cache = PrefillGraphCache(1, memory_budget_mib=300, memory_limit_mib=300)
        self.capture(C)
        self.capture(A)
        self.sizes[C] = 32
        self.capture(C)
        self.assertEqual(self.cache.used_memory, 32*MIB)
        self.assertEqual(self.cache.memory_history[C], 32*MIB)
        self.assertEqual(self.cache.evictions, 2)
        self.assertEqual(list(self.cache.order), [C])

    def test_unknown_pool_size_is_not_admitted(self):
        self.sizes[A] = 0
        self.assertIsNone(self.capture(A))
        self.assertEqual(self.cache.last_skip, "unmeasured")
        self.assertFalse(self.cache.order)
        self.assertFalse(self.cache.memory_history)

    def test_no_memory_calls_when_disabled(self):
        self.cache = PrefillGraphCache(1)
        self.capture(C)
        self.capture(A)
        self.info.assert_not_called()
        self.empty.assert_not_called()
        self.assertFalse(self.cache.memory_history)
        self.build.side_effect = lazy.torch.cuda.OutOfMemoryError("oom")
        with self.assertRaises(lazy.torch.cuda.OutOfMemoryError):
            self.capture(C)

    def test_invalid_budgets(self):
        for target, limit in [(0, None), (-1, None), (0.3, None), (True, None), (None, 300),
                              (300, 299), (300, 330.5), (1, True)]:
            with self.subTest(target=target, limit=limit), self.assertRaises(ValueError):
                PrefillGraphCache(memory_budget_mib=target, memory_limit_mib=limit)
