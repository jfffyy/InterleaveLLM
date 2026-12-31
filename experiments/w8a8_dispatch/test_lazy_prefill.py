"""在 CPU 上验证 V15 至 V19 的按需捕获、计数、复用和淘汰。"""
from pathlib import Path
import unittest
from unittest.mock import Mock, call, patch

from nanovllm.engine import graph_cache
from experiments.w8a8_dispatch import lazy_prefill as lazy
from nanovllm.engine.scheduler import StepItem, StepPlan


def plan(*counts, start=0, decode=False):
    return StepPlan(tuple(StepItem(i, start, n, decode, True) for i, n in enumerate(counts)))


class TestLazyPrefill(unittest.TestCase):
    def setUp(self):
        self.runner = Mock()
        self.runner.config.tensor_parallel_size = 1
        self.runner.config.linear_backend = "w8a8"
        self.runner.config.kv_cache_dtype = "auto"
        self.runner.config.model = "/mock/model"
        self.forward = self.runner.run_model
        self.runner.run.side_effect = lambda seqs, step: self.runner.run_model("ids", "pos", True)
        factory = patch.object(graph_cache, "DynamicHeadGraph", side_effect=lambda *args: Mock())
        self.capture = factory.start()
        self.addCleanup(factory.stop)

    def test_capture_once_and_reuse_across_lengths(self):
        route = lazy.LazyBuckets(self.runner, 3, {512: 128, 896: 120})
        self.capture.assert_not_called()
        route([], plan(200, 300, 300))
        graph = route.graphs[896]
        graph.assert_called_once_with("ids", "pos", True, last_len=300)
        route([], plan(160, 160, 160))
        route([], plan(300, 300, 296))
        self.assertIs(route.graphs[896], graph)
        self.assertEqual(graph.call_count, 2)
        self.assertEqual(self.capture.call_args_list, [call(self.runner, 3, 896), call(self.runner, 3, 512)])
        self.assertIs(self.runner.run_model, self.forward)

    def test_invalid_requests_dont_trigger_capture(self):
        route = lazy.LazyBuckets(self.runner, 3, {512: None, 896: 96})
        cases = [plan(200, 300), plan(200, 300, 299), plan(100, 250, 450), plan(100, 200, 212),
                 plan(200, 300, 300, start=1), plan(1, 1, 1, decode=True), plan(300, 300, 300)]
        for step in cases:
            route([], step)
        self.capture.assert_not_called()
        self.assertEqual(self.forward.call_count, len(cases))
        self.assertEqual(route.graphs, {})
        self.assertEqual(route.hits, {})

    def test_capture_on_third_eligible_batch(self):
        route = lazy.LazyBuckets(self.runner, 3, {512: 0, 896: 96}, capture_threshold=3)
        route([], plan(256, 256, 384))
        route([], plan(128, 128, 256))  # 另一个桶
        route([], plan(100, 250, 450))  # 末条过长
        route([], plan(200, 300, 300))
        route([], plan(200, 300, 299))  # 比填充上限多 1
        self.assertEqual(route.hits, {896: 2, 512: 1})
        self.assertEqual(self.forward.call_count, 5)
        self.capture.assert_not_called()
        route([], plan(300, 300, 296))
        route([], plan(200, 300, 300))
        self.capture.assert_called_once_with(self.runner, 3, 896)
        self.assertEqual(route.graphs[896].call_count, 2)
        self.assertEqual(route.hits, {896: 4, 512: 1})
        self.assertIs(self.runner.run_model, self.forward)

    def test_independent_batches_and_explicit_capture(self):
        a = lazy.LazyBuckets(self.runner, 3, {512: 0}, capture_threshold=2)
        b = lazy.LazyBuckets(self.runner, 2, {512: 0}, capture_threshold=2)
        a([], plan(128, 128, 256))
        b([], plan(256, 256))
        self.capture.assert_not_called()
        a([], plan(128, 128, 256))
        self.capture.assert_called_once_with(self.runner, 3, 512)
        self.assertEqual(b.hits[512], 1)
        b.capture(512)
        self.assertEqual(b.hits[512], 1)
        b([], plan(256, 256))
        self.assertEqual(self.capture.call_count, 2)

    def test_capture_threshold_must_be_positive_integer(self):
        for threshold in (0, -1, False, 2.5, "3"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                lazy.LazyBuckets(self.runner, 3, {512: 0}, capture_threshold=threshold)

    def test_expire_left_boundary_and_keep_captured_graph(self):
        clock = Mock(side_effect=[0, 30, 60, 61])
        route = lazy.LazyBuckets(self.runner, 3, {896: 96}, capture_threshold=3,
                                 window_seconds=60, clock=clock)
        route([], plan(256, 256, 384))
        route([], plan(200, 300, 300))
        route([], plan(100, 250, 450))  # 不合格的 800 不读时钟也不计数
        route([], plan(300, 300, 296))
        self.assertEqual(list(route.recent_hits[896]), [30, 60])
        self.capture.assert_not_called()
        route([], plan(256, 256, 384))
        route([], plan(256, 256, 384))  # 图已存在，直接复用，不再读时钟
        self.capture.assert_called_once_with(self.runner, 3, 896)
        self.assertEqual(route.graphs[896].call_count, 2)
        self.assertEqual(route.hits[896], 5)
        self.assertEqual(route.recent_hits, {})
        self.assertEqual(clock.call_count, 4)

    def test_sparse_days_and_independent_bursts(self):
        day = 86400
        clock = Mock(side_effect=[0, 14*day, 29*day, 29*day, 29*day, 29*day])
        route = lazy.LazyBuckets(self.runner, 3, {256: 0, 512: 0}, capture_threshold=3,
                                 window_seconds=60, clock=clock)
        for _ in range(3):
            route([], plan(80, 80, 96))
        self.assertEqual(route.hits[256], 3)
        self.assertEqual(list(route.recent_hits[256]), [29*day])
        self.capture.assert_not_called()
        for _ in range(3):
            route([], plan(128, 128, 256))
        self.capture.assert_called_once_with(self.runner, 3, 512)
        self.assertEqual(list(route.recent_hits), [256])

    def test_expire_multiple_hits_and_retry_without_unbounded_history(self):
        clock = Mock(side_effect=[0, 1, 100, 101, 102, 103, 104])
        route = lazy.LazyBuckets(self.runner, 3, {512: 0}, capture_threshold=3,
                                 window_seconds=10, clock=clock)
        for _ in range(4):
            route([], plan(128, 128, 256))
        self.assertEqual(list(route.recent_hits[512]), [100, 101])
        self.capture.side_effect = [RuntimeError("capture"), RuntimeError("capture"), Mock()]
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "capture"):
                route([], plan(128, 128, 256))
        self.assertEqual(list(route.recent_hits[512]), [101, 102, 103])
        route([], plan(128, 128, 256))
        self.assertFalse(route.recent_hits)

    def test_window_requires_finite_positive_duration(self):
        for window in (0, -1, True, "60", float("nan"), float("inf")):
            with self.subTest(window=window), self.assertRaises(ValueError):
                lazy.LazyBuckets(self.runner, 3, {512: 0}, window_seconds=window)

    @patch.object(lazy.torch.cuda, "current_stream")
    def test_fifo_cross_batch_and_hits_keep_order(self, stream):
        cache = lazy.PrefillGraphCache(2)
        a = lazy.LazyBuckets(self.runner, 3, {512: 0, 896: 0}, cache=cache)
        b = lazy.LazyBuckets(self.runner, 2, {512: 0}, cache=cache)
        a([], plan(128, 128, 256))
        b([], plan(256, 256))
        a([], plan(128, 128, 256))
        a([], plan(100, 250, 450))  # 回退不淘汰
        self.assertEqual(list(cache.order), [(3, 512), (2, 512)])
        stream.assert_not_called()
        a([], plan(256, 256, 384))
        self.assertEqual(list(cache.order), [(2, 512), (3, 896)])
        self.assertEqual(set(a.graphs), {896})
        self.assertIn(512, b.graphs)
        self.assertEqual(cache.evictions, 1)
        stream.return_value.synchronize.assert_called_once_with()

    @patch.object(lazy.torch.cuda, "current_stream")
    def test_abacacac(self, stream):
        steps = {"A": plan(256, 256, 384), "B": plan(*([64]*32)), "C": plan(80, 80, 96)}
        labels = {(3, 896): "A", (32, 2048): "B", (3, 256): "C"}
        for policy, order, evictions in (
            ("fifo", ["A", "AB", "AB", "BC", "CA", "CA", "CA", "CA"], 2),
            ("lru",  ["A", "AB", "BA", "AC", "CA", "AC", "CA", "AC"], 1),
        ):
            with self.subTest(policy=policy), patch.object(lazy, "profile", return_value={}), \
                    patch.object(lazy, "load", return_value={}):
                route = lazy.LazyPrefill(self.runner, max_graphs=2, eviction_policy=policy)
                self.capture.reset_mock()
                for name, expected in zip("ABACACAC", order, strict=True):
                    route([], steps[name])
                    self.assertEqual("".join(labels[k] for k in route.cache.order), expected)
                self.assertEqual(route.cache.evictions, evictions)
                self.assertEqual(self.capture.call_count, 2 + evictions)

    @patch.object(lazy.torch.cuda, "current_stream")
    def test_lru_only_refreshes_eligible_hits(self, stream):
        cache = lazy.PrefillGraphCache(2, eviction_policy="lru")
        a = lazy.LazyBuckets(self.runner, 3, {512: 0, 896: 96}, cache=cache)
        b = lazy.LazyBuckets(self.runner, 2, {896: 0}, cache=cache)
        a([], plan(256, 256, 384))
        b([], plan(448, 448))
        a.capture(896)  # 预捕获不应刷新
        a([], plan(100, 250, 450))  # 末条过长，回退不应刷新
        self.assertEqual(list(cache.order), [(3, 896), (2, 896)])
        a([], plan(200, 300, 300))  # 填充后复用 896
        self.assertEqual(list(cache.order), [(2, 896), (3, 896)])
        stream.assert_not_called()
        a([], plan(128, 128, 256))
        self.assertEqual(list(cache.order), [(3, 896), (3, 512)])
        self.assertFalse(b.graphs)
        stream.return_value.synchronize.assert_called_once_with()

    def test_invalid_eviction_policy(self):
        with self.assertRaises(ValueError):
            lazy.PrefillGraphCache(2, eviction_policy="unknown")

    @patch.object(lazy.torch.cuda, "current_stream")
    def test_requalify_after_eviction(self, stream):
        for window in (None, 60):
            with self.subTest(window=window):
                cache = lazy.PrefillGraphCache(1)
                route = lazy.LazyBuckets(self.runner, 3, {512: 0, 896: 0}, cache=cache,
                                         capture_threshold=2, window_seconds=window, clock=lambda: 5)
                a, b = plan(128, 128, 256), plan(256, 256, 384)
                for step in (a, a, a, b, b, a):
                    route([], step)
                self.assertEqual(list(cache.order), [(3, 896)])
                self.assertEqual(cache.evictions, 1)
                route([], a)
                self.assertEqual(list(cache.order), [(3, 512)])
                self.assertEqual(route.hits[512], 5)
                self.assertEqual(cache.evictions, 2)

    @patch.object(lazy.torch.cuda, "current_stream")
    def test_fifo_failed_capture_does_not_publish_key(self, stream):
        cache = lazy.PrefillGraphCache(1)
        route = lazy.LazyBuckets(self.runner, 3, {512: 0, 896: 0}, cache=cache)
        self.capture.side_effect = [Mock(), RuntimeError("capture"), Mock()]
        route.capture(512)
        with self.assertRaisesRegex(RuntimeError, "capture"):
            route.capture(896)
        self.assertFalse(cache.order)
        self.assertFalse(route.graphs)
        route.capture(896)
        route.capture(896)
        self.assertEqual(list(cache.order), [(3, 896)])
        self.assertEqual(cache.evictions, 1)

    def test_fifo_capacity_is_positive(self):
        for value in (0, -1, False, "2", 2.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lazy.PrefillGraphCache(value)

    def test_failed_capture_not_published(self):
        route = lazy.LazyBuckets(self.runner, 3, {896: 96})
        self.capture.side_effect = [RuntimeError("capture"), Mock()]
        with self.assertRaisesRegex(RuntimeError, "capture"):
            route([], plan(200, 300, 300))
        self.assertFalse(route.graphs)
        self.assertIs(self.runner.run_model, self.forward)
        route([], plan(200, 300, 300))
        self.assertEqual(list(route.graphs), [896])

    def test_untuned_only_accepts_exact_and_disabled_stays_disabled(self):
        with patch.object(lazy, "profile", return_value={}), \
             patch.object(lazy, "load", return_value={(3, 512, 512): {"max_padding": None}}) as load:
            route = lazy.LazyPrefill(self.runner, Path("/mock"))
            self.assertEqual(route.graphs(), {})
            route([], plan(200, 300, 300))
            route([], plan(128, 128, 256))
            self.capture.assert_not_called()
            route([], plan(300, 300, 296))
            route([], plan(*([64]*32)))
            self.assertEqual(set(route.graphs()), {(3, 896), (32, 2048)})
            load.assert_called_once()
