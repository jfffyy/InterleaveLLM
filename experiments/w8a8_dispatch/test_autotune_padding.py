"""用 CPU 模拟交替计时、温启动和部分缓存损坏。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments.w8a8_dispatch import autotune_padding as tune
from experiments.w8a8_dispatch.profile_padding import choose_bucket
from nanovllm.engine.scheduler import StepItem, StepPlan


def plan(*counts):
    return StepPlan(tuple(StepItem(i, 0, n, False, True) for i, n in enumerate(counts)))


WIN = [10.0, 9.0]
LOSS = [9.0, 10.0]


class TestPaddingLimit(unittest.TestCase):
    def test_only_reachable_padding_can_be_tuned(self):
        self.assertEqual(tune.padding_grid(3, 896)[-1], 127)
        for batch, sizes in tune.BUCKETS.items():
            for size in sizes:
                grid = tune.padding_grid(batch, size)
                self.assertEqual(grid[0], 0)
                self.assertEqual(grid, sorted(set(grid)))
                for pad in grid:
                    self.assertEqual(next(s for s in sizes if s >= size-pad), size)
                    self.assertLessEqual(pad + 64, tune.MAX_LEN)

    def test_stop_at_first_unstable_point(self):
        samples = {"100": [WIN]*12, "50": [LOSS]*12, "0": [WIN]*12, "9": [WIN]*12}
        self.assertEqual(tune.padding_limit(samples), 9)
        samples["9"] = [LOSS]*12
        self.assertEqual(tune.padding_limit(samples), 0)
        samples["0"] = [LOSS]*12
        self.assertIsNone(tune.padding_limit(samples))

    def test_both_orders_and_win_rate(self):
        self.assertTrue(tune.point_stats([WIN]*8 + [LOSS]*4)["stable"])
        self.assertFalse(tune.point_stats([WIN]*7 + [LOSS]*5)["stable"])
        biased = [WIN, LOSS]*4 + [WIN]*4
        self.assertEqual(tune.point_stats(biased)["wins"], 8)
        self.assertFalse(tune.point_stats(biased)["stable"])
        self.assertFalse(tune.point_stats([[5, 5]]*12)["stable"])

    def test_integer_limits_override_ratio_and_preserve_guards(self):
        def pick(*counts):
            return choose_bucket((256, 512, 768, 896, 1024), plan(*counts), 0.2,
                                 padding_limits={256: None, 512: 0, 768: 200, 896: 96})

        self.assertIsNone(pick(64, 64, 128))       # 禁用精确命中
        self.assertIsNone(pick(128, 128, 255))
        self.assertEqual(pick(128, 128, 256), 512)
        self.assertEqual(pick(200, 200, 168), 768)  # 可超过 V13 的 20%
        self.assertEqual(pick(200, 300, 300), 896)
        self.assertIsNone(pick(200, 300, 299))
        self.assertIsNone(pick(100, 250, 450))     # 末条装不下
        self.assertIsNone(pick(300, 300, 424))     # 无记录也回退

    def test_cache_restart_partial_repair_and_refresh(self):
        llm = Mock()
        llm.model_runner.config.model = "/mock/Qwen"
        calls = []

        def fake_calibrate(llm, graphs, shapes, rounds):
            calls.append(shapes)
            results = {}
            for shape in shapes:
                b, size, length = shape
                samples = {str(p): [WIN] * rounds for p in tune.padding_grid(b, size)}
                results[shape] = dict(max_padding=tune.padding_limit(samples), samples=samples)
            return results

        with tempfile.TemporaryDirectory() as folder, patch.object(tune, "DynamicHeadGraph"), \
                patch.object(tune, "profile", return_value={"gpu": "mock"}), \
                patch.object(tune, "calibrate", side_effect=fake_calibrate):
            root = Path(folder)
            first = tune.AdaptivePrefill(llm, root)
            self.assertEqual(len(first.measured), 8)
            old = first.path.read_bytes()
            cached = tune.AdaptivePrefill(llm, root)
            self.assertFalse(cached.measured)
            self.assertEqual(cached.entries, first.entries)
            self.assertEqual(len(calls), 1)
            self.assertEqual(first.path.read_bytes(), old)

            for bad in (dict(max_padding=7), dict(max_padding=True), dict(samples={})):
                data = json.loads(old)
                data["results"]["3,896,512"].update(bad)
                first.path.write_text(json.dumps(data))
                repaired = tune.AdaptivePrefill(llm, root)
                self.assertEqual(repaired.measured, {(3, 896, 512)})
                self.assertEqual(repaired.entries, first.entries)
            self.assertEqual(tune.AdaptivePrefill(llm, root, refresh=True).measured, first.measured)

    def test_bad_measurements(self):
        shape = (3, 256, 512)
        samples = {str(round(256 * p / 100)): [WIN] * 4 for p in tune.GRID[3]}
        entry = dict(max_padding=128, samples=samples)
        self.assertTrue(tune.valid_result(shape, entry, rounds=4))
        for pair in ([0, 1], [float("nan"), 1], [True, 2], [1], [1, float("inf")]):
            samples["0"] = [pair] * 4
            self.assertFalse(tune.valid_result(shape, entry, rounds=4))
