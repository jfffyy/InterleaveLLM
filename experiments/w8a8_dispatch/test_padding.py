"""在 CPU 上测试 StepPlan 选桶边界和计时统计。"""
import unittest
from dataclasses import replace
from unittest.mock import Mock

from experiments.w8a8_dispatch.profile_padding import (
    LARGE_BATCH, LARGE_SIZES, PaddedPrefill, SIZES, choose_bucket, summarize, sweep_counts,
)
from nanovllm.engine.scheduler import StepItem, StepPlan


def plan(*counts):
    return StepPlan(tuple(StepItem(i, 0, count, False, True) for i, count in enumerate(counts)))


class TestPadding(unittest.TestCase):
    def test_smallest_fit(self):
        self.assertEqual(choose_bucket(SIZES, plan(200, 300, 300), 0.2), 896)
        self.assertEqual(choose_bucket(SIZES, plan(200, 300, 268), 0), 768)
        self.assertIsNone(choose_bucket(SIZES, plan(300, 300, 425), 1))
        self.assertIsNone(choose_bucket((), plan(200, 300, 300), 1))

    def test_padding_relative_to_bucket_and_inclusive(self):
        self.assertEqual(choose_bucket((512,), plan(128, 128, 192), 0.125), 512)
        self.assertIsNone(choose_bucket((512,), plan(128, 128, 191), 0.125))
        self.assertIsNone(choose_bucket(SIZES, plan(200, 200, 113), 0.2))
        self.assertEqual(choose_bucket(SIZES, plan(200, 200, 113), 0.5), 768)

    def test_actual_last_length_and_maximum_are_separate(self):
        self.assertEqual(choose_bucket((896,), plan(512, 128, 160), 0.2), 896)
        self.assertEqual(choose_bucket((896,), plan(192, 192, 416), 0.2), 896)
        self.assertIsNone(choose_bucket((896,), plan(191, 192, 417), 0.2))
        self.assertIsNone(choose_bucket(SIZES, plan(513, 100, 100), 0.2))
        self.assertIsNone(choose_bucket(SIZES, plan(100, 250, 450), 1))

    def test_invalid_or_cached_plans_and_mixed_decode_fall_back(self):
        base = plan(200, 300, 300)
        for changes in (dict(start=1), dict(is_decode=True), dict(count=0)):
            item = replace(base.items[0], **changes)
            self.assertIsNone(choose_bucket(SIZES, StepPlan((item, *base.items[1:])), 1))
        self.assertIsNone(choose_bucket(SIZES, plan(), 1))

    def test_wrong_batch_and_threshold(self):
        runner = Mock()
        route = PaddedPrefill(runner, {512: Mock()})
        seqs, task = [Mock(), Mock()], plan(256, 256)
        route(seqs, task)
        runner.run.assert_called_once_with(seqs, task)
        for ratio in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                PaddedPrefill(runner, {}, ratio)

    def test_paired_median(self):
        rows = [dict(bucket=512, target_pct=0, total=512, ratio=0, eager_ms=e, graph_ms=g, saved_ms=e-g)
                for e, g in [(5, 6), (7, 1), (100, 9)]]
        row, = summarize(rows)
        self.assertEqual(row["graph_wins"], 2)
        self.assertEqual(row["saved_ms"], 6)

    def test_large_sweep_fits_exactly_at_length_limit(self):
        for size in LARGE_SIZES:
            counts = sweep_counts(size - 448, LARGE_BATCH)
            self.assertEqual((len(counts), sum(counts), counts[-1]), (LARGE_BATCH, size-448, 64))
            self.assertEqual(choose_bucket((size,), plan(*counts), 1), size)
            too_long = sweep_counts(size - 449, LARGE_BATCH)
            self.assertIsNone(choose_bucket((size,), plan(*too_long), 1))
