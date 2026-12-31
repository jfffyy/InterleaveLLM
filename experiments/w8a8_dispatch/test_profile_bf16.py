"""BF16 分析报告的计时、内核归类与工作量校验，不需要 GPU。"""
import unittest

from experiments.w8a8_dispatch.profile_bf16 import inputs, kernel_times, metrics


class TestBF16Profile(unittest.TestCase):
    def test_same_long_requests(self):
        pure, limits, _ = inputs("decode", 26)
        fixed, fixed_limits, _ = inputs("stream", 26)
        jitter, _, _ = inputs("jitter", 26)
        self.assertEqual((pure, limits), (fixed[:31], fixed_limits[:31]))
        self.assertEqual(pure, jitter[:31])
        self.assertEqual([len(p) for p in jitter[31:40]], list(range(49, 66, 2)))

    def test_short_wait_is_separate_from_steady_output_and_total_time(self):
        times = [0, 20] + list(range(40, 77)) + [90, 100]
        long = dict(token_times=times, max_tokens=41, finish_ms=100, ttft=0)
        short = dict(token_times=[150], max_tokens=1, finish_ms=150, ttft=50)
        self.assertIsNone(metrics([long])["short_p95_ms"])
        stats = metrics([long, short])
        self.assertEqual(stats["step_ms"], 1)
        self.assertEqual(stats["tok_s"], 280)
        self.assertEqual(stats["short_p95_ms"], 50)

    def test_projection_order_and_overlapping_copies(self):
        events = [dict(cat="kernel", ph="X", name=name, ts=i*100, dur=10*(i+1))
                  for i, name in enumerate(("gemm", "flash_fwd", "gemm", "gemm", "gemm", "gemm"))]
        events.append(dict(cat="gpu_memcpy", ph="X", name="copy", ts=305, dur=20))
        stats = kernel_times(reversed(events), 1, 1)
        self.assertEqual(stats["gate_up_ms"], 0.04)
        self.assertEqual(stats["attention_ms"], 0.02)
        self.assertEqual(stats["active_ms"], 0.21)
        self.assertEqual(stats["gap_ms"], 0.35)
        for broken in ([], events[:-2], events[1:]):
            with self.assertRaises(ValueError):
                kernel_times(broken, 1, 1)
