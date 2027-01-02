"""无需 GPU，检查微批计时、有效候选计数和基线比对。"""

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

from bench_speculative import StageTimer, acceptance, measure, trial


class SpeculativeProfileTest(unittest.TestCase):
    def test_elapsed_times_merge_microbatches_and_skip_gaps(self):
        timer = StageTimer()
        for name, timestamp in [("start", 0), ("prepare", 1), ("draft_first", 4),
                                ("draft_next", 6), ("draft_next", 8), ("target", 12), ("verify", 13),
                                ("start", 100), ("prepare", 101), ("draft_first", 103),
                                ("target", 105), ("verify", 107)]:
            event = Mock(timestamp=timestamp)
            event.elapsed_time.side_effect = lambda other, t=timestamp: other.timestamp - t
            timer.events.append((name, event))
        self.assertEqual(timer.totals_ms(), dict(prepare=2, draft_first=5, draft_next=4, target=6, verify=3))
        timer.events[-1][1].synchronize.assert_called_once()
        for _, event in timer.events[:-1]:
            event.synchronize.assert_not_called()

    def test_acceptance_uses_actual_candidates_and_one_bonus_per_row(self):
        # 两个请求在同一轮分别接受 0、2 个候选，各自还会拿到一个输出。
        stats = Counter(speculative_steps=1, speculative_rows=2, speculative_outputs=4, draft_tokens=6)
        self.assertEqual(acceptance(stats), dict(acceptance=2 / 6, tokens_per_row=2))
        self.assertEqual(acceptance(Counter()), dict(acceptance=None, tokens_per_row=None))

    @patch("bench_speculative.run_requests")
    def test_rejects_different_greedy_output(self, run):
        run.return_value = {"requests": [{"token_ids": [1, 2, 3]}]}
        with self.assertRaisesRegex(RuntimeError, "贪心输出"):
            llm = SimpleNamespace(scheduler_stats={}, model_runner=SimpleNamespace(draft_graph_replays=0))
            trial(llm, [[1]], SimpleNamespace(max_tokens=3), [[1, 2, 0]])

    @patch("torch.cuda.synchronize")
    @patch("bench_speculative.trial")
    def test_separate_warmup_timing_and_trace(self, run, _):
        stats = Counter(speculative_steps=2, speculative_rows=2, draft_tokens=4, speculative_outputs=5)
        def result(ms):
            return [[3] * 6], dict(prefill_ms=1, decode_ms=ms-1, total_ms=ms, stats=stats)

        run.side_effect = [result(90), result(11), result(9), result(10), result(65)]
        runner = SimpleNamespace(speculative_mark=None)
        with patch.object(StageTimer, "totals_ms", return_value=dict(draft_first=4, draft_next=2, target=4)):
            _, output = measure(SimpleNamespace(model_runner=runner), [[1]], SimpleNamespace(max_tokens=6),
                                None, warmup=1, repeats=3)
        summary = output["summary"]
        self.assertEqual((summary["total_ms"], summary["tok_s"]), (10, 600))
        self.assertEqual(summary["stage_ms_per_step"]["target"], 2)
        self.assertAlmostEqual(summary["draft_share"], 0.6)
        self.assertIsNone(runner.speculative_mark)


if __name__ == "__main__":
    unittest.main()
