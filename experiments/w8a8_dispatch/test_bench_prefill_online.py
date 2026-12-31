"""V21 输入、延迟统计、输出核对与图重放计数，全部使用 CPU。"""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bench_online import calculate_metrics, summarize
from experiments.w8a8_dispatch import bench_prefill_online as bench


class TinyTokenizer:
    def encode(self, text, add_special_tokens):
        return list(text.encode())


def report(arrival, first, end, tokens, decode=0):
    row = dict(arrival_ms=arrival, finish_ms=end, token_times=[first, end], token_ids=tokens,
               input_tokens=64, max_tokens=2, **calculate_metrics(arrival, [first, end]))
    return dict(requests=[row], summary=summarize([row]),
                steps=[dict(prefill_tokens=64, decode_tokens=decode, preemptions=0)])


class TestOnlinePrefill(unittest.TestCase):
    def test_online_arrivals_are_shared_and_prompts_unique(self):
        batches = bench.workload(TinyTokenizer(), "online")
        self.assertEqual(len(batches), 1)
        prompts, params, ms = batches[0]
        self.assertEqual(len(prompts), 141)
        self.assertEqual(len(set(map(tuple, prompts))), len(prompts))
        self.assertEqual(ms, sorted(ms))
        self.assertEqual((min(ms), max(ms)), (0, 660))
        self.assertEqual({p.max_tokens for p in params}, {8, 16, 24})
        self.assertTrue(all(p.temperature == 0 and p.ignore_eos for p in params))
        self.assertTrue(all(len(x) + p.max_tokens <= bench.CONFIG["max_model_len"]
                            for x, p in zip(prompts, params, strict=True)))

    def test_closed_batches_preserve_shapes(self):
        for scenario, trace in [("churn", bench.TRACE), ("hot", "CB"*6)]:
            batches = bench.workload(TinyTokenizer(), scenario)
            for (prompts, _, arrivals), label in zip(batches, trace, strict=True):
                self.assertEqual(tuple(map(len, prompts)), bench.BATCHES[label])
                self.assertEqual(set(arrivals), {0})

    def test_separate_clocks_add_durations_and_pool_request_latencies(self):
        rows = [report(0, 20, 50, [1, 2]), report(0, 60, 150, [3, 4], decode=2)]
        metrics = bench.metrics(rows)
        self.assertEqual(metrics["tok_s"], 20)
        self.assertEqual(metrics["ttft_p50"], 40)
        self.assertEqual(metrics["ttft_p95"], 58)
        self.assertEqual(metrics["duration_ms"], 200)
        self.assertEqual((metrics["prefill_steps"], metrics["mixed_steps"]), (1, 1))

    def test_incomplete_or_changed_tokens(self):
        ref = report(0, 1, 2, [7, 8])
        changed = report(0, 2, 3, [7, 9])
        self.assertEqual(bench.mismatches([ref, ref], [ref, changed]), [1])
        with self.assertRaises(ValueError):
            bench.mismatches([ref], [])
        with self.assertRaises(AssertionError):
            bench.metrics([report(0, 1, 2, [7])])

    def test_arrivals_use_actual_enqueue_time_and_stable_order(self):
        data = dict(requests=[dict(arrival_ms=a, enqueued_ms=e)
                              for a, e in [(4, 12), (0, 0.2), (4, 13), (2, 11)]],
                    steps=[dict(start_ms=s) for s in [1, 13, 25]])
        # 请求在第一次 step 执行期间到达，实际要等到第二步才能进入模型。
        self.assertEqual(bench.arrivals_by_step(data), [[1], [3, 0, 2], []])
        data["requests"][2]["enqueued_ms"] = 30
        with self.assertRaises(AssertionError):
            bench.arrivals_by_step(data)

    def test_fixed_schedule_checks_tokens_and_rejects_different_work(self):
        seq = SimpleNamespace(completion_token_ids=[9], num_completion_tokens=1)
        llm = Mock()
        llm.add_request.return_value = seq
        llm.step.return_value = ([], 10, 0)
        llm.is_finished.return_value = True
        data = dict(requests=[dict(arrival_ms=0, enqueued_ms=1, token_times=[11], token_ids=[7])],
                    steps=[dict(start_ms=2, end_ms=11, prefill_tokens=10, decode_tokens=0, step=1)])
        inputs = ([[1]*10], [None], [0])
        with patch.object(bench, "Scheduler"):
            self.assertEqual(bench.replay_eager(llm, inputs, data), {0: [9]})
            llm.step.return_value = ([], 9, 1)
            with self.assertRaises(AssertionError):
                bench.replay_eager(llm, inputs, data)
            llm.step.return_value = ([], 10, 0)
            seq.num_completion_tokens = 0
            with self.assertRaises(AssertionError):
                bench.replay_eager(llm, inputs, data)

    def test_measured_replay_excludes_fallback_and_survives_eviction(self):
        class Fake:
            def __init__(self):
                self.replays = 0

            def __call__(self, execute):
                if execute:
                    self.replays += 1

        stats = Counter()
        with patch.object(bench.graph_cache, "DynamicHeadGraph", Fake):
            cls = bench.observed_graph(stats)
        graph = cls()
        graph(False)
        graph(True)
        graph(True)
        del graph
        graph = cls()
        graph(True)
        self.assertEqual((stats["captures"], stats["first"], stats["reuse"]), (2, 2, 1))
        stats.clear()
        graph(True)
        self.assertEqual(stats, {"reuse": 1})

    def test_median_does_not_hide_failed_comparisons(self):
        rows = [dict(mode=m, scenario=s, round=i, mismatches=int(i == 1), fixed_mismatches=0, ttft_p50=ttft)
                for s in bench.SCENARIOS for m in bench.MODES for i, ttft in enumerate([15, 30, 120])]
        for r in bench.aggregate(rows):
            self.assertEqual(r["mismatches"], 1)
            self.assertEqual(r["fixed_mismatches"], 0)
            self.assertEqual(r["ttft_p50"], 30)
