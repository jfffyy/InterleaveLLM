"""V26 使用真实调度器和固定采样结果验证到达门槛与对照口径。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from bench_online import run_requests
from experiments.w8a8_dispatch.bench_graph_engine import StepAdapter, save, summarize_runs, workload
from nanovllm import LLM, SamplingParams
from nanovllm.engine.scheduler import Scheduler


class TestGraphEngineBench(unittest.TestCase):
    def setUp(self):
        self.llm = LLM.__new__(LLM)
        self.llm.decode_first = True
        self.llm.scheduler = Scheduler(SimpleNamespace(
            max_num_seqs=32, max_num_batched_tokens=4096, kvcache_block_size=256, eos=0,
            enable_kv_reservation=False, prefix_sharing="defer", num_kvcache_blocks=64))
        self.llm.model_runner = Mock()
        self.llm.model_runner.call.side_effect = lambda method, seqs, plan: [1]*len(seqs)

    def test_progress_workload_and_release_timestamps(self):
        prompts, limits, timing = workload("stream", 7)
        params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in limits]
        report = run_requests(StepAdapter(self.llm), prompts, params, **timing)
        rows = report["requests"]
        self.assertEqual([r["arrival_ms"] for r in rows[31:]], rows[0]["token_times"][:40])
        self.assertEqual(len(report["steps"]), 41)
        self.assertTrue(all((s["prefill_tokens"], s["decode_tokens"]) == (64, 31)
                            for s in report["steps"][1:]))

    def test_progress_rejects_unreachable_or_disordered_thresholds(self):
        for bad in ([1, 1, 2], [0, 2, 1], [0, 1, 3], [0, -1, 1], [0, True, 1], [0, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_requests(self.llm, [[1]]*3, SamplingParams(max_tokens=3), after_tokens=bad)
        with self.assertRaises(ValueError):
            run_requests(self.llm, [[1]], SamplingParams(max_tokens=3), [0], after_tokens=[0])

    def test_jitter_covers_exact_bucket_and_variable_padding(self):
        prompts, limits, timing = workload("jitter", 7)
        params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in limits]
        report = run_requests(StepAdapter(self.llm), prompts, params, **timing)
        batches = report["steps"][1:]
        self.assertTrue(all(s["decode_tokens"] == 31 for s in batches))
        tokens = [s["prefill_tokens"]+s["decode_tokens"] for s in batches]
        self.assertEqual(set(tokens), set(range(80, 97, 2)))
        self.assertEqual((tokens.count(96), sum(96-n for n in tokens)), (4, 340))

    def test_early_eos_cannot_wait_forever(self):
        self.llm.model_runner.call.side_effect = lambda *args: [0]
        with self.assertRaisesRegex(RuntimeError, "提前结束"):
            run_requests(self.llm, [[1], [2]], SamplingParams(max_tokens=4), after_tokens=[0, 2])

    def test_original_signed_work(self):
        engine = StepAdapter(Mock())
        engine.llm.step.side_effect = [([], 8), ([], -5)]
        self.assertEqual(engine.step(), ([], 8, 0))
        self.assertEqual(engine.step(), ([], 0, 5))

    def test_startup_contains_preload_once_and_comparison_rejects_changed_work(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for mode in ("w8a8", "benefit"):
                (folder / mode).mkdir()
                info = dict(mode=mode, startup_ms=600, blocks=64, startup_graphs=dict(preload_ms=300))
                (folder / mode / "engine.json").write_text(json.dumps(info))
                rows = [dict(mode=mode, scenario=k, run=1, requests=1, input_tokens=8, output_tokens=20,
                             duration_ms=100, peak_reserved_mib=800, preemptions=0)
                        for k in ("online", "hot", "stream")]
                save(folder / mode / "rounds.csv", rows)
            summarize_runs(folder, ("w8a8", "benefit"))
            with (folder / "totals.csv").open() as f:
                result = next(csv.DictReader(f))
            self.assertEqual(float(result["service_tok_s"]), 200)
            self.assertEqual(float(result["with_preload_tok_s"]), 100)
            self.assertAlmostEqual(float(result["with_startup_tok_s"]), 60/0.9)
            rows[0]["input_tokens"] += 1
            save(folder / "benefit" / "rounds.csv", rows)
            with self.assertRaises(AssertionError):
                summarize_runs(folder, ("w8a8", "benefit"))
