"""本地引擎对照的计时与输出校验，无需安装官方 vLLM。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from experiments.w8a8_dispatch.bench_vllm import MODES, V30_SCENARIOS, compare, run_batch, save


class TestEngineComparison(unittest.TestCase):
    def test_progress_uses_observed_tokens_including_out_of_order_finish(self):
        client = Mock()
        client.step.side_effect = [
            [(0, [3], False)], [(1, [7], True), (0, [4], False)], [(0, [8], True)],
        ]
        a, b = run_batch(client, [[1], [2]], [3, 1], dict(after_tokens=[0, 1]))
        self.assertEqual(b["arrival_ms"], a["token_times"][0])
        self.assertEqual(b["finish_ms"], a["token_times"][1])
        self.assertEqual(len(a["itl"]), 2)
        self.assertIsNone(b["tpot"])

    def test_invalid_token_counts_fail(self):
        for ids in ([1], [1, 2]):
            client = Mock()
            client.step.return_value = [(0, ids, True)]
            with self.assertRaises(AssertionError):
                run_batch(client, [[3]], [2], {})

    def test_unreachable_progress_fails(self):
        with self.assertRaises(ValueError):
            run_batch(Mock(), [[1], [2]], [1, 1], dict(after_tokens=[0, 1]))

    def test_before_and_official_int8_require_matching_work(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for folder in (*MODES, "vllm-w8a8", "before/w8a8"):
                path = out/folder
                path.mkdir(parents=True)
                rows = [dict(mode=path.name, scenario=s, run=1, requests=1, input_tokens=2,
                             output_tokens=3, duration_ms=2, tok_s=1500, ttft_p50=1,
                             ttft_p95=1, itl_p95=0.5, e2e_p95=2) for s in V30_SCENARIOS]
                save(path/"rounds.csv", rows)
            compare(out, with_int8=True, before=True)
            with (out/"totals.csv").open() as stream:
                totals = {r["mode"]: float(r["tok_s"]) for r in csv.DictReader(stream)}
            self.assertEqual(totals, dict.fromkeys((*MODES, "vllm-w8a8", "w8a8-before"), 1500))
            with self.assertRaisesRegex(ValueError, "至少需要两轮"):
                compare(out, skip_first=True)
            for folder in MODES:
                path = out/folder/"rounds.csv"
                with path.open() as stream:
                    first = list(csv.DictReader(stream))
                save(path, first+[dict(r, run=2, duration_ms=1, tok_s=3000) for r in first])
            compare(out, skip_first=True)
            with (out/"steady"/"rounds.csv").open() as stream:
                self.assertEqual({r["run"] for r in csv.DictReader(stream)}, {"2"})
            for folder in MODES:
                save(out/folder/"rounds.csv", [dict(r, mode=folder) for r in rows])
            rows[0]["input_tokens"] += 1
            save(out/"before"/"w8a8"/"rounds.csv", rows)
            with self.assertRaisesRegex(ValueError, "各组的输入和输出量不一致"):
                compare(out, with_int8=True, before=True)
