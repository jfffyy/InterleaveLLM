import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from bench_kv_profile import kernel_group, kernel_rows, measure_steps, phase, phase_summary


class TestKVProfile(unittest.TestCase):
    def test_phases_and_kernel_names(self):
        self.assertEqual([phase(2, 0), phase(2, 1), phase(0, 1)], ["prefill", "mixed", "decode"])
        with self.assertRaises(ValueError):
            phase(0, 0)
        for name, group in [("void flash::flash_fwd", "flash_attn"), ("some_GEMM", "matmul"),
                            ("_store", "kv_write"), ("store_kvcache_kernel", "kv_write"),
                            ("_unpack", "kv_unpack"), ("split_kv", "split_kv"), ("other", "other")]:
            self.assertEqual(kernel_group(name), group)

    def test_trace_boundaries(self):
        def event(name, start, duration, cat="kernel"):
            return dict(name=name, ph="X", cat=cat, ts=start, dur=duration)

        events = [event("nano_step_0", 10, 10, "user_annotation"),
                  event("nano_step_1", 20, 10, "user_annotation"),
                  event("_unpack", 13, 2), event("_unpack", 10, 1), event("skip", 9, 1),
                  event("merge_kv", 20, 5), event("skip", 30, 1)]
        rows = list(kernel_rows(events, [(4, 1), (0, 1)]))
        self.assertEqual([(r["phase"], r["group"], r["calls"], r["gpu_us"]) for r in rows],
                         [("mixed", "kv_unpack", 2, 3), ("decode", "merge_kv", 1, 5)])
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            list(kernel_rows([], [(1, 0)]))

    def test_summary_uses_round_totals(self):
        steps = []
        for trial, pair in enumerate([(1, 9), (9, 1), (1, 1)]):
            for name, ms in zip(("prefill", "mixed", "decode", "decode"), (2, 3, *pair)):
                steps.append(dict(trial=trial, phase=name, step_ms=ms, prepare_us=100))
        kernels = [dict(step=i, phase=name, group=group, gpu_us=250)
                   for i, name, group in [(0, "prefill", "matmul"), (1, "mixed", "kv_unpack"),
                                          (2, "decode", "split_kv"), (2, "decode", "merge_kv"),
                                          (3, "decode", "split_kv"), (3, "decode", "kv_write")]]
        decode = phase_summary(steps, kernels)[2]
        self.assertEqual(decode["wall_median_ms"], 10)
        self.assertEqual(decode["prepare_host_median_ms"], 0.2)
        self.assertEqual(decode["attention_ms"], 0.75)
        self.assertEqual(decode["kernel_sum_ms"], 1)
        self.assertNotIn("attention_ms", phase_summary(steps)[2])
        with self.assertRaises(ValueError):
            phase_summary(steps, kernels[:-2])
        with self.assertRaises(ValueError):
            phase_summary(steps[:-1])

    def test_prepare_restored_on_failure(self):
        prepare = Mock(side_effect=RuntimeError("stop"))
        batch = SimpleNamespace(prepare=prepare)
        llm = SimpleNamespace(model_runner=SimpleNamespace(int8_batch=batch),
                              is_finished=lambda: False, step=lambda: batch.prepare())
        with self.assertRaisesRegex(RuntimeError, "stop"):
            measure_steps(llm, [], None, 0)
        self.assertIs(batch.prepare, prepare)
