"""用可控的时钟检查 TTFT 的分界点，不需要 GPU。"""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments.w8a8_dispatch import bench_engine


class TrialTimingTest(unittest.TestCase):
    def test_batch_timing(self):
        replays = Counter()
        seqs = []
        now = 0.0

        def add_request(prompt, params):
            nonlocal now
            now += 0.001
            seq = SimpleNamespace(num_completion_tokens=0, completion_token_ids=[])
            seqs.append(seq)
            return seq

        def step():
            nonlocal now
            prefill = not seqs[0].num_completion_tokens
            now += 0.010 if prefill else 0.003
            if not prefill:
                replays[len(seqs)] += 1
            for seq in seqs:
                seq.num_completion_tokens += 1
                seq.completion_token_ids.append(7)
            return [], 192 if prefill else 0, 0

        llm = SimpleNamespace(add_request=add_request, step=step,
                              is_finished=lambda: seqs[0].num_completion_tokens == 3)
        # 输入长度可以不同，首轮校验应使用实际长度之和。
        prompts = [[1] * 64, [2] * 128]
        torch = Mock()
        with (patch.dict("sys.modules", torch=torch),
              patch.object(bench_engine, "perf_counter", lambda: now)):
            row, tokens = bench_engine.trial(llm, prompts, SimpleNamespace(max_tokens=3), replays)

        self.assertAlmostEqual(row["add_request_ms"], 2)
        self.assertAlmostEqual(row["first_step_ms"], 10)
        self.assertAlmostEqual(row["ttft_ms"], 12)
        self.assertAlmostEqual(row["tpot_ms"], 3)
        self.assertAlmostEqual(row["output_tok_s"], 6 / 0.018)
        self.assertEqual(tokens, [[7, 7, 7], [7, 7, 7]])
        self.assertEqual(torch.cuda.synchronize.call_count, 2)


if __name__ == "__main__":
    unittest.main()
