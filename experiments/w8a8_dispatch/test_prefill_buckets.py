"""只用 CPU 张量验证选图与回退，真实图重放由 profile_prefill.py 校验。"""
import unittest
from unittest.mock import Mock, patch

import torch

from experiments.w8a8_dispatch import profile_prefill as bench
from nanovllm.utils.context import Context


def context(batch, length):
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cpu") * length
    return Context(is_prefill=True, cu_seqlens_q=cu, cu_seqlens_k=cu.clone(),
                   max_seqlen_q=length, max_seqlen_k=length,
                   sample_token_indices=cu[1:].long() - 1)


class PrefillBucketsTest(unittest.TestCase):
    def test_same_total_different_graphs(self):
        for batch, length in ((32, 64), (16, 128)):
            ctx = context(batch, length)
            self.assertEqual(bench.prefill_key(ctx, 2048, True), (batch, length))

    def test_uneven_lengths_same_batch_same_total(self):
        ctx = context(32, 64)
        ctx.cu_seqlens_q[1::2] -= 1  # 63 和 65 交替
        ctx.cu_seqlens_k.copy_(ctx.cu_seqlens_q)
        ctx.sample_token_indices = ctx.cu_seqlens_q[1:].long() - 1
        ctx.max_seqlen_q = ctx.max_seqlen_k = 65
        self.assertIsNone(bench.prefill_key(ctx, 2048, True))

    def test_cached_or_partial_prefill(self):
        for field, value in (("block_tables", object()), ("int8_pages", object()),
                             ("max_seqlen_k", 128), ("sample_token_indices", None),
                             ("sample_token_indices", torch.arange(31))):
            with self.subTest(field=field):
                ctx = context(32, 64)
                setattr(ctx, field, value)
                self.assertIsNone(bench.prefill_key(ctx, 2048, True))
        self.assertIsNone(bench.prefill_key(context(32, 64), 2048, False))

    def test_unknown_shape_and_decode_keep_original_path(self):
        runner, graph = Mock(), Mock()
        route = bench.PrefillBuckets(runner, {(32, 64): graph})
        ids = torch.arange(2048)
        with patch.object(bench, "get_context", return_value=context(16, 128)):
            self.assertIs(route(ids, ids, True), runner.run_model.return_value)
            self.assertIs(route(ids, ids, False), runner.run_model.return_value)
        graph.replay.assert_not_called()
        self.assertEqual(route.paths, {None: 1})
        self.assertEqual(runner.run_model.call_count, 2)

    def test_shared_pool_reuses_output_and_allows_repeated_buckets(self):
        runner, a, b = Mock(), Mock(), Mock()
        graphs = {(32, 64): a, (16, 128): b}
        ids = torch.arange(2048)
        with (patch.object(torch.cuda, "current_stream", return_value=1) as stream,
              patch.object(bench, "get_context") as current):
            route = bench.PrefillBuckets(runner, graphs, share_pool=True)

            def run(batch, length):
                current.return_value = context(batch, length)
                return route(ids, ids, True)

            # 先捕获 A 也可以先运行 B。同一桶返回同一块可复用的输出。
            self.assertIs(run(16, 128), b.replay.return_value)
            for key in bench.replay_keys(graphs, "AAABAB"):
                self.assertIs(run(*key), graphs[key].replay.return_value)
            self.assertEqual(route.paths, {(32, 64): 4, (16, 128): 3})
            runner.run_model.assert_not_called()

            # 换流时仍然回退，回到原流后能继续重放。
            stream.return_value = 2
            self.assertIs(run(32, 64), runner.run_model.return_value)
            stream.return_value = 1
            self.assertIs(run(32, 64), a.replay.return_value)
            self.assertEqual(route.paths, {None: 1, (32, 64): 5, (16, 128): 3})

    def test_replay_order_is_independent_of_capture_order(self):
        a, b = bench.BUCKETS
        graphs = {b: Mock(), a: Mock()}
        self.assertEqual(bench.replay_keys(graphs, None), (b, a))
        self.assertEqual(bench.replay_keys(graphs, "AAABAB"), (a, a, a, b, a, b))

    def test_private_pools_do_not_require_order(self):
        runner, a, b = Mock(), Mock(), Mock()
        route = bench.PrefillBuckets(runner, {(32, 64): a, (16, 128): b})
        ids = torch.arange(2048)
        with patch.object(bench, "get_context", return_value=context(16, 128)):
            for _ in range(2):
                self.assertIs(route(ids, ids, True), b.replay.return_value)
        a.replay.assert_not_called()
        runner.run_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
