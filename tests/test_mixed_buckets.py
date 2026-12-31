"""V29 混合图补齐的边界、历史隔离和真实分页 KV 写入。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine.graph_history import History
from nanovllm.engine.graph_kernels import MixedGraph
from nanovllm.engine.graph_policy import Shape, mixed_shape
from nanovllm.engine.scheduler import StepItem, StepPlan
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import get_context, reset_context, set_context


def config():
    return SimpleNamespace(tensor_parallel_size=1, kv_cache_dtype="auto", max_num_seqs=32,
                           max_num_batched_tokens=4096, max_model_len=512, kvcache_block_size=256,
                           num_kvcache_blocks=64, mixed_graph_bucket_size=32, graph_mixed=True,
                           decode_first=True, hf_config=SimpleNamespace(dtype=torch.bfloat16),
                           linear_backend="auto")


def plan(n, batch=32):
    return StepPlan(tuple(StepItem(i, 5, 1, True, True) for i in range(batch-1))
                    + (StepItem(batch-1, 0, n-batch+1, False, True),))


class MixedBucketTest(unittest.TestCase):
    def test_width_ratio_and_token_limit(self):
        cfg = config()
        for n in (80, 91, 95, 96):
            self.assertEqual(mixed_shape(plan(n), cfg), Shape("mixed", 32, 96))
        self.assertEqual(mixed_shape(plan(76), cfg).tokens, 76)
        self.assertEqual(mixed_shape(plan(95, 31), cfg), Shape("mixed", 31, 96))
        cfg.max_num_batched_tokens = 95
        self.assertEqual(mixed_shape(plan(94), cfg).tokens, 94)
        self.assertIsNone(mixed_shape(plan(96), cfg))
        cfg.mixed_graph_bucket_size = 1
        self.assertEqual(mixed_shape(plan(84), cfg).tokens, 84)

    def test_history_isolated_by_bucket_width(self):
        cfg = config()
        with TemporaryDirectory() as tmp, patch("torch.cuda.get_device_properties",
                return_value=SimpleNamespace(name="test", major=8, minor=9)):
            cfg.model = cfg.graph_history_dir = tmp
            (Path(tmp)/"config.json").write_text("{}")
            paths = set()
            for size in (1, 16, 32):
                cfg.mixed_graph_bucket_size = size
                paths.add(History(cfg).path)
            self.assertEqual(len(paths), 3)

    def test_dummy_row_not_visible_to_real_requests(self):
        self.addCleanup(reset_context)
        g = MixedGraph.__new__(MixedGraph)
        g.bucket_width, g.max_k, g.max_q, g.replays = 32, 512, 95, 0
        g.model, g.graph, g.original = Mock(), Mock(), Mock()
        g.model.compute_logits.side_effect = lambda hidden: hidden.shape[0]
        g.ids = torch.ones(96, dtype=torch.long)
        g.pos = torch.ones_like(g.ids)
        g.slots = torch.ones(96, dtype=torch.int32)
        g.cu_q = torch.tensor([0, 48, 96, 96], dtype=torch.int32)
        g.cu_k = g.cu_q.clone()
        g.pages = torch.zeros((3, 2), dtype=torch.int32)
        g.hidden = torch.ones((96, 2))
        for n in (96, 80, 95, 96):
            q = torch.tensor([0, 1, n], dtype=torch.int32)
            k = torch.tensor([0, 257, 256+n], dtype=torch.int32)
            pages = torch.tensor([[2, 1], [3, -1]], dtype=torch.int32)
            slots = torch.arange(n, dtype=torch.int32)
            set_context(True, q, k, n-1, 257, slots, block_tables=pages)
            ids = torch.arange(n)
            self.assertEqual(g(ids, ids, True), n)
            self.assertEqual(g.cu_q.tolist(), [0, 1, n, 96])
            self.assertEqual(g.cu_k.tolist(), [0, 257, 256+n, 352])
            self.assertEqual(g.slots[n:].tolist(), [-1]*(96-n))
            self.assertEqual(g.pages[-1].tolist(), [0, 0])
            self.assertEqual(get_context().cu_seqlens_k.tolist(), [0, 257, 256+n])
            self.assertEqual(get_context().cu_seqlens_q.tolist(), [0, 1, n])
        for n in (76, 97):
            self.assertIs(g(torch.arange(n), torch.arange(n), True), g.original.return_value)
        self.assertEqual(g.replays, 4)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    @torch.inference_mode()
    def test_real_flash_attention_and_all_kv_pages_match_eager(self):
        self.addCleanup(reset_context)
        attn = Attention(2, 128, 128**-.5, 1)
        rng = torch.Generator(device="cuda").manual_seed(29)
        opts = dict(generator=rng, dtype=torch.bfloat16, device="cuda")
        cache = torch.randn(2, 4, 256, 1, 128, **opts)
        attn.k_cache, attn.v_cache = cache.unbind()
        q = torch.randn(128, 2, 128, **opts)
        k = torch.randn(128, 1, 128, **opts)
        v = torch.randn(128, 1, 128, **opts)

        class Model:
            def __call__(self, ids, pos):
                return attn(q[ids], k[ids], v[ids])

            def compute_logits(self, hidden):
                return hidden

        reference = cache.clone()
        runner = SimpleNamespace(config=config(), block_size=256, model=Model(),
                                 run_model=Mock(side_effect=AssertionError("意外回退")))
        graph = MixedGraph(runner, 2, 96)
        self.assertTrue(torch.equal(reference, cache))

        def cuda_i32(values):
            return torch.tensor(values, dtype=torch.int32, device="cuda")

        for n, start in ((96, 256), (80, 17), (87, 256), (96, 71)):
            ids = torch.arange(n, device="cuda", dtype=torch.long)
            pos = torch.cat((torch.tensor([start], device="cuda"), ids[:-1]))
            pages = [[2, 1], [3, -1]] if start == 256 else [[2], [3]]
            slot = 256 if start == 256 else 512+start
            set_context(True, cuda_i32([0, 1, n]), cuda_i32([0, start+1, start+n]),
                        n-1, max(n-1, start+1), cuda_i32([slot, *range(768, 768+n-1)]),
                        block_tables=cuda_i32(pages))
            cache.copy_(reference)
            expected = runner.model(ids, pos)
            expected_cache = cache.clone()
            cache.copy_(reference)
            actual = graph(ids, pos, True)
            self.assertTrue(torch.equal(expected_cache, cache))
            torch.testing.assert_close(actual, expected)
        self.assertEqual(graph.replays, 4)
