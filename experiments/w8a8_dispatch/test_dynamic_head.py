"""在 CPU 上验证重放路径。真实 GPU 输出由 profile_dynamic_head.py 对照。"""
import unittest
from unittest.mock import Mock, patch

import torch

from nanovllm.engine import graph_kernels as bench
from experiments.w8a8_dispatch.profile_dynamic_head import UNEVEN
from nanovllm.utils.context import Context


class TestDynamicHead(unittest.TestCase):
    def setUp(self):
        # 不捕获 CUDA 图，改用相同形状的 CPU 缓冲区和可计数的 replay。
        with patch.object(bench.DynamicHeadGraph, "__init__", return_value=None):
            self.route = route = bench.DynamicHeadGraph()
        route.graph, route.model, route.original = Mock(), Mock(), Mock()
        route.hidden, route.replays = object(), 0
        self.ids = torch.arange(1024)
        self.pos = torch.cat([torch.arange(n) for n in UNEVEN])
        slots = torch.arange(1024, dtype=torch.int32)
        cu = torch.tensor([0, 100, 300, 600, 1024], dtype=torch.int32)
        self.ctx = Context(True, cu, cu.clone(), 424, 424, slots)
        route.ids, route.pos = torch.zeros_like(self.ids), torch.zeros_like(self.pos)
        # 模拟图捕获后的缓冲区。末尾的桶大小在整个生命周期内保持不变。
        route.cu_q = torch.tensor([0, 256, 512, 768, 1024], dtype=torch.int32)
        route.cu_k = route.cu_q.clone()
        route.slots = torch.zeros_like(slots)
        context = patch.object(bench, "get_context", return_value=self.ctx)
        context.start()
        self.addCleanup(context.stop)

    def test_replay_with_and_without_sampling(self):
        self.ctx.sample_token_indices = torch.tensor([299, 1023])
        out = self.route(self.ids, self.pos, True)
        self.assertIs(out, self.route.model.compute_logits.return_value)
        self.ctx.sample_token_indices = torch.empty(0, dtype=torch.long)
        self.ctx.slot_mapping.add_(1024)
        self.assertIsNone(self.route(self.ids, self.pos, True, False))
        self.assertEqual(self.route.graph.replay.call_count, 2)
        self.route.model.compute_logits.assert_called_once_with(self.route.hidden)
        self.assertTrue(torch.equal(self.route.slots, self.ctx.slot_mapping))
        self.assertTrue(torch.equal(self.route.cu_q, self.ctx.cu_seqlens_q))
        self.assertTrue(torch.equal(self.route.pos, self.pos))
        self.route.original.assert_not_called()

    def test_history_decode_and_unmatched_shapes_fall_back(self):
        for fields in (dict(block_tables=object()), dict(int8_pages=object()), dict(max_seqlen_k=425),
                       dict(max_seqlen_q=513, max_seqlen_k=513), dict(cu_seqlens_q=torch.arange(6)),
                       dict(slot_mapping=None), dict(slot_mapping=torch.arange(1024))):
            with self.subTest(fields=fields.keys()), patch.multiple(self.ctx, **fields):
                self.assertIs(self.route(self.ids, self.pos, True), self.route.original.return_value)
        self.assertIs(self.route(self.ids, self.pos, False), self.route.original.return_value)
        self.assertIs(self.route(self.ids[:-1], self.pos[:-1], True), self.route.original.return_value)
        self.route.graph.replay.assert_not_called()

    def test_padding_updates_only_graph_buffers(self):
        self.route(self.ids, self.pos, True)
        self.ctx.cu_seqlens_q[-1] = self.ctx.cu_seqlens_k[-1] = 900
        self.ctx.max_seqlen_q = self.ctx.max_seqlen_k = 300
        self.ctx.slot_mapping = self.ctx.slot_mapping[:900]
        self.ctx.sample_token_indices = torch.tensor([99, 299, 599, 899])
        self.route(self.ids[:900], self.pos[:900], True, last_len=300)
        self.assertEqual(self.route.graph.replay.call_count, 2)
        for cu in (self.route.cu_q, self.route.cu_k):
            self.assertEqual(cu.tolist(), [0, 100, 300, 600, 1024])
        for cu in (self.ctx.cu_seqlens_q, self.ctx.cu_seqlens_k):
            self.assertEqual(cu.tolist(), [0, 100, 300, 600, 900])
        self.assertEqual(self.ctx.sample_token_indices.tolist(), [99, 299, 599, 899])
        self.assertTrue(torch.equal(self.route.slots[:900], self.ctx.slot_mapping))
        self.assertTrue((self.route.slots[900:] == -1).all())
        self.assertTrue((self.route.ids[900:] == 0).all())
        self.assertTrue((self.route.pos[900:] == 0).all())

    def test_padding_requires_known_last_length_that_fits(self):
        self.ctx.slot_mapping = self.ctx.slot_mapping[:900]
        for last in (None, 389):
            self.route(self.ids[:900], self.pos[:900], True, last_len=last)
        self.route.graph.replay.assert_not_called()
        self.assertEqual(self.route.original.call_count, 2)
