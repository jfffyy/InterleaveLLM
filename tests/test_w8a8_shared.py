"""32×16 直接加载与 V12 共享权重的边界、写回和图回放测试。"""
from contextlib import ExitStack
import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8,
                     "需要支持 INT8 MMA 的 SM80 或更新设备")
class SharedWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.kernels = {
            (variant, mode): stack.enter_context(FusedMMA(mode, variant=variant))
            for variant in ("direct", "v12") for mode in ("int32", "pair")
        }
        cls.gen = torch.Generator().manual_seed(127)

    def check_case(self, m, n, k, offset, bias_dtype):
        def matrix(rows, pad):
            host = torch.randint(-128, 128, (rows*k + pad,), dtype=torch.int8,
                                 generator=self.gen, device="cpu")
            return host.cuda()[pad:].view(rows, k)

        a = matrix(m, offset)
        w = matrix(n, 3 * offset)
        sx = torch.rand(m, 1, generator=self.gen, device="cpu").cuda()
        sw = torch.rand(n, 1, generator=self.gen, device="cpu").cuda()
        # CPU 整数乘法独立验证 MMA 的寄存器布局与有符号数扩展。
        acc = (a.cpu().int() @ w.cpu().int().T).cuda()
        ref = acc.float() * sx * sw.T
        bias = None
        if bias_dtype is not None:
            # 第一行发生抵消，能发现最后两步错误融合成一次乘加的问题。
            bias = -ref[0].to(bias_dtype) if m else torch.zeros(n, dtype=bias_dtype, device="cuda")
            ref = ref + bias.float()
        for (variant, mode), kernel in self.kernels.items():
            with self.subTest(variant=variant, mode=mode, shape=(m,n,k), offset=offset):
                expected = acc if mode == "int32" else ref.bfloat16()
                left = 16 + offset
                buffer = torch.full((left + m*n + 16,), 73, dtype=expected.dtype, device="cuda")
                out = buffer[left:left+m*n].view(m, n)
                self.assertIs(kernel(a, w, sx, sw, bias, out=out), out)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
                self.assertTrue((buffer[:left] == 73).all().item())
                self.assertTrue((buffer[left+m*n:] == 73).all().item())

    def test_edges(self):
        # 包括整组 Warp 没有有效输出、跨 32 行或 16 列、K 尾部、错位首地址和空矩阵。
        shapes = [(0,7,32), (7,0,32), (9,5,0), (1,1,1), (8,7,3), (9,8,31),
                  (16,9,32), (17,15,33), (31,16,63), (32,16,64), (33,17,65),
                  (63,31,129), (64,32,256), (65,33,257), (32,17,3072), (1,1,2048),
                  (17,7,511), (33,17,512), (63,33,513), (16,16,544), (32,16,1024)]
        for i, shape in enumerate(shapes):
            for offset in (0, 1):
                self.check_case(*shape, offset, (None, torch.bfloat16, torch.float32)[(i+offset)%3])

    def test_graph_replay_changes_data(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            a = torch.ones(33, 1024, dtype=torch.int8, device="cuda")
            w = torch.ones(17, 1024, dtype=torch.int8, device="cuda")
            sx = torch.ones(33, 1, device="cuda", dtype=torch.float32)
            sw = torch.ones(17, 1, device="cuda", dtype=torch.float32)
            kernel = self.kernels["v12", "pair"]
            kernel(a, w, sx, sw)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = kernel(a, w, sx, sw)
            for av, wv in [(-128,-128), (127,-128), (0,127), (3,5)]:
                a.fill_(av)
                w.fill_(wv)
                graph.replay()
                torch.testing.assert_close(out, torch.full_like(out, 1024*av*wv), rtol=0, atol=0)

    def test_v8_cache_is_separate(self):
        from nanovllm.kernels.w8a8.runtime import load_graph_linear
        for variant in ("direct", "v12"):
            with self.assertRaisesRegex(ValueError, "V8"):
                load_graph_linear(self.kernels[variant, "pair"])

    def test_invalid_steps(self):
        from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
        for variant, steps in [("v8", 16), ("direct", 4), ("v12", 0), ("v12", 64),
                               ("v12", True), ("v12", 16.0)]:
            with self.subTest(variant=variant, steps=steps), self.assertRaises(ValueError):
                FusedMMA(variant=variant, steps=steps)


if __name__ == "__main__":
    unittest.main()
