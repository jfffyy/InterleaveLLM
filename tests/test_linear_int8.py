"""验证 W8A8 逐行量化和线性层，无需加载模型。"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.kernels.linear_int8 import (
    _load_activation_kernels, linear_int8, quantize_activation, quantize_weight,
)


class QuantizeWeightTest(unittest.TestCase):
    def test_rectangular_weight_and_zero_row(self):
        weight = torch.tensor([
            [-127., 1.5, 2.5, 0.],
            [0.125, -0.25, 0., 1.],
            [0., 0., 0., 0.],
        ])
        q, scale = quantize_weight(weight)
        expected = torch.tensor([
            [-127, 2, 2, 0],
            [16, -32, 0, 127],
            [0, 0, 0, 0],
        ], dtype=torch.int8)
        torch.testing.assert_close(q, expected)
        torch.testing.assert_close(scale, torch.tensor([[1.], [1 / 127], [1.]]))

    def test_square_weight_uses_row_scales(self):
        # 方阵即使按列广播也能运行，直接检查量化值才能发现方向错误。
        weight = torch.nn.Parameter(torch.tensor([[1., -2.], [400., 100.]], dtype=torch.bfloat16))
        q, scale = quantize_weight(weight)
        torch.testing.assert_close(q, torch.tensor([[64, -127], [127, 32]], dtype=torch.int8))
        torch.testing.assert_close(scale, torch.tensor([[2 / 127], [400 / 127]]))
        self.assertFalse(scale.requires_grad)

    def test_reject_invalid_shapes(self):
        for shape in [(4,), (2, 3, 4), (2, 0)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                quantize_weight(torch.empty(shape))

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_cuda_round_trip(self):
        rng = torch.Generator().manual_seed(7)
        weight = torch.randn(128, 37, generator=rng).to(device="cuda", dtype=torch.bfloat16).T
        q, scale = quantize_weight(weight)
        self.assertEqual(q.device, weight.device)
        self.assertEqual(scale.device, weight.device)
        error = (q.float() * scale - weight.float()).abs()
        self.assertTrue((error <= scale / 2 + 1e-6).all())


class QuantizeActivationTest(unittest.TestCase):
    def test_independent_token_scales(self):
        x = torch.tensor([[1., -127.], [8., -1016.], [0., 0.]], dtype=torch.bfloat16)
        q, scale = quantize_activation(x)
        torch.testing.assert_close(q, torch.tensor([[1, -127], [1, -127], [0, 0]], dtype=torch.int8))
        torch.testing.assert_close(scale, torch.tensor([[1.], [8.], [1.]]))
        torch.testing.assert_close(q.float() * scale, x.float())

    def test_recompute_scale_for_new_input(self):
        x = torch.tensor([[127., -64., 32.]])
        q, scale = quantize_activation(x)
        x.mul_(4)
        new_q, new_scale = quantize_activation(x)
        torch.testing.assert_close(new_q, q)
        torch.testing.assert_close(new_scale, scale * 4)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaActivationTest(unittest.TestCase):
    def check_quantization(self, x):
        # 权重和激活的 PyTorch 数学定义相同，权重量化始终走参考实现。
        expected = quantize_weight(x)
        torch.testing.assert_close(quantize_activation(x), expected, atol=0, rtol=0)

    def test_buckets_and_tail(self):
        rng = torch.Generator().manual_seed(17)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for width in (1, 255, 256, 257, 1023, 1024, 1025, 2048, 2049, 3072, 3073,
                          4096, 4097, 8192, 8193, 9728, 10240):
                with self.subTest(dtype=dtype, width=width):
                    x = torch.randn(5, width, generator=rng).to(device="cuda", dtype=dtype)
                    x[0].zero_()
                    x[1, -1] = -128  # 让最后一列决定本行的 scale。
                    self.check_quantization(x)

    def test_masked_writes_leave_guards_intact(self):
        # 3073 列的第 13 轮只有线程 0 有效。预留整桶的空间检查越界写入。
        width, capacity = 3073, 4096
        x = torch.full((capacity,), 1000., device="cuda")
        x[:width].fill_(1.)
        x[width - 1] = -2.
        q = torch.full((capacity + 1,), -128, dtype=torch.int8, device="cuda")
        scales = torch.full((3,), -1., device="cuda")
        launch, kernels = _load_activation_kernels(x.device, x.dtype)
        error = launch(kernels[2], x.data_ptr(), q[1:].data_ptr(), scales[1:].data_ptr(),
                       1, width, torch.cuda.current_stream().cuda_stream)
        self.assertIsNone(error)
        expected = quantize_weight(x[:width].view(1, width))
        torch.testing.assert_close((q[1:width+1].view(1, width), scales[1:2].view(1, 1)), expected)
        self.assertEqual(q[0].item(), -128)
        self.assertTrue((q[width+1:] == -128).all())
        self.assertEqual(scales[::2].tolist(), [-1., -1.])

    def test_rounding_and_special_values(self):
        # 用倒数直接相乘时，1.7578125 可能落到 63.5 的另一侧。
        x = torch.tensor([[3.515625, 1.7578125, -1.7578125, 0.],
                          [127., 0.5, 1.5, 2.5],
                          [0., 1., float("nan"), 2.],
                          [0., float("inf"), 1., -1.],
                          [1e-40, -1e-40, 0., 1e-41]], device="cuda")
        self.check_quantization(x)

    def test_reference_fallback(self):
        for x in (torch.empty(0, 1024, device="cuda"), torch.randn(2, 10241, device="cuda"),
                  torch.randn(512, 4, device="cuda").T, torch.randn(2, 8, dtype=torch.float64, device="cuda")):
            self.check_quantization(x)

    def test_replay_on_current_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.ones(3, 1024, device="cuda", dtype=torch.bfloat16)
            quantize_activation(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = quantize_activation(x)
            for peak in (-5., 9.):
                x[1, -1] = peak
                graph.replay()
                torch.testing.assert_close(result, quantize_weight(x), atol=0, rtol=0)


class LinearInt8Test(unittest.TestCase):
    def test_row_and_column_scales_then_bias(self):
        # 每行只有一个非零值，恰好量化成 ±127。手算结果可同时检查转置和 bias 顺序。
        x = torch.tensor([[1., 0., 0.], [0., -2., 0.], [0., 0., 0.]])
        weight = torch.tensor([[2., 0., 0.], [0., 3., 0.], [-4., 0., 0.], [0., 0., 0.]])
        bias = torch.tensor([0.5, -1., 2., 3.])
        expected = torch.tensor([[2.5, -1., -2., 3.], [0.5, -7., 2., 3.], [0.5, -1., 2., 3.]])
        y = linear_int8(x, *quantize_weight(weight), bias)
        torch.testing.assert_close(y, expected)

    def test_wide_accumulator(self):
        x = torch.full((1, 4096), 127.)
        y = linear_int8(x, *quantize_weight(-x))
        self.assertEqual(y.item(), -4096 * 127 * 127)

    def test_reuse_weight_and_restore_input_dtype(self):
        weight = torch.tensor([[2., 0.], [0., -3.]])
        q_weight, scale_w = quantize_weight(weight)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.tensor([[1., 0.], [0., 2.]], dtype=dtype)
            y = linear_int8(x, q_weight, scale_w)
            torch.testing.assert_close(y, torch.tensor([[2., 0.], [0., -6.]], dtype=dtype))
            empty = linear_int8(x[:0], q_weight, scale_w)
            self.assertEqual(empty.shape, (0, 2))

    def test_reject_incompatible_inputs(self):
        x = torch.ones(2, 3)
        q_weight, scale_w = quantize_weight(torch.ones(2, 3))
        with self.assertRaises(ValueError):
            linear_int8(x[:, :2], q_weight, scale_w)
        with self.assertRaisesRegex(ValueError, "scale_w"):
            linear_int8(x, q_weight, scale_w.squeeze(1))
        with self.assertRaisesRegex(ValueError, "bias"):
            linear_int8(x, q_weight, scale_w, torch.ones(2, 1))
        with self.assertRaises(TypeError):
            linear_int8(x, q_weight.float(), scale_w)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_fused_dequantization_matches_reference(self):
        rng = torch.Generator(device="cuda").manual_seed(61)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for m, k, n in [(1, 64, 264), (19, 32, 257), (19, 24, 272), (32, 9728, 256)]:
                with self.subTest(dtype=dtype, shape=(m, k, n)):
                    x = torch.randn(m, k, device="cuda", generator=rng, dtype=dtype)
                    w = torch.randn(n, k, device="cuda", generator=rng, dtype=dtype)
                    w[-1].zero_()
                    a, sx = quantize_weight(x)
                    b, sw = quantize_weight(w)
                    # CPU 上用 INT32 计算点积，独立验证小批量补行和补列裁剪。
                    acc = a.cpu().int() @ b.cpu().int().T
                    expected = (acc.cuda().float() * sx * sw.T).to(dtype)
                    torch.testing.assert_close(linear_int8(x, b, sw), expected, atol=0, rtol=0)
                    strided = sw.expand(-1, 2).contiguous()[:, :1]
                    torch.testing.assert_close(linear_int8(x, b, strided), expected, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_wide_cuda_graph_replay(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x = torch.randn(32, 9728, dtype=torch.bfloat16, device="cuda")
            w, sw = quantize_weight(torch.randn(512, 9728, device="cuda"))
            linear_int8(x, w, sw)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = linear_int8(x, w, sw)
            for peak in (-10., 0.):
                x[-1, -1] = peak
                x[0].zero_()
                graph.replay()
                a, sx = quantize_weight(x)
                ref = (torch._int_mm(a, w.T).float() * sx * sw.T).to(x.dtype)
                torch.testing.assert_close(out, ref, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
    def test_cuda_decode_and_prefill(self):
        rng = torch.Generator().manual_seed(17)
        for m, k, n in [(1, 13, 5), (16, 32, 8), (17, 32, 11), (32, 64, 16)]:
            with self.subTest(m=m, k=k, n=n):
                x = torch.randn(k, m, generator=rng).T
                weight = torch.randn(k, n, generator=rng).T
                bias = torch.randn(n, generator=rng)
                q_x, scale_x = quantize_activation(x)
                q_w, scale_w = quantize_weight(weight)
                # 独立对照，先还原两份输入，再用 FP64 计算浮点线性层。
                expected = torch.nn.functional.linear(
                    q_x.double() * scale_x, q_w.double() * scale_w, bias.double()
                )
                y = linear_int8(x.cuda(), q_w.cuda(), scale_w.cuda(), bias.cuda())
                torch.testing.assert_close(y.cpu(), expected.float(), atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
