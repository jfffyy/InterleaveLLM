"""用可精确表示的小整数检查行列索引，用 FP64 检查浮点误差。"""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.kernels.gemm import (
    TILE_SIZES, VECTOR_BKS, _load_gemm, double_buffered_gemm, naive_gemm, register_gemm,
    tiled_gemm, vectorized_gemm,
)


class GemmInputTest(unittest.TestCase):
    def test_invalid_arguments(self):
        a = torch.ones(3, 5)
        b = torch.ones(5, 7)
        with self.assertRaises(ValueError):
            naive_gemm(a, b.T)
        with self.assertRaises(TypeError):
            naive_gemm(a, b.half())
        with self.assertRaisesRegex(ValueError, "CUDA"):
            naive_gemm(a, b)

    def test_invalid_tile_size(self):
        a = torch.ones(1, 1)
        for size in (0, 16.0, 24, 64):
            with self.subTest(tile=size), self.assertRaisesRegex(ValueError, "tile_size"):
                tiled_gemm(a, a, tile_size=size)

    def test_invalid_vector_bk(self):
        a = torch.ones(1, 1)
        for bk in (0, 8, 16.0, 64):
            with self.subTest(bk=bk), self.assertRaisesRegex(ValueError, "bk"):
                vectorized_gemm(a, a, bk=bk)


@unittest.skipUnless(torch.cuda.is_available(), "需要 NVIDIA GPU")
class CudaGemmTest(unittest.TestCase):
    def test_grid_edges(self):
        rng = torch.Generator(device="cuda").manual_seed(27)
        for m, n, k in [
            (1, 1, 1), (16, 16, 8), (17, 49, 7), (49, 17, 23), (31, 33, 16),
            (1, 4, 4), (17, 36, 20), (32, 32, 32), (33, 36, 36), (65, 68, 100),
            (33, 49, 17), (49, 33, 31), (1000, 1000, 1000),
        ]:
            with self.subTest(m=m, n=n, k=k):
                a = torch.randint(-3, 4, (m, k), generator=rng, device="cuda").float()
                b = torch.randint(-3, 4, (k, n), generator=rng, device="cuda").float()
                expected = a @ b
                torch.testing.assert_close(naive_gemm(a, b), expected, atol=0, rtol=0)
                torch.testing.assert_close(register_gemm(a, b), expected, atol=0, rtol=0)
                torch.testing.assert_close(double_buffered_gemm(a, b), expected, atol=0, rtol=0)
                for size in TILE_SIZES:
                    with self.subTest(tile=size):
                        torch.testing.assert_close(tiled_gemm(a, b, size), expected, atol=0, rtol=0)
                for bk in VECTOR_BKS:
                    with self.subTest(bk=bk):
                        torch.testing.assert_close(vectorized_gemm(a, b, bk), expected, atol=0, rtol=0)

    def test_vector_dispatch_and_fallback(self):
        # 记录真正传给驱动的内核句柄，防止所有测试都因回退 V3 而通过。
        a = torch.arange(17 * 20 + 4, device="cuda", dtype=torch.float32) % 7
        b = torch.arange(20 * 36 + 4, device="cuda", dtype=torch.float32) % 5
        launch, kernels = _load_gemm(a.device)
        tracked = Mock(wraps=launch)
        x = a[4:].view(17, 20)
        y = b[4:].view(20, 36)
        cases = [
            ("aligned_offset", x, y, True),
            ("transpose", x, b[4:].view(36, 20).T, True),
            ("offset_a", a[1:-3].view(17, 20), y, False),
            ("offset_b", x, b[1:-3].view(20, 36), False),
            ("odd_k", x[:, :19], y[:19], False),
            ("odd_n", x, y[:, :35], False),
        ]
        with patch("nanovllm.kernels.gemm._load_gemm", return_value=(tracked, kernels)):
            for case, left, right, aligned in cases:
                with self.subTest(case=case, kernel="double_buffered_gemm"):
                    result = double_buffered_gemm(left, right)
                    name = "double_buffered_gemm" if aligned else "register_gemm"
                    self.assertEqual(tracked.call_args.args[0], kernels[name])
                    torch.testing.assert_close(result, left @ right, atol=0, rtol=0)
                for bk in VECTOR_BKS:
                    with self.subTest(case=case, bk=bk):
                        result = vectorized_gemm(left, right, bk)
                        name = f"vectorized_gemm_{bk}" if aligned else "register_gemm"
                        self.assertEqual(tracked.call_args.args[0], kernels[name])
                        torch.testing.assert_close(result, left @ right, atol=0, rtol=0)

    def test_double_buffer_rotation_and_tail(self):
        # 每个 K 分块填入不同的值。K=68、100 的尾块分别复用 0、1 号缓冲区。
        for k in (4, 32, 36, 64, 68, 96, 100, 128, 132, 1028):
            with self.subTest(k=k):
                a = torch.empty(33, k, device="cuda")
                b = torch.empty(k, 36, device="cuda")
                total = 0
                for tile, start in enumerate(range(0, k, 32)):
                    end = min(start + 32, k)
                    a[:, start:end] = tile + 1
                    b[start:end, :] = tile + 2
                    total += (end - start) * (tile + 1) * (tile + 2)
                expected = a.new_full((33, 36), total)
                torch.testing.assert_close(double_buffered_gemm(a, b), expected, atol=0, rtol=0)

    def test_edge_threads_still_load_shared_data(self):
        # 最右下角的 Block 只有一个有效输出。它仍需要其他线程加载 A、B 的数据。
        a = torch.ones(33, 32, device="cuda")
        b = torch.ones(32, 33, device="cuda")
        a[-1, -1] = 3
        b[-1, -1] = 5
        self.assertEqual(tiled_gemm(a, b)[-1, -1].item(), 31 + 3 * 5)
        self.assertEqual(register_gemm(a, b)[-1, -1].item(), 31 + 3 * 5)

    def test_register_grid_y_limit(self):
        # 同样是每列 16 个线程，V3 每个 Block 覆盖 32 行，能处理更高的矩阵。
        b = torch.ones(1, 1, device="cuda")
        a = b.expand(65535 * 16 + 1, 1)
        with self.assertRaisesRegex(ValueError, "Grid"):
            tiled_gemm(a, b)
        torch.testing.assert_close(register_gemm(a, b), a, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "Grid"):
            register_gemm(b.expand(65535 * 32 + 1, 1), b)

    def test_k_tail_clears_previous_tile(self):
        for size in TILE_SIZES:
            with self.subTest(tile=size):
                # 第一块全为 1，尾块只剩一个乘积。复用旧值会额外多算 size - 1。
                a = torch.ones(size, size + 1, device="cuda")
                b = torch.ones(size + 1, size, device="cuda")
                a[:, -1] = 2
                b[-1, :] = 3
                expected = torch.full((size, size), float(size + 6), device="cuda")
                torch.testing.assert_close(tiled_gemm(a, b, size), expected, atol=0, rtol=0)

    def test_register_k_tail_in_all_quadrants(self):
        # K=100 的最后一轮只有 4 项。四个象限分别累加不同的乘积。
        a = torch.ones(32, 100, device="cuda")
        b = torch.ones(100, 32, device="cuda")
        a[16:, -4:] = 2
        b[-4:, 16:] = 3
        expected = torch.tensor([[100., 108.], [104., 120.]], device="cuda")
        expected = expected.repeat_interleave(16, dim=0).repeat_interleave(16, dim=1)
        torch.testing.assert_close(register_gemm(a, b), expected, atol=0, rtol=0)
        torch.testing.assert_close(double_buffered_gemm(a, b), expected, atol=0, rtol=0)
        for bk in VECTOR_BKS:
            torch.testing.assert_close(vectorized_gemm(a, b, bk), expected, atol=0, rtol=0)

    def test_transposed_weight(self):
        rng = torch.Generator().manual_seed(27)
        x = torch.randn(19, 37, generator=rng).cuda()
        weight = torch.randn(53, 37, generator=rng).cuda()
        expected = (x.double() @ weight.double().T).float()
        torch.testing.assert_close(naive_gemm(x, weight.T), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(tiled_gemm(x, weight.T), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(register_gemm(x, weight.T), expected, atol=1e-5, rtol=1e-5)

    def test_empty_dimensions(self):
        for m, n, k in [(0, 5, 3), (2, 0, 3), (2, 5, 0)]:
            a = torch.empty(m, k, device="cuda")
            b = torch.empty(k, n, device="cuda")
            torch.testing.assert_close(naive_gemm(a, b), a @ b)
            torch.testing.assert_close(tiled_gemm(a, b), a @ b)
            torch.testing.assert_close(register_gemm(a, b), a @ b)
            torch.testing.assert_close(double_buffered_gemm(a, b), a @ b)
            for bk in VECTOR_BKS:
                torch.testing.assert_close(vectorized_gemm(a, b, bk), a @ b)

    def test_graph_replay_on_current_stream(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a = torch.ones(17, 68, device="cuda")
            b = torch.ones(68, 36, device="cuda")
            naive_gemm(a, b)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = naive_gemm(a, b)
                tiled = tiled_gemm(a, b)
                registered = register_gemm(a, b)
                vectorized = [vectorized_gemm(a, b, bk) for bk in VECTOR_BKS]
                buffered = double_buffered_gemm(a, b)
            a[16, 0] = 3
            b[0, 32] = 2
            a[16, -1] = 5
            b[-1, 32] = 7
            graph.replay()
            torch.testing.assert_close(out, a @ b, atol=0, rtol=0)
            torch.testing.assert_close(tiled, a @ b, atol=0, rtol=0)
            torch.testing.assert_close(registered, a @ b, atol=0, rtol=0)
            torch.testing.assert_close(buffered, a @ b, atol=0, rtol=0)
            for result in vectorized:
                torch.testing.assert_close(result, a @ b, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
