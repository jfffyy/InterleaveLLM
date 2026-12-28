"""在 PyTorch 当前 CUDA 流上执行 FP32 矩阵乘法。"""

from ctypes import c_char_p, c_int, c_uint, c_void_p
from functools import cache
from pathlib import Path

import torch

from ._build import load_kernels

TILE_SIZES = (8, 16, 32)
VECTOR_BKS = (16, 32)
_VECTOR_NAMES = tuple(f"vectorized_gemm_{bk}" for bk in VECTOR_BKS) + ("double_buffered_gemm",)


@cache
def _load_gemm(device: torch.device):
    names = ("naive_gemm", "register_gemm") + tuple(f"tiled_gemm_{size}" for size in TILE_SIZES)
    names += _VECTOR_NAMES
    lib, kernels = load_kernels(
        Path(__file__).with_suffix(".cu"), torch.cuda.get_device_capability(device), names,
    )
    launch = lib.launch_gemm
    launch.argtypes = [
        c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_uint, c_uint, c_void_p,
    ]
    launch.restype = c_char_p
    return launch, dict(zip(names, kernels, strict=True))


@torch.no_grad()
def _gemm(
    a: torch.Tensor, b: torch.Tensor, name: str, block_size: int, thread_tile: int = 1,
) -> torch.Tensor:
    if a.ndim != 2 or b.ndim != 2 or a.size(1) != b.size(0):
        raise ValueError("需要形状为 [M, K] 和 [K, N] 的两个矩阵")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise TypeError("GEMM 只支持 FP32")
    if not a.is_cuda or a.device != b.device:
        raise ValueError("两个矩阵需要在同一张 CUDA 设备上")

    m, k = a.shape
    n = b.size(1)
    if not m or not n or not k:
        return a.new_zeros((m, n))
    output_tile = block_size * thread_tile
    if m > 65535 * output_tile or max(k, n) >= 2**31:
        raise ValueError("矩阵尺寸超出二维 Grid 或 int32 形参范围")

    with torch.cuda.device(a.device):
        launch, kernels = _load_gemm(a.device)
        a = a.resolve_neg().contiguous()
        b = b.resolve_neg().contiguous()
        # 连续切片仍可能有非零存储偏移。按实际传给 CUDA 的地址和行宽选择入口。
        a_ptr, b_ptr = a.data_ptr(), b.data_ptr()
        if name in _VECTOR_NAMES and (a_ptr % 16 or b_ptr % 16 or k % 4 or n % 4):
            name = "register_gemm"
        c = a.new_empty((m, n))
        error = launch(kernels[name], a_ptr, b_ptr, c.data_ptr(),
                       m, n, k, block_size, output_tile, torch.cuda.current_stream().cuda_stream)
        if error is not None:
            raise RuntimeError(f"{name} 启动失败\n" + error.decode(errors="replace"))
    return c


def naive_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """V1 计算 A[M, K] @ B[K, N]。线性层的权重为 [N, K] 时，传入 weight.T。"""
    return _gemm(a, b, "naive_gemm", 16)


def tiled_gemm(a: torch.Tensor, b: torch.Tensor, tile_size: int = 16) -> torch.Tensor:
    """V2 计算 A @ B，每个 Block 在共享内存中复用两个 tile_size × tile_size 分块。"""
    if type(tile_size) is not int or tile_size not in TILE_SIZES:
        raise ValueError(f"tile_size 必须是 {TILE_SIZES} 中的整数")
    return _gemm(a, b, f"tiled_gemm_{tile_size}", tile_size)


def register_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """V3 计算 A @ B，16 × 16 个线程各累加 2 × 2 个结果，覆盖 32 × 32 的输出。"""
    return _gemm(a, b, "register_gemm", block_size=16, thread_tile=2)


def vectorized_gemm(a: torch.Tensor, b: torch.Tensor, bk: int = 16) -> torch.Tensor:
    """V4 用 float4 加载分块。bk=16 为 V4.1，bk=32 为 V4.2，未对齐时回退到 V3。"""
    if type(bk) is not int or bk not in VECTOR_BKS:
        raise ValueError(f"bk 必须是 {VECTOR_BKS} 中的整数")
    return _gemm(a, b, f"vectorized_gemm_{bk}", block_size=16, thread_tile=2)


def double_buffered_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """V6 双缓冲，SM 8.0 及以上使用硬件异步拷贝。未对齐的输入回退到 V3。"""
    return _gemm(a, b, "double_buffered_gemm", block_size=16, thread_tile=2)
