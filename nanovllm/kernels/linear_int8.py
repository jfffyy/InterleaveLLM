"""W8A8 线性层，支持 CUDA 逐 token 融合量化和 PyTorch 参考实现。"""

from bisect import bisect_left
from ctypes import c_char_p, c_int, c_void_p
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F

from ._build import load_kernels

_INPUT_TYPES = {torch.float32: "float", torch.float16: "__half", torch.bfloat16: "__nv_bfloat16"}
_ITEMS = (4, 8, 16, 32, 40)
_THREADS = 256


@torch.no_grad()
def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """逐行对称量化，返回同形状的 INT8 矩阵和 [行数, 1] 的 FP32 scale。"""
    if x.ndim != 2 or x.size(1) == 0:
        raise ValueError("量化输入应为二维矩阵，且每行至少有一个元素")

    # 保留列维度，让每行的 scale 只在该行内广播。
    xf = x.float()
    peak = xf.abs().amax(dim=1, keepdim=True)
    # 全零行使用 1 避免除零，量化后仍然全为 0。
    scale = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))
    q = (xf / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def quantize_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """量化 [out_features, in_features] 权重，每个输出通道一个 scale。"""
    return _quantize_rows(weight)


@cache
def _load_linear_kernels(device: torch.device, dtype: torch.dtype):
    lib, kernels = load_kernels(
        Path(__file__).with_suffix(".cu"), torch.cuda.get_device_capability(device),
        tuple(f"quantize_{n}" for n in _ITEMS) + ("dequantize_rows",),
        f"#define INPUT_TYPE {_INPUT_TYPES[dtype]}\n".encode(),
    )
    launch = lib.launch_quantize_activation
    launch.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p]
    launch.restype = c_char_p
    dequant = lib.launch_dequantize_rows
    dequant.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_void_p]
    dequant.restype = c_char_p
    return (launch, kernels[:-1]), (dequant, kernels[-1])


def _load_activation_kernels(device: torch.device, dtype: torch.dtype):
    return _load_linear_kernels(device, dtype)[0]


@torch.no_grad()
def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """逐 token 动态量化。CUDA 支持每行 1 到 10240 个元素，其他情况沿用 PyTorch。"""
    if not x.is_cuda or x.dtype not in _INPUT_TYPES or x.ndim != 2 or not x.is_contiguous() or x.is_neg():
        return _quantize_rows(x)
    rows, hidden_size = x.shape
    if not 0 < rows < 2**31 or not 0 < hidden_size <= _THREADS * _ITEMS[-1]:
        return _quantize_rows(x)

    # 向上取整后选择最小的可用桶。例如 3073 列每线程最多 13 个元素，选 16。
    needed = (hidden_size + _THREADS - 1) // _THREADS
    bucket = bisect_left(_ITEMS, needed)
    with torch.cuda.device(x.device):
        launch, kernels = _load_activation_kernels(x.device, x.dtype)
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
        error = launch(kernels[bucket], x.data_ptr(), q.data_ptr(), scale.data_ptr(),
                       rows, hidden_size, torch.cuda.current_stream().cuda_stream)
        if error is not None:
            raise RuntimeError("CUDA 激活量化失败\n" + error.decode(errors="replace"))
    return q, scale


def _int8_mm(q_x: torch.Tensor, q_weight: torch.Tensor) -> torch.Tensor:
    """计算 [M, K] @ [N, K].T，返回 [M, N] 的 INT32 累加结果。"""
    if not q_x.is_cuda:
        # CPU 参考路径先扩宽，避免乘加结果被截断成 INT8。
        return q_x.int() @ q_weight.int().T

    m, k = q_x.shape
    n = q_weight.size(0)
    if m == 0 or n == 0:
        return q_x.new_empty((m, n), dtype=torch.int32)

    # M > 16。SM120 上部分 K、N 仅对齐 8 的矩阵没有可用的 cuBLASLt 算法。
    # 只补缺少的维度。K 两侧同时补零不改变点积，多出的输出行和列最后裁掉。
    pad_m = max(0, 17 - m)
    pad_k = (-k) % 16
    pad_n = (-n) % 16
    if pad_m or pad_k:
        q_x = F.pad(q_x, (0, pad_k, 0, pad_m))
    if pad_n or pad_k:
        q_weight = F.pad(q_weight, (0, pad_k, 0, pad_n))
    acc = torch._int_mm(q_x.contiguous(), q_weight.contiguous().T)
    return acc[:m, :n]


@torch.no_grad()
def linear_int8(
    x: torch.Tensor,
    q_weight: torch.Tensor,
    scale_w: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """复用 quantize_weight 的结果，逐 token 量化 x，返回与 x 同精度的二维输出。"""
    if x.ndim != 2 or q_weight.ndim != 2 or x.size(1) != q_weight.size(1):
        raise ValueError("输入和权重应为二维矩阵，且输入特征数必须相同")
    if not x.is_floating_point() or q_weight.dtype != torch.int8 or scale_w.dtype != torch.float32:
        raise TypeError("输入应为浮点数，量化权重应为 INT8，scale_w 应为 FP32")
    out_features = q_weight.size(0)
    if scale_w.shape != (out_features, 1):
        raise ValueError("scale_w 的形状应为 [out_features, 1]")
    if bias is not None and (bias.shape != (out_features,) or not bias.is_floating_point()):
        raise ValueError("bias 应为形状 [out_features] 的浮点向量")
    if any(t.device != x.device for t in (q_weight, scale_w, bias) if t is not None):
        raise ValueError("输入、权重、scale_w 和 bias 必须在同一设备上")

    q_x, scale_x = quantize_activation(x)
    acc = _int8_mm(q_x, q_weight)
    # 裁掉补齐的列可能留下不连续的累加矩阵。带偏置和特殊布局继续用 PyTorch。
    rows, cols = acc.shape
    if (bias is None and acc.is_cuda and x.dtype in _INPUT_TYPES
            and 0 < rows < 2**31 and 0 < cols <= 65535 * _THREADS
            and acc.is_contiguous() and scale_x.is_contiguous() and scale_w.is_contiguous()
            and scale_x.device == scale_w.device == acc.device and not scale_w.is_neg()):
        with torch.cuda.device(acc.device):
            launch, kernel = _load_linear_kernels(acc.device, x.dtype)[1]
            out = torch.empty((rows, cols), dtype=x.dtype, device=acc.device)
            error = launch(kernel, acc.data_ptr(), scale_x.data_ptr(), scale_w.data_ptr(),
                           out.data_ptr(), rows, cols, torch.cuda.current_stream().cuda_stream)
            if error is not None:
                raise RuntimeError("CUDA 反量化失败\n" + error.decode(errors="replace"))
            return out
    # 第 i 行用 token i 的 scale，第 j 列用输出通道 j 的 scale。
    y = acc.float() * scale_x * scale_w.T
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)
