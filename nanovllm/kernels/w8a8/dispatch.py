"""只对指定的 BF16、无偏置 CUDA Graph 形状启用融合内核。"""
import torch

from nanovllm.kernels.linear_int8 import linear_int8, quantize_activation


def choose_shapes(rows, margin=0.05):
    """两次标定都至少少用 margin 比例的时间，才切换到 V8。"""
    return frozenset(
        (row["M"], row["N"], row["K"]) for row in rows
        if all(row[f"v8_{i}"] <= (1 - margin) * row[f"project_{i}"] for i in (1, 2))
    )


def fused_linear(kernel, x, w, sw):
    a, sx = quantize_activation(x)
    return kernel(a, w, sx, sw)


class GraphLinear:
    def __init__(self, kernel, shapes):
        self.kernel = kernel
        self.shapes = frozenset(shapes)

    def can_fuse(self, x, w, sw, bias=None):
        # 当前实验只标定了一张卡的 CUDA Graph。捕获时选择，回放时执行已选定的路径。
        if (bias is not None or x.ndim != 2 or w.ndim != 2
                or x.device != self.kernel.device or w.device != x.device or sw.device != x.device
                or x.dtype != torch.bfloat16 or w.dtype != torch.int8 or sw.dtype != torch.float32
                or w.size(1) != x.size(1) or sw.shape != (w.size(0), 1)):
            return False
        m, k = x.shape
        n = w.size(0)
        if (m, n, k) not in self.shapes:
            return False
        return (all(t.is_contiguous() and not t.is_neg() for t in (x, w, sw))
                and w.data_ptr() % 4 == 0 and torch.cuda.current_device() == x.device.index
                and torch.cuda.is_current_stream_capturing())

    def use_v8(self, x, w, sw, bias=None):
        # 旧版标定脚本只接受 V8。
        return self.kernel.variant == "v8" and self.can_fuse(x, w, sw, bias)

    def __call__(self, x, w, sw, bias=None):
        if self.can_fuse(x, w, sw, bias):
            return fused_linear(self.kernel, x, w, sw)
        return linear_int8(x, w, sw, bias)
