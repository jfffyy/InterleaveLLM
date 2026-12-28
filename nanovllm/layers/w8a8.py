"""加载好 BF16 权重后转换 Qwen3 投影层，所有层共享同一份分派表和 CUDA 模块。"""
from collections import Counter
import gc
import warnings

import torch
from torch import nn

from nanovllm.kernels.linear_int8 import linear_int8, quantize_weight
from nanovllm.kernels.w8a8.dispatch import GraphLinear, fused_linear
from nanovllm.layers.linear import LinearBase
from nanovllm.models.qwen3 import Qwen3ForCausalLM

# 仅在显式选择 w8a8_v12 时使用。形状为 (CUDA Graph 行数, 输出宽度, 输入宽度)。
V12_SHAPES = frozenset({(32, 1024, 2048), (32, 1024, 3072)})


class W8A8Backend:
    def __init__(self, dispatch=False, cache_dir=None, *, variant="v8"):
        self.route = None
        # 只记录捕获时的调用。图回放不经过这些 Python 分支。
        self.captures = Counter()
        if dispatch:
            from nanovllm.kernels.w8a8.cuda_fused import FusedMMA
            if variant == "v12":
                shapes = V12_SHAPES
            elif variant == "v8":
                from nanovllm.kernels.w8a8.runtime import DEFAULT_CACHE, cached_shapes
                shapes = cached_shapes(cache_dir or DEFAULT_CACHE)
            else:
                raise ValueError(f"不支持的 W8A8 融合内核 {variant}")
            if shapes:
                self.route = GraphLinear(FusedMMA("pair", variant=variant), shapes)
            else:
                warnings.warn("未找到当前环境可用的 V8 形状，使用项目原有 W8A8 实现")

    def __call__(self, x, weight, scale, bias):
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            key = (x.size(0), weight.size(0), x.size(1))
            if self.route is not None and self.route.can_fuse(x, weight, scale, bias):
                self.captures[key, self.route.kernel.variant] += 1
                return fused_linear(self.route.kernel, x, weight, scale)
            self.captures[key, "project"] += 1
        return linear_int8(x, weight, scale, bias)

    def close(self):
        # 等所有引用该模块的图释放后再卸载。
        if self.route is not None:
            self.route.kernel.close()
            self.route = None


class W8A8Linear(nn.Module):
    def __init__(self, layer, backend):
        super().__init__()
        weight, scale = quantize_weight(layer.weight)
        self.register_buffer("q_weight", weight)
        self.register_buffer("scale_w", scale)
        # detach 去掉原 Parameter 上绑定的加载器，避免 bias 持有整层旧权重。
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach())
        self.backend = backend

    def forward(self, x):
        return self.backend(x, self.q_weight, self.scale_w, self.bias)


def install_w8a8(model, *, dispatch=False, cache_dir=None, variant="v8"):
    """配置已限制为单卡。保留词嵌入、LM Head 和注意力计算的精度。"""
    if not isinstance(model, Qwen3ForCausalLM) or torch.distributed.get_world_size() != 1:
        raise ValueError("W8A8 需要单卡 Qwen3")
    targets = [(parent, name) for layer in model.model.layers for parent, name in (
        (layer.self_attn, "qkv_proj"), (layer.self_attn, "o_proj"),
        (layer.mlp, "gate_up_proj"), (layer.mlp, "down_proj"),
    )]
    if not targets or not all(isinstance(getattr(p, n), LinearBase)
                              and getattr(p, n).weight.dtype == torch.bfloat16 for p, n in targets):
        raise TypeError("需要完整的 BF16 投影层")
    backend = W8A8Backend(dispatch, cache_dir, variant=variant)
    try:
        for parent, name in targets:
            setattr(parent, name, W8A8Linear(getattr(parent, name), backend))
        # 原 BF16 权重绑定了 weight_loader，统计显存前释放循环引用。
        gc.collect()
    except Exception:
        backend.close()
        raise
    return backend
