"""单轮投机验证。输入是应用温度和采样过滤后的概率，整批使用相同的 k。"""

from ctypes import c_char_p, c_int, c_void_p
from functools import cache
from pathlib import Path

import torch

from ._build import load_kernels


@cache
def _load_accept(device: torch.device):
    lib, (kernel,) = load_kernels(
        Path(__file__).with_suffix(".cu"), torch.cuda.get_device_capability(device),
        ("speculative_accept",),
    )
    launch = lib.launch_speculative_accept
    launch.argtypes = [c_void_p] * 6 + [c_int] * 3 + [c_void_p]
    launch.restype = c_char_p
    return launch, kernel


@torch.no_grad()
def accepted_lengths(
    draft: torch.Tensor, target_probs: torch.Tensor, draft_probs: torch.Tensor, uniforms: torch.Tensor,
) -> torch.Tensor:
    """返回每行首个拒绝的位置，全部接受时为 k。uniforms 是独立的 [0, 1) 随机数。"""
    if draft.ndim != 2 or uniforms.shape != draft.shape:
        raise ValueError("draft 和 uniforms 应为 [batch, k]")
    batch, k = draft.shape
    if k > 32 or batch >= 2**31:
        raise ValueError("需要 0 <= k <= 32 且 batch 能用 int32 表示")
    if draft_probs.ndim != 3 or draft_probs.shape[:2] != draft.shape:
        raise ValueError("draft_probs 应为 [batch, k, vocab]")
    vocab = draft_probs.size(-1)
    if not 1 <= vocab < 2**31 or target_probs.shape != (batch, k + 1, vocab):
        raise ValueError("target_probs 应为 [batch, k+1, vocab]，词表非空")
    floats = (target_probs, draft_probs, uniforms)
    if draft.dtype != torch.int64 or any(t.dtype != torch.float32 for t in floats):
        raise TypeError("候选 ID 需要 int64，概率和随机数需要 float32")
    inputs = (draft, *floats)
    if any(t.device != draft.device or not t.is_contiguous() or t.is_neg() for t in inputs):
        raise ValueError("输入必须在同一设备上连续存储，不能使用惰性取负视图")
    if not batch or not k:
        return draft.new_zeros(batch, dtype=torch.int32)

    if not draft.is_cuda:
        ids = draft.unsqueeze(-1)
        p = target_probs[:, :k].gather(-1, ids).squeeze(-1)
        q = draft_probs.gather(-1, ids).squeeze(-1)
        keep = (q > 0) & (uniforms < p / q)
        return keep.cumprod(1, dtype=torch.int32).sum(1, dtype=torch.int32)

    with torch.cuda.device(draft.device):
        launch, kernel = _load_accept(draft.device)
        stream = torch.cuda.current_stream()
        accepted = draft.new_empty(batch, dtype=torch.int32)
        for tensor in inputs:
            tensor.record_stream(stream)
        error = launch(kernel, *(t.data_ptr() for t in inputs), accepted.data_ptr(),
                       batch, k, vocab, stream.cuda_stream)
        if error is not None:
            raise RuntimeError("投机验证失败\n" + error.decode(errors="replace"))
        return accepted


@torch.no_grad()
def verify_tokens(
    draft: torch.Tensor, target_probs: torch.Tensor, draft_probs: torch.Tensor,
    *, uniforms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """验证已从 draft_probs 采样的合法候选，返回补 -1 的输出和接受长度。

    每行输出是接受的前缀加一个修正或奖励 token。EOS 和剩余生成额度由调用者处理。
    """
    if uniforms is None:
        uniforms = torch.rand(draft.shape, dtype=torch.float32, device=draft.device)
    accepted = accepted_lengths(draft, target_probs, draft_probs, uniforms)
    batch, k = draft.shape
    if not batch:
        return draft.new_empty((0, k + 1)), accepted
    if not k:
        return torch.multinomial(target_probs[:, 0], 1), accepted

    # 高级索引只复制每个请求的一行，可原地计算修正权重，不改写模型输出。
    rows = torch.arange(batch, device=draft.device)
    end = accepted.long()
    weights = target_probs[rows, end]
    q = draft_probs[rows, end.clamp_max(k - 1)]
    q.masked_fill_((end == k)[:, None], 0)  # 全接受时保留目标模型的奖励分布。
    weights.sub_(q).clamp_min_(0)
    # multinomial 支持未归一化的非负权重。
    last = torch.multinomial(weights, 1)
    output = draft.new_full((batch, k + 1), -1)
    output[:, :k] = torch.where(torch.arange(k, device=draft.device) < end[:, None], draft, -1)
    output.scatter_(1, end[:, None], last)
    return output, accepted
