"""单卡双模型解码。候选只存在于 GPU 和临时 KV 槽中，调度器只收到已验证的输出。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from nanovllm.engine.sequence import Sequence
from nanovllm.kernels.speculative import verify_tokens
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import get_context, reset_context, set_context

if TYPE_CHECKING:
    from nanovllm.config import Config
    from nanovllm.engine.model_runner import ModelRunner


# 限制同时展开的词表行数，避免 B * (k+1) * vocab 在大并发下耗尽显存。
_MAX_ROWS = 128
# k 最小为 1，任意一次验证的请求数不会超过这个上限。
MAX_DRAFT_BATCH = _MAX_ROWS // 2


def verification_workspace(config: Config) -> int:
    rows = min(_MAX_ROWS, config.max_num_seqs * (config.speculative_k + 1),
               config.max_num_batched_tokens)
    # 按需要排序的路径估算 BF16 logits、FP32 概率、掩码、int64 索引和排序临时张量。
    return rows * config.hf_config.vocab_size * 48


def _probabilities(logits: torch.Tensor, params, steps: int = 1) -> torch.Tensor:
    """和原采样器使用相同的温度及过滤规则。验证时每个请求对应连续的 steps 行。"""
    temperatures, top_ks, top_ps, max_top_k = params
    if steps > 1:
        temperatures = temperatures.repeat_interleave(steps)
        if top_ks is not None:
            top_ks = top_ks.repeat_interleave(steps)
        if top_ps is not None:
            top_ps = top_ps.repeat_interleave(steps)
    scaled = logits.float() / temperatures.clamp_min(1e-5)[:, None]
    if top_ks is None and top_ps is None:
        probs = scaled.softmax(-1)
    else:
        filtered, indices = Sampler.filtered_probs(scaled, top_ks, top_ps, max_top_k)
        probs = torch.zeros_like(scaled).scatter_(1, indices, filtered)
    # 混合了随机和贪心请求时，后者使用独热分布。
    greedy = logits.argmax(-1, keepdim=True)
    zeros = (temperatures == 0)[:, None]
    probs.masked_fill_(zeros, 0)
    probs.scatter_(1, greedy, torch.where(zeros, 1., probs.gather(1, greedy)))
    return probs


def _verify_greedy(draft: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """首个不匹配位置保留目标 token，其后的结果全部丢弃。全接受则保留奖励 token。"""
    matches = (draft == target[:, :-1]).cumprod(1)
    output = target.clone()
    output[:, 1:].masked_fill_(matches == 0, -1)
    return output


def _catch_up_draft(runner, graph, ids, positions, last, tables):
    """全接受的请求还欠一个 KV。其余请求用 -1 槽占位，跳过 KV 写入。"""
    ctx = get_context()
    need = last > ctx.cu_seqlens_q[:-1]
    prev = last - need.int()
    slots = ctx.slot_mapping[prev].masked_fill_(~need, -1)
    pos = positions[prev]
    lengths = (pos.int() + 1).masked_fill_(~need, 0)
    set_context(False, slot_mapping=slots, context_lens=lengths, block_tables=tables)
    runner.replay_decode(graph, ids[prev], pos, draft=True)


def _run_batch(runner: ModelRunner, seqs: list[Sequence], k: int, starts: tuple[int, ...]) -> torch.Tensor:
    mark = runner.speculative_mark
    if mark is not None:
        mark("start")
    batch = len(seqs)
    width = k + 1
    greedy = all(s.temperature == 0 for s in seqs)
    params = None if greedy else runner.prepare_sample(seqs)

    # 第一次前向补齐草稿模型尚未计算的尾部，含上一轮全接受时落后的那个候选。
    ranges = [(start, len(seq)) for start, seq in zip(starts, seqs, strict=True)] if starts else None
    ids, positions = runner.prepare_prefill(seqs, draft_decode=True, draft_ranges=ranges)
    context = get_context()
    last = context.cu_seqlens_q[1:] - 1
    current = ids[last]
    tables = context.block_tables
    if tables is None:
        tables = runner.prepare_block_tables(seqs)
    # 第 0 列是上轮已确认的 X，后 k 列是本轮候选。两个模型共享槽号。
    pos = positions[last, None] + torch.arange(width, device=ids.device)
    pages = tables.gather(1, pos // runner.block_size)
    slots = (pages * runner.block_size + pos % runner.block_size).int()
    proposals = []
    distributions = []
    if mark is not None:
        mark("prepare")
    graph = None if runner.enforce_eager else runner._decode_graph(batch, tables.size(1), draft=True)
    # 普通轮缺 1 或 2 个 token，超过 2 个时首步保留变长 Prefill，后续仍可重放。
    graph_first = graph is not None and context.max_seqlen_q <= 2
    if graph_first and context.max_seqlen_q == 2:
        _catch_up_draft(runner, graph, ids, positions, last, tables)
    for i in range(k):
        if i or graph_first:
            ids = proposals[-1] if i else current
            positions = pos[:, i].contiguous()
            set_context(False, slot_mapping=slots[:, i].contiguous(),
                        context_lens=positions.int() + 1, block_tables=tables)
        if graph is not None and (i or graph_first):
            hidden = runner.replay_decode(graph, ids, positions, draft=True)
        else:
            hidden = runner.draft_model(ids, positions)
        logits = runner.draft_model.compute_logits(hidden)
        if greedy:
            proposals.append(logits.argmax(-1))
        else:
            probs = _probabilities(logits, params)
            distributions.append(probs)
            proposals.append(torch.multinomial(probs, 1).squeeze(1))
        if mark is not None:
            mark("draft_first" if i == 0 else "draft_next")

    # 验证前向相当于一次带历史的短 Prefill。需要全部 width 行 logits。
    inputs = torch.stack([current, *proposals], dim=1)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=ids.device) * width
    cu_k = torch.zeros_like(cu_q)
    cu_k[1:] = (pos[:, -1] + 1).cumsum(0, dtype=torch.int32)
    set_context(True, cu_q, cu_k, width, max(map(len, seqs)) + k, slots.flatten(),
                block_tables=tables, sample_token_indices=torch.arange(batch * width, device=ids.device))
    logits = runner.model.compute_logits(runner.model(inputs.flatten(), pos.flatten()))
    if mark is not None:
        mark("target")
    draft = inputs[:, 1:].contiguous()
    if greedy:
        output = _verify_greedy(draft, logits.argmax(-1).view(batch, width))
    else:
        p = _probabilities(logits, params, width).view(batch, width, -1)
        q = torch.stack(distributions, dim=1)
        output, _ = verify_tokens(draft, p, q)
    if mark is not None:
        mark("verify")
    return output


@torch.inference_mode()
def run_speculative(
    runner: ModelRunner, seqs: list[Sequence], k: int,
    draft_chunks: tuple[tuple[int, int, int], ...] = (), draft_starts: tuple[int, ...] = (),
) -> list[list[int]]:
    """按显存预算切分验证批次。整轮只在返回已确认 token 时同步一次。"""
    size = _MAX_ROWS // (k + 1)
    try:
        # 共享整页和超出首步预算的历史只写 KV，不计算词表 logits。
        for row, start, end in draft_chunks:
            runner.draft_model(*runner.prepare_prefill([seqs[row]], draft_ranges=[(start, end)]))
        # 每个微批要同时容纳验证 logits 和草稿首步的变长输入。
        chunks = []
        begin = tokens = 0
        budget = runner.config.max_num_batched_tokens
        for i, seq in enumerate(seqs):
            start = draft_starts[i] if draft_starts else seq.draft_num_cached_tokens
            count = len(seq) - start
            if i - begin == size or tokens + count > budget:
                chunks.append(_run_batch(runner, seqs[begin:i], k, draft_starts[begin:i]))
                begin, tokens = i, 0
            tokens += count
        chunks.append(_run_batch(runner, seqs[begin:], k, draft_starts[begin:]))
        rows = torch.cat(chunks).tolist()
        return [[token for token in row if token >= 0] for row in rows]
    finally:
        reset_context()
