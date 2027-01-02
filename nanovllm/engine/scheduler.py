from collections import Counter, deque
from dataclasses import dataclass
from time import monotonic

from nanovllm.config import Config
from nanovllm.engine.block_manager import AllocationStatus, BlockManager, PendingPrefixes
from nanovllm.engine.sequence import SampleResult, Sequence, SequenceStatus
from nanovllm.engine.speculative_controller import SpeculativeController


@dataclass(frozen=True)
class StepItem:
    """描述单个请求在当前调度轮次中的执行任务。"""

    seq_id: int         # 请求唯一编号
    start: int          # 本轮计算的起始位置
    count: int          # 本轮计算的 token 数量
    is_decode: bool     # 是否属于 Decode 阶段
    needs_sample: bool  # 本轮结束后是否需要采样


@dataclass(frozen=True)
class StepPlan:
    """描述当前调度轮次中整个 batch 的执行计划。"""

    items: tuple[StepItem, ...]
    copy_tasks: tuple[tuple[int, int, int], ...] = ()
    speculative_k: int = 0  # 纯 Decode 中每个请求额外验证的候选数
    speculative_limit: int | None = None  # 仅自适应纯 Decode 记录本轮可用上限，0 也需要反馈
    lazy_draft_prefill: bool = False
    draft_chunks: tuple[tuple[int, int, int], ...] = ()  # 请求下标、起点、终点（不含）
    draft_starts: tuple[int, ...] = ()  # 分段补算后，本轮首个候选的输入起点

    @property
    def prefill_tokens(self) -> int:
        """本轮 Prefill 的 token 总数。"""
        return sum(
            item.count for item in self.items
            if not item.is_decode
        )

    @property
    def decode_tokens(self) -> int:
        """本轮 Decode 的 token 总数。"""
        return sum(
            item.count + self.speculative_k for item in self.items
            if item.is_decode
        )

    @property
    def total_tokens(self) -> int:
        """本轮调度的 token 总数。"""
        return self.decode_tokens + self.prefill_tokens

    def get_sample_indices(self) -> tuple[list[int], list[int]]:
        """普通采样取每条请求的最后一行，投机验证需要逐行预测。"""
        if self.speculative_k:
            width = self.speculative_k + 1
            return [i for i in range(len(self.items)) for _ in range(width)], list(range(self.total_tokens))
        seq_indices = []
        token_indices = []
        offset = 0

        for i, item in enumerate(self.items):
            offset += item.count

            if item.needs_sample:
                seq_indices.append(i)
                token_indices.append(offset - 1)

        return seq_indices, token_indices

class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.enable_kv_reservation = config.enable_kv_reservation
        self.prefix_sharing = config.prefix_sharing
        self.speculative_k = config.speculative_k if getattr(config, "draft_model", None) else 0
        self.lazy_draft_prefill = bool(self.speculative_k and config.lazy_draft_prefill)
        self.speculative_controller = (
            SpeculativeController(self.speculative_k)
            if self.speculative_k and config.speculative_policy == "adaptive" else None
        )
        self.max_model_len = getattr(config, "max_model_len", 0)
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size,
                                          lazy_draft_prefill=self.lazy_draft_prefill)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.max_skips = 3
        self.policy = getattr(config, "scheduling_policy", "static")
        self.stats = Counter()
        self._last_action = ""
        if self.policy != "static":
            self.burst_threshold = config.prefill_burst_threshold
            self.ttft_target = config.ttft_target_ms / 1000
            self.itl_target = config.itl_target_ms / 1000

    def is_finished(self):
        return not self.waiting and not self.running

    def cancel(self, seq: Sequence) -> bool:
        """只能在两次 step 之间调用。分块 Prefill 中的等待请求也可能持有 KV 页。"""
        if seq.is_finished:
            return False
        queue = self.running if seq.status == SequenceStatus.RUNNING else self.waiting
        queue.remove(seq)
        self.block_manager.deallocate(seq)
        seq.num_scheduled_tokens = 0
        seq.status = SequenceStatus.FINISHED
        return True

    def add(self, seq: Sequence):
        if self.speculative_k and (type(seq.max_tokens) is not int or seq.max_tokens < 1):
            raise ValueError("投机请求的 max_tokens 必须为正整数")
        if self.speculative_k and len(seq) + seq.max_tokens - 1 > self.max_model_len:
            raise ValueError("投机请求的输入和生成预算超出 max_model_len")
        if self.policy == "latency":
            seq.enqueued_at = monotonic()
        self.waiting.append(seq)

    def _decide(self) -> str:
        """积压时插入一轮 Prefill，延迟模式还会给已超时的 Decode 单独一轮。"""
        if not self.running or not self.waiting:
            return "mixed"
        can_burst = (len(self.running) <= self.max_num_seqs
                     and self._last_action not in ("burst", "ttft"))
        if self.policy == "latency":
            now = monotonic()
            # Decode 执行后排到队尾，队首是最久没有得到输出的请求。
            if self._last_action != "itl" and now - self.running[0].last_token_at >= self.itl_target:
                return "itl"
            head = self.waiting[0]
            since = head.last_token_at if head.num_completion_tokens else head.enqueued_at
            if can_burst and now - since >= self.ttft_target:
                return "ttft"
        if can_burst and len(self.waiting) >= self.burst_threshold:
            return "burst"
        return "mixed"

    def _build_plan(self, seqs: list[Sequence],copy_tasks: list[tuple[int, int, int]]) -> StepPlan:
        """根据本轮选中的请求生成调度计划。"""
        items = []

        for seq in seqs:
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens
            assert 0 <= start < start + count <= seq.num_tokens, "Token 计算范围越界"
            item = StepItem(
                seq_id=seq.seq_id,
                start=start,
                count=count,
                is_decode=not seq.is_prefill,
                needs_sample=start + count == seq.num_tokens
            )

            items.append(item)

        k = 0
        limit = None
        draft_chunks = draft_starts = ()
        if self.speculative_k and all(item.is_decode for item in items):
            # 保留一个位置给修正或奖励 token。草稿模型还可能需要补算上轮落后的尾部。
            k = min(self.speculative_k, self.max_num_batched_tokens // len(seqs) - 1,
                    min(s.max_tokens - s.num_completion_tokens - 1 for s in seqs))
            if (not self.lazy_draft_prefill
                    and sum(len(s) - s.draft_num_cached_tokens for s in seqs) > self.max_num_batched_tokens):
                k = 0
            if self.speculative_controller is not None:
                limit = k
                k = self.speculative_controller.choose_k(len(seqs), limit)
            if k:
                k = self.block_manager.reserve_lookahead(seqs, k)
            if k and self.lazy_draft_prefill:
                draft_chunks, draft_starts = self.block_manager.plan_draft_prefill(seqs, self.max_num_batched_tokens)
        plan = StepPlan(items=tuple(items), copy_tasks=tuple(copy_tasks), speculative_k=k,
                        speculative_limit=limit, lazy_draft_prefill=self.lazy_draft_prefill,
                        draft_chunks=draft_chunks, draft_starts=draft_starts)
        # 检查请求是否重复
        seq_ids = [item.seq_id for item in plan.items]
        assert len(set(seq_ids)) == len(seq_ids), "存在重复调度的请求"
        # 检查 Token 总预算
        assert plan.total_tokens <= self.max_num_batched_tokens, "超过 Token 预算"
        # 检查最大并发数
        assert len(plan.items) <= self.max_num_seqs, "超过最大请求数量"
        return plan

    def schedule(self, *, decode_first: bool = False) -> tuple[list[Sequence], StepPlan]:
        """默认优先处理 Prefill。Decode 优先模式可在同一计划中安排两种任务。"""
        if self.is_finished():
            raise RuntimeError("调度队列为空")
        if self.max_num_batched_tokens < 1 or self.max_num_seqs < 1:
            raise ValueError("Token 预算和最大并发数必须大于 0")
        copy_tasks: list[tuple[int, int, int]] = []
        action = self._decide() if self.policy != "static" else ""
        if action in ("burst", "ttft"):
            # 本轮只接纳输入，给暂缓的 Decode 保留下一次追加所需的 KV 块。
            reserved = 0
            if self.enable_kv_reservation:
                reserved = sum(len(s) % self.block_size == 1 or self.block_manager.needs_cow(s)
                               for s in self.running)
            scheduled_seqs = self._schedule_prefill(
                self.max_num_batched_tokens, self.max_num_seqs, reserved_blocks=reserved,
            )
            if not scheduled_seqs:
                action = "blocked"
                scheduled_seqs, copy_tasks = self._schedule_decode()
                if not scheduled_seqs:
                    # 最后一条 Decode 可能也被抢占。重新检查释放后的 KV，
                    # 允许越过暂时放不下的队首，继续已有物理页的分块输入。
                    scheduled_seqs = self._schedule_prefill(
                        self.max_num_batched_tokens, self.max_num_seqs,
                        allow_partial_after_first=True, skip_blocked=True,
                    )
        elif decode_first or action:
            scheduled_seqs, copy_tasks = self._schedule_decode(protect_prefill=action != "itl")
            num_decode = len(scheduled_seqs)
            token_budget = self.max_num_batched_tokens - num_decode
            seq_budget = self.max_num_seqs - num_decode
            # 本轮 Decode 已按需分配块。只有准备接纳 Prefill 时才需要考虑下一轮。
            if action == "itl" and scheduled_seqs:
                self.waiting[0].num_skipped += 1
            elif self.waiting and token_budget > 0 and seq_budget > 0:
                reserved_blocks = 0
                if self.enable_kv_reservation:
                    reserved_blocks = sum(
                        self.block_manager.need_reserve(seq) for seq in scheduled_seqs
                    )
                prefill_seqs = self._schedule_prefill(
                    token_budget, seq_budget,
                    allow_partial_after_first=True,
                    skip_blocked=True,
                    reserved_blocks=reserved_blocks,
                )
                scheduled_seqs.extend(prefill_seqs)
            elif self.waiting:
                # Decode 用完本轮预算时，队首也在等待，但不会进入 Prefill 循环。
                self.waiting[0].num_skipped += 1
        else:
            scheduled_seqs = self._schedule_prefill(
                self.max_num_batched_tokens,
                self.max_num_seqs,
            )
            if not scheduled_seqs:
                scheduled_seqs,copy_tasks = self._schedule_decode()

        if not scheduled_seqs:
            total = len(self.block_manager.blocks)
            if self.waiting and self.waiting[0].num_blocks > total:
                seq = self.waiting[0]
                raise RuntimeError(
                    f"请求 {seq.seq_id} 需要 {seq.num_blocks} 个 KV 块，缓存池只有 {total} 个"
                )
            raise RuntimeError(
                f"本轮无法调度，可用 KV 块 {len(self.block_manager.free_block_ids)}/{total}，"
                f"Token 预算 {self.max_num_batched_tokens}，并发上限 {self.max_num_seqs}"
            )
        plan = self._build_plan(scheduled_seqs, copy_tasks)
        if action:
            self._last_action = action
            self.stats[action] += 1
        return scheduled_seqs, plan

    def _schedule_prefill(
        self,
        token_budget: int,
        seq_budget: int,
        *,
        allow_partial_after_first: bool = False,
        skip_blocked: bool = False,
        reserved_blocks: int = 0,
    ) -> list[Sequence]:
        scheduled_seqs = []
        num_batched_tokens = 0
        skipped: deque[Sequence] = deque()

        # 只在本轮有效。按逻辑块位置和链式哈希查找，再核对 token 内容。
        pending_prefixes: PendingPrefixes | None = {} if self.prefix_sharing != "off" else None
        while self.waiting and len(scheduled_seqs) < seq_budget:
            seq = self.waiting[0]
            remaining = token_budget - num_batched_tokens
            if remaining <= 0:
                break
            cached_block_ids = None
            if not seq.block_table:
                cached_block_ids = self.block_manager.can_allocate(
                    seq, reserved_blocks=reserved_blocks, remaining=remaining,
                    pending_prefixes=pending_prefixes,
                    share_pending=self.prefix_sharing == "in_batch",
                )
                if cached_block_ids is AllocationStatus.WAIT_FOR_PREFIX:
                    # 等待前缀不计入 KV 不足的跳过次数，继续检查后面的独立请求。
                    skipped.append(self.waiting.popleft())
                    continue
                if cached_block_ids is None:
                    if not skip_blocked:
                        break
                    # 暂缓接纳新请求，等正在运行的请求释放 KV。
                    if (
                        seq.num_skipped >= self.max_skips
                        and self.running
                        and seq.num_blocks <= len(self.block_manager.blocks)
                    ):
                        break
                    seq.num_skipped += 1
                    skipped.append(self.waiting.popleft())
                    continue
                num_tokens = seq.num_tokens - len(cached_block_ids) * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if not allow_partial_after_first and scheduled_seqs and remaining < num_tokens:
                break
            if cached_block_ids is not None:
                self.block_manager.allocate(seq, cached_block_ids)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            seq.num_skipped = 0
            scheduled_seqs.append(seq)
            # 先确定写入者已入选，再登记它本轮能写满的块。读取者不会重复登记共享部分。
            if (
                pending_prefixes is not None and self.waiting
                and num_batched_tokens < token_budget and len(scheduled_seqs) < seq_budget
            ):
                for i, h, _ in self.block_manager.completed_blocks(seq):
                    pending_prefixes[i, h] = seq
        self.waiting.extendleft(reversed(skipped))
        return scheduled_seqs

    def _schedule_decode(self, *, protect_prefill: bool = False) -> tuple[list[Sequence], list[tuple[int, int, int]]]:
        """选择本轮需要执行 Decode 的请求。"""
        scheduled_seqs = []
        copy_tasks: list[tuple[int, int, int]] = []
        # 每个 Decode 请求占用一个 token 和一个并发名额。
        decode_limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        while self.running and len(scheduled_seqs) < decode_limit:
            # 前面的 Decode 可能分配了新块，留出最后一个位置前要再看 KV 是否够用。
            if protect_prefill and self.waiting and len(scheduled_seqs) == decode_limit - 1:
                head = self.waiting[0]
                if head.num_skipped >= self.max_skips and (
                    head.block_table or self.block_manager.can_allocate(head) is not None
                ):
                    break
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                copy_task = self.block_manager.may_append(seq)
                if copy_task is not None:
                    copy_tasks.append(copy_task)
                scheduled_seqs.append(seq)
        if self.policy == "latency":
            self.running.extend(scheduled_seqs)
        else:
            self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, copy_tasks

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def abort_step(self, seqs: list[Sequence]):
        """前向失败时整批撤销引用，保留已生成的 token，重试时从有效缓存重新查找。"""
        for seq in reversed(seqs):
            queue = self.running if seq.status == SequenceStatus.RUNNING else self.waiting
            queue.remove(seq)
            seq.num_scheduled_tokens = 0
            self.preempt(seq)

    def _append_sample(self, seq: Sequence, token_id: int, finished: list[Sequence]):
        seq.append_token(token_id)
        if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
            seq.status = SequenceStatus.FINISHED
            self.block_manager.deallocate(seq)
            self.running.remove(seq)
            finished.append(seq)

    def _commit_speculative(self, seq: Sequence, tokens: list[int], k: int, finished: list[Sequence]):
        """同一请求的连续输出，区别于首次 Prefill 的 n 条候选回答。"""
        if not seq.ignore_eos and self.eos in tokens:
            tokens = tokens[:tokens.index(self.eos) + 1]
        # 目标模型已计算 X 和接受前缀。全接受时，草稿模型少算最后一个候选。
        target_end = seq.num_cached_tokens + len(tokens)
        draft_end = min(target_end, seq.num_cached_tokens + k)
        for token in tokens[:-1]:
            seq.append_token(token)
        if self.lazy_draft_prefill:
            self.block_manager.hash_blocks(seq, ready=(seq.num_cached_tokens, target_end))
            self.block_manager.mark_draft_ready(seq, draft_end)
        else:
            self.block_manager.hash_blocks(seq, ready=(seq.draft_num_cached_tokens, draft_end))
        seq.num_cached_tokens = target_end
        seq.draft_num_cached_tokens = draft_end
        seq.num_scheduled_tokens = 0
        self.block_manager.release_tail(seq, target_end)
        self.stats["draft_tokens"] += k
        self.stats["speculative_outputs"] += len(tokens)
        self._append_sample(seq, tokens[-1], finished)

    def postprocess(
        self, seqs: list[Sequence], token_ids: list[SampleResult], plan: StepPlan,
    ) -> list[Sequence]:
        """返回本轮结束的全部请求，包括首个 token 就结束的子请求。"""
        finished = []
        completed_at = monotonic() if self.policy == "latency" else 0.0
        if plan.speculative_k:
            self.stats["speculative_steps"] += 1
            self.stats["speculative_rows"] += len(seqs)
            starts = plan.draft_starts or tuple(s.draft_num_cached_tokens for s in seqs)
            self.stats["draft_backfill_tokens"] += (
                sum(end - start for _, start, end in plan.draft_chunks)
                + sum(s.num_cached_tokens - start for s, start in zip(seqs, starts))
            )
        for seq, sample, item in zip(seqs, token_ids, plan.items, strict=True):
            assert seq.seq_id == item.seq_id
            assert seq.num_cached_tokens == item.start
            assert seq.num_scheduled_tokens == item.count
            if plan.speculative_k:
                assert isinstance(sample, list) and 1 <= len(sample) <= plan.speculative_k + 1
                seq.last_token_at = completed_at
                self._commit_speculative(seq, sample, plan.speculative_k, finished)
                continue
            # 混合批次或 k=0 的 Decode 只推进目标模型，草稿模型下次再补算。
            if not self.speculative_k or self.lazy_draft_prefill or not item.is_decode:
                self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            if self.speculative_k and not item.is_decode:
                if self.lazy_draft_prefill:
                    self.stats["draft_deferred_tokens"] += item.count
                else:
                    self.stats["draft_prefill_tokens"] += item.count
                    seq.draft_num_cached_tokens = seq.num_cached_tokens
            seq.num_scheduled_tokens = 0
            if not item.needs_sample:
                continue
            assert sample is not None
            if self.policy == "latency":
                seq.last_token_at = completed_at
            if isinstance(sample, int):
                self._append_sample(seq, sample, finished)
                continue

            # 先共享整个 Prompt，再分别追加首 token。父请求可能立即遇到 EOS。
            assert len(sample) == seq.num_samples and seq.num_completion_tokens == 0
            branches = [seq]
            for _ in range(len(sample) - 1):
                child = seq.new_branch()
                child.enqueued_at = seq.enqueued_at
                child.last_token_at = seq.last_token_at
                self.block_manager.fork(seq, child)
                child.status = SequenceStatus.RUNNING
                self.running.append(child)
                branches.append(child)
            for branch, token_id in zip(branches, sample, strict=True):
                self._append_sample(branch, token_id, finished)
        return finished
