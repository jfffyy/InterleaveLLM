"""用同一批随机小缓存负载对照三种调度策略，只替换时钟和采样结果。"""
import argparse
from random import Random
from unittest.mock import patch

from nanovllm import SamplingParams
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence


def run_trial(seed, policy):
    rng = Random(seed)
    blocks = rng.choice([3, 4, 6, 12, 20])
    with patch.object(Config, "__post_init__", return_value=None):
        cfg = Config("", scheduling_policy=policy, num_kvcache_blocks=blocks,
                     max_num_seqs=rng.choice([1, 2, 3, 5, 8]),
                     max_num_batched_tokens=rng.choice([64, 256, 511, 1024]),
                     enable_kv_reservation=bool(seed % 2),
                     prefill_burst_threshold=rng.choice([1, 2, 4]))
    scheduler = Scheduler(cfg)
    requests = [Sequence([i+1]*rng.choice([64, 128, 255, 256, 257, 511]),
                         SamplingParams(max_tokens=rng.choice([1, 2, 4, 8]), ignore_eos=True))
                for i in range(10)]
    arrivals = sorted([0] + [rng.randrange(16) for _ in requests[1:]])
    now = 0.0
    pending = 0
    with patch("nanovllm.engine.scheduler.monotonic", lambda: now):
        for step in range(350):
            while pending < len(requests) and arrivals[pending] <= step:
                scheduler.add(requests[pending])
                pending += 1
            if scheduler.is_finished() and pending == len(requests):
                break
            now += rng.random()*.08
            if scheduler.is_finished():
                continue
            seqs, plan = scheduler.schedule(decode_first=True)
            scheduler.postprocess(seqs, [42 if item.needs_sample else None for item in plan.items], plan)
        else:
            raise AssertionError("队列在 350 轮内未排空")
    if any(not s.is_finished or s.num_completion_tokens != s.max_tokens for s in requests):
        raise AssertionError("请求未正确完成")
    pool = scheduler.block_manager
    if len(pool.free_block_ids) != blocks or pool.used_block_ids or any(b.ref_count for b in pool.blocks):
        raise AssertionError("请求结束后仍有 KV 块未释放")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=2000)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("至少运行一次")
    for policy in ("static", "adaptive", "latency"):
        for seed in range(args.trials):
            try:
                run_trial(seed, policy)
            except Exception as exc:
                raise RuntimeError(f"调度策略 {policy} 在种子 {seed} 失败") from exc
        print(policy, args.trials, "passed", flush=True)
