"""用同一份 ShareGPT 首轮对话回放 BF16 和 W8A8，准备请求时才需要原始数据。"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory

from bench_online import summarize
from experiments.w8a8_dispatch.bench_graph_engine import CONFIG, save
from experiments.w8a8_dispatch.bench_vllm import MODES, Nano, Official, run_batch

ROOT = Path(".cache/sharegpt")
MAX_LEN = CONFIG["max_model_len"]


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_files(model):
    return {name: digest(model / name) for name in ("tokenizer.json", "tokenizer_config.json")}


def first_turn(record):
    """Vicuna 切分版的 _1 等片段可能在对话中途开始，只取原对话的起始段。"""
    if not isinstance(record, dict):
        return None
    _, sep, suffix = str(record.get("id", "")).rpartition("_")
    if sep and suffix.isdecimal() and int(suffix) != 0:
        return None
    chat = record.get("conversations")
    if not isinstance(chat, list) or len(chat) < 2:
        return None
    for msg, role in zip(chat[:2], ("human", "gpt")):
        if not isinstance(msg, dict) or msg.get("from") != role:
            return None
        if not isinstance(msg.get("value"), str) or not msg["value"].strip():
            return None
    return chat[0]["value"], chat[1]["value"]


def sample(records, tokenizer, *, seed, warmup, requests, rounds):
    """不截断长样本。原回答仅决定生成长度，不作为模型输入。"""
    if not isinstance(records, list) or min(warmup, requests, rounds) < 1:
        raise ValueError("需要 JSON 数组，预热数、每轮请求数和轮数必须为正")
    indices = list(range(len(records)))
    Random(seed).shuffle(indices)
    needed = warmup + requests * rounds
    selected, seen, skipped = [], set(), Counter()
    for index in indices:
        pair = first_turn(records[index])
        if pair is None:
            skipped["invalid_or_continuation"] += 1
            continue
        question, answer = pair
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        length = len(tokenizer.encode(answer, add_special_tokens=False))
        if not ids or not length or len(ids) + length > MAX_LEN:
            skipped["length"] += 1
            continue
        if tuple(ids) in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(tuple(ids))
        selected.append(dict(prompt=ids, output_tokens=length))
        if len(selected) == needed:
            break
    if len(selected) < needed:
        raise ValueError(f"有效且不重复的对话只有 {len(selected)} 条，需要 {needed} 条")
    return dict(seed=seed, max_len=MAX_LEN, dataset_rows=len(records), skipped=dict(skipped),
                warmup=selected[:warmup],
                batches=[selected[i:i + requests] for i in range(warmup, needed, requests)])


def prepare(args):
    from transformers import AutoTokenizer, __version__
    model = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with args.dataset.open(encoding="utf-8") as f:
        plan = sample(json.load(f), tokenizer, seed=args.seed, warmup=args.warmup,
                      requests=args.requests, rounds=args.rounds)
    plan.update(dataset_sha256=digest(args.dataset), tokenizer=tokenizer_files(model),
                transformers=__version__)
    args.plan.parent.mkdir(parents=True, exist_ok=True)
    args.plan.write_text(json.dumps(plan, separators=(",", ":")), encoding="utf-8")
    print("plan", digest(args.plan), "skipped", plan["skipped"])
    for i, batch in enumerate(plan["batches"], 1):
        print(i, len(batch), sum(len(r["prompt"]) for r in batch), sum(r["output_tokens"] for r in batch))


def validate(plan, model):
    if plan["tokenizer"] != tokenizer_files(model):
        raise ValueError("当前模型的分词器与采样时不一致")
    cfg = json.loads((model / "config.json").read_text())
    if cfg.get("model_type") != "qwen3" or cfg.get("torch_dtype", cfg.get("dtype")) != "bfloat16":
        raise ValueError("需要以 BF16 为基础的 Qwen3 权重")
    if plan["max_len"] != MAX_LEN or not plan["batches"]:
        raise ValueError("上下文上限不匹配或请求集为空")
    seen = set()
    for batch in [plan["warmup"], *plan["batches"]]:
        if not batch:
            raise ValueError("请求批次为空")
        for row in batch:
            ids, n = row["prompt"], row["output_tokens"]
            if (not ids or type(n) is not int or n < 1 or len(ids) + n > MAX_LEN
                    or any(type(t) is not int or not 0 <= t < cfg["vocab_size"] for t in ids)):
                raise ValueError("请求包含无效 token 或长度")
            if tuple(ids) in seen:
                raise ValueError("预热与各轮请求必须互不重复")
            seen.add(tuple(ids))


def measure(client, mode, plan, plan_id, out):
    import torch
    out.mkdir(parents=True, exist_ok=True)
    info = dict(client.info, plan_sha256=plan_id, torch=str(torch.__version__),
                cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    results = []
    for i, batch in enumerate([plan["warmup"], *plan["batches"]]):
        client.reset()
        torch.manual_seed(plan["seed"] + i)
        prompts = [r["prompt"] for r in batch]
        limits = [r["output_tokens"] for r in batch]
        torch.cuda.synchronize()
        rows = run_batch(client, prompts, limits, {})
        torch.cuda.synchronize()
        if i == 0:
            continue
        stats = summarize(rows)
        latency = stats["latency_ms"]
        result = dict(mode=mode, run=i, plan_sha256=plan_id, requests=len(batch),
                      input_tokens=sum(map(len, prompts)), output_tokens=stats["output_tokens"],
                      duration_ms=stats["duration_ms"], tok_s=stats["throughput_tok_s"],
                      ttft_p50=latency["ttft"]["p50"], ttft_p95=latency["ttft"]["p95"],
                      itl_p95=latency["itl"]["p95"] if latency["itl"] else None,
                      e2e_p95=latency["e2e"]["p95"])
        results.append(result)
        print(mode, i, "tok/s", round(result["tok_s"], 1), "TTFT P95", round(result["ttft_p95"], 1), flush=True)
    if isinstance(client, Nano):
        info["graphs"] = client.engine.graph_stats
    (out / "engine.json").write_text(json.dumps(info, indent=2))
    save(out / "rounds.csv", results)


def compare(out, plan_path, precision):
    """先按逐轮请求清单核对工作量，再计算总吞吐和各轮 P95 的中位数。"""
    raw = plan_path.read_bytes()
    plan_id = sha256(raw).hexdigest()
    batches = json.loads(raw)["batches"]
    official = "vllm" if precision == "bf16" else "vllm-w8a8"
    totals = []
    for mode in (official, precision):
        with (out / mode / "rounds.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or len(rows) != len(batches):
            raise ValueError(f"{mode} 缺少轮次或存在重复轮次")
        for i, (row, batch) in enumerate(zip(rows, batches), 1):
            if (row["mode"] != mode or int(row["run"]) != i or row["plan_sha256"] != plan_id
                    or int(row["requests"]) != len(batch)
                    or int(row["input_tokens"]) != sum(len(r["prompt"]) for r in batch)
                    or int(row["output_tokens"]) != sum(r["output_tokens"] for r in batch)):
                raise ValueError(f"{mode} 第 {i} 轮与请求清单不一致")
        tokens = sum(int(r["output_tokens"]) for r in rows)
        elapsed = sum(float(r["duration_ms"]) for r in rows)
        latency = {}
        for key in ("ttft_p95", "itl_p95", "e2e_p95"):
            values = [float(r[key]) for r in rows if r[key]]
            latency[key] = median(values) if values else None
        totals.append(dict(mode=mode, output_tokens=tokens, duration_ms=elapsed,
                           tok_s=tokens * 1000 / elapsed, **latency))
    save(out / f"{precision}-summary.csv", totals)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare", help="按随机种子从本地 ShareGPT JSON 生成请求清单")
    prep.add_argument("--dataset", type=Path, default=ROOT / "ShareGPT_V3_unfiltered_cleaned_split.json")
    prep.add_argument("--seed", type=int, default=26)
    prep.add_argument("--warmup", type=int, default=8)
    prep.add_argument("--requests", type=int, default=64, help="每轮同时入队的请求数")
    prep.add_argument("--rounds", type=int, default=3)
    summary = commands.add_parser("summary", help="校验两套引擎的工作量并汇总")
    summary.add_argument("--precision", choices=("bf16", "w8a8"), default="w8a8")
    runs = [commands.add_parser(mode) for mode in (*MODES, "vllm-w8a8")]
    for cmd in [prep, *runs]:
        cmd.add_argument("--model", required=True, type=Path)
    for cmd in [summary, *runs]:
        cmd.add_argument("--output", type=Path, default=ROOT)
    for cmd in [prep, summary, *runs]:
        cmd.add_argument("--plan", type=Path, default=ROOT / "requests.json")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args)
        return
    if args.mode == "summary":
        for row in compare(args.output, args.plan, args.precision):
            print(row)
        return

    import torch
    raw = args.plan.read_bytes()
    plan = json.loads(raw)
    validate(plan, args.model)
    torch.manual_seed(plan["seed"])
    # 各引擎进程共用同一份 token ID。项目从空历史开始，禁止载入专项测试的热点图。
    with TemporaryDirectory() as history:
        if args.mode.startswith("vllm"):
            client = Official(str(args.model), w8a8=args.mode == "vllm-w8a8")
        else:
            client = Nano(str(args.model), "auto" if args.mode == "bf16" else "w8a8", history)
        try:
            measure(client, args.mode, plan, sha256(raw).hexdigest(), args.output / args.mode)
        finally:
            client.close()


if __name__ == "__main__":
    main()
