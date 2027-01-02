"""通过 /generate 的逐 token SSE 流测量真实 HTTP 客户端延迟和吞吐量。"""

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import anyio
import httpx

from bench_online import calculate_metrics, summarize_latencies


DEFAULT_PROMPT = "1, 2, 3, 4, 5, 6, 7, 8, "


def server_timings(header: str) -> dict:
    """旧服务没有 Server-Timing，缺失值不参与分位数统计。"""
    result = {}
    for part in header.split(","):
        name, _, value = part.strip().partition(";dur=")
        if name in ("queue", "engine") and value:
            try:
                ms = float(value)
            except ValueError:
                continue
            if math.isfinite(ms) and ms >= 0:
                result[name] = ms
    return result


async def read_stream(response, row, now_ms):
    """原生协议每帧只有一个 data 行。即使 text 是空串，也按 token 事件计时。"""
    row["status"] = response.status_code
    if response.status_code != 200:
        await response.aread()
        try:
            code = response.json().get("code")
        except (ValueError, AttributeError):
            code = None
        return (code if isinstance(code, str) and code and code != "completed"
                else f"http_{response.status_code}")

    row.update(server_timings(response.headers.get("server-timing", "")))
    times = row["token_times"]
    request_id = response.headers.get("x-request-id")
    event = None
    finished = False
    async for line in response.aiter_lines():
        if finished and line:
            return "invalid_stream"
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            received = now_ms()
            data = json.loads(line[5:])
            if not isinstance(data, dict) or not request_id or data.get("request_id") != request_id:
                return "invalid_stream"
            if event == "token" and data.get("index") == len(times) and type(data.get("token_id")) is int:
                times.append(received)
            elif event == "error":
                code = data.get("code")
                return code if isinstance(code, str) and code and code != "completed" else "stream_error"
            elif (event == "done" and times and data.get("output_tokens") == len(times)
                  and data.get("finish_reason") in ("stop", "length")):
                row["finish_reason"] = data["finish_reason"]
                # 继续读取 HTTP 结束包，让连接池在下一条请求复用连接。
                finished = True
            else:
                return "invalid_stream"
            event = None
    return "completed" if finished else "incomplete_stream"


async def run_round(client, prompts, *, rate, concurrency, max_tokens, timeout):
    """按绝对时刻计划到达。达到客户端并发上限后，排队时间仍算入用户延迟。"""
    slots = asyncio.Semaphore(concurrency)
    start = perf_counter()

    def now_ms():
        return (perf_counter() - start) * 1000

    async def request(i, prompt):
        arrival = i * 1000 / rate if rate else 0.0
        delay = arrival - now_ms()
        if delay > 0:
            await asyncio.sleep(delay / 1000)
        async with slots:
            row = dict(index=i, arrival_ms=arrival, sent_ms=now_ms(), token_times=[])
            body = dict(prompt=prompt, temperature=0, max_tokens=max_tokens, stream=True)
            try:
                with anyio.fail_after(timeout):
                    async with client.stream("POST", "/generate", json=body) as response:
                        row["outcome"] = await read_stream(response, row, now_ms)
            except (TimeoutError, httpx.TimeoutException):
                row["outcome"] = "client_timeout"
            except httpx.HTTPError:
                row["outcome"] = "transport_error"
            except (ValueError, KeyError):
                row["outcome"] = "invalid_stream"
            row["finish_ms"] = now_ms()
            return row

    return await asyncio.gather(*(request(i, prompt) for i, prompt in enumerate(prompts)))


def summarize_http(rows):
    # 吞吐按整轮墙钟时间计算。超时前的零散 token 不算作成功交付。
    duration = max(r["finish_ms"] for r in rows) - min(r["arrival_ms"] for r in rows)
    good = [r for r in rows if r["outcome"] == "completed"]
    tokens = sum(len(r["token_times"]) for r in good)
    metrics = [calculate_metrics(r["arrival_ms"], r["token_times"]) for r in good]
    samples = {
        "client_wait": [r["sent_ms"] - r["arrival_ms"] for r in rows],
        "queue": [r["queue"] for r in good if "queue" in r],
        "engine": [r["engine"] for r in good if "engine" in r],
        "ttft": [m["ttft"] for m in metrics],
        "tpot": [m["tpot"] for m in metrics if m["tpot"] is not None],
        "itl": [gap for m in metrics for gap in m["itl"]],
        "e2e": [r["finish_ms"] - r["arrival_ms"] for r in good],
    }
    return {
        "requests": len(rows), "completed": len(good),
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
        "duration_ms": duration, "output_tokens": tokens,
        "completed_rps": len(good) * 1000 / duration,
        "throughput_tok_s": tokens * 1000 / duration,
        "latency_ms": summarize_latencies(samples),
    }


def print_result(rate, summary):
    def fmt(name, percentile="p95"):
        stats = summary["latency_ms"][name]
        return f"{stats[percentile]:.2f}" if stats else "-"

    count = f"{summary['completed']}/{summary['requests']}"
    print(f"{rate or '突发':>6} {count:>9} {summary['completed_rps']:8.2f} {summary['throughput_tok_s']:9.1f}"
          f" {fmt('client_wait'):>8} {fmt('queue'):>8} {fmt('engine'):>8} {fmt('ttft'):>9}"
          f" {fmt('ttft', 'p99'):>9} {fmt('tpot'):>8} {fmt('e2e', 'p99'):>9}", flush=True)
    if summary["completed"] < summary["requests"]:
        print("请求结果", summary["outcomes"], flush=True)


def load_prompts(path):
    if not path:
        return [DEFAULT_PROMPT]
    # JSONL 每行是一个字符串，可以保留聊天模板中的换行和空格。
    with path.open(encoding="utf-8") as f:
        prompts = [json.loads(line) if path.suffix == ".jsonl" else line.rstrip("\n")
                   for line in f if line.strip()]
    if not prompts or not all(isinstance(text, str) and text for text in prompts):
        raise ValueError("提示词文件必须包含非空字符串")
    return prompts


async def benchmark(args):
    prompts = load_prompts(args.prompts)
    workload = [prompts[i % len(prompts)] for i in range(args.requests)]
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    config = dict(concurrency=args.concurrency, max_tokens=args.max_tokens, timeout=args.timeout)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=None, limits=limits, trust_env=False) as client:
        info = await client.get("/metrics", timeout=args.timeout)
        info.raise_for_status()
        settings = info.json()["limits"]
        print("服务设置", settings)
        if args.warmup:
            warm = await run_round(client, [DEFAULT_PROMPT] * args.warmup, rate=0, **config)
            if any(r["outcome"] != "completed" for r in warm):
                raise RuntimeError(f"预热失败，请检查服务和负载参数 {summarize_http(warm)['outcomes']}")
        print(" 到达/s  成功/总数   完成/s     tok/s 客户端95   排队95   引擎95   TTFT95   TTFT99   TPOT95    E2E99 (ms)")
        report = dict(config={**config, "warmup": args.warmup, "requests": args.requests,
                              "prompts": "file" if args.prompts else "default", "prompt_count": len(prompts)},
                      limits=settings, rounds=[])
        for rate in args.rates:
            rows = await run_round(client, workload, rate=rate, **config)
            summary = summarize_http(rows)
            print_result(rate, summary)
            report["rounds"].append(dict(rate=rate, summary=summary, requests=rows))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=32, help="每轮请求数")
    parser.add_argument("--rates", nargs="+", type=float, default=[5, 10, 0], help="每秒请求数，0 为同时到达")
    parser.add_argument("--concurrency", type=int, default=64, help="客户端同时发出的请求数上限")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=130, help="单次发送至流结束的客户端时限（秒）")
    parser.add_argument("--warmup", type=int, default=2, help="只在首轮前预热，0 跳过")
    parser.add_argument("--prompts", type=Path, help="每行一条文本或 .jsonl 字符串，按顺序循环")
    parser.add_argument("--output", type=Path, help="保存本轮配置、汇总及各请求的时间戳，不保存文本")
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.max_tokens) < 1 or args.warmup < 0:
        parser.error("请求数、并发和输出上限必须为正，预热次数不能为负")
    if not 0 < args.timeout < math.inf or any(not 0 <= rate < math.inf for rate in args.rates):
        parser.error("超时必须是有限正数，到达速率必须是非负有限值")
    try:
        report = asyncio.run(benchmark(args))
    except (ValueError, httpx.HTTPError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not any(r["summary"]["completed"] for r in report["rounds"]):
        raise SystemExit("没有成功的请求，请检查服务状态和请求参数")


if __name__ == "__main__":
    main()
