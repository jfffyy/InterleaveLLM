"""V30 workloads using local step APIs. Run each engine in its own environment."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

from bench_online import calculate_metrics, summarize
from experiments.w8a8_dispatch.bench_graph_engine import CONFIG, V30_SCENARIOS, save, train, workload


def projection_kernels(model):
    """启动后检查 vLLM 各层实际使用的 INT8 实现，避免把回退路径计入对照。"""
    from collections import Counter
    return dict(Counter(type(layer.scheme.kernel).__name__ for layer in model.modules()
                        if type(getattr(layer, "scheme", None)).__name__ == "CompressedTensorsW8A8Int8"))


class Official:
    def __init__(self, model, *, w8a8=False, async_scheduling=None):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
        from vllm import SamplingParams, __version__
        from vllm.engine.arg_utils import EngineArgs
        from vllm.inputs.engine import tokens_input
        from vllm.sampling_params import RequestOutputKind
        from vllm.v1.engine.llm_engine import LLMEngine
        self.params = SamplingParams
        self.tokens_input = tokens_input
        self.delta = RequestOutputKind.DELTA
        expected_kernels = 0
        if w8a8:
            config = json.loads((Path(model)/"config.json").read_text())
            if (config.get("quantization_config") or {}).get("quant_method") != "compressed-tensors":
                raise ValueError("请先用 export_w8a8.py 导出用于 vLLM 的权重")
            expected_kernels = 4 * config["num_hidden_layers"]
        opts = dict(CONFIG, model=model, dtype="bfloat16", seed=26, disable_log_stats=True,
                    generation_config="vllm", skip_tokenizer_init=True, enable_prefix_caching=True)
        if async_scheduling is not None:
            opts["async_scheduling"] = async_scheduling
        start = perf_counter()
        self.engine = LLMEngine.from_engine_args(EngineArgs(**opts))
        startup = perf_counter()-start
        cfg = self.engine.vllm_config
        kernels = self.engine.apply_model(projection_kernels)[0] if w8a8 else {}
        if sum(kernels.values()) != expected_kernels or (not w8a8 and cfg.model_config.quantization):
            self.close()
            raise ValueError(f"实际量化方式与测试组不符 {kernels}")
        self.info = dict(engine_version=__version__, config=opts, startup_s=startup,
                         quantization=cfg.model_config.quantization, int8_kernels=kernels,
                         graph_mode=str(cfg.compilation_config.cudagraph_mode),
                         async_scheduling=cfg.scheduler_config.async_scheduling,
                         block_size=cfg.cache_config.block_size,
                         multiprocessing=os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"])

    def reset(self):
        if self.engine.has_unfinished_requests():
            raise AssertionError("vLLM 尚有未完成请求")
        if not self.engine.reset_prefix_cache():
            raise RuntimeError("vLLM 无法清空前缀缓存")

    def prepare(self, limit):
        return self.params(temperature=0.8, top_p=1.0, top_k=-1, max_tokens=limit,
                           ignore_eos=True, detokenize=False, output_kind=self.delta)

    def add(self, i, ids, params):
        self.engine.add_request(str(i), self.tokens_input(ids), params)

    def step(self):
        return [(int(req.request_id), req.outputs[0].token_ids, req.finished)
                for req in self.engine.step()]

    def close(self):
        self.engine.engine_core.shutdown()


class Nano:
    def __init__(self, model, backend, history):
        from nanovllm import LLM, SamplingParams
        from nanovllm.engine.scheduler import Scheduler
        self.scheduler = Scheduler
        self.params = SamplingParams
        self.active = {}
        opts = dict(CONFIG, linear_backend=backend, scheduling_policy="latency",
                    graph_policy="benefit", mixed_graph_bucket_size=32)
        start = perf_counter()
        self.engine = LLM(model, **opts, graph_history_dir=str(history))
        self.info = dict(config=opts, model=model, startup_s=perf_counter()-start,
                         kv_blocks=self.engine.model_runner.config.num_kvcache_blocks,
                         startup_graphs=self.engine.graph_stats)

    def reset(self):
        if self.active or not self.engine.is_finished():
            raise AssertionError("nano-vLLM 尚有未完成请求")
        self.engine.scheduler = self.scheduler(self.engine.model_runner.config)

    def prepare(self, limit):
        return self.params(temperature=0.8, max_tokens=limit, ignore_eos=True)

    def add(self, i, ids, params):
        self.active[i] = self.engine.add_request(ids, params)

    def step(self):
        before = {i: seq.num_completion_tokens for i, seq in self.active.items()}
        self.engine.step()
        updates = []
        for i, length in before.items():
            seq = self.active[i]
            if seq.num_completion_tokens > length:
                if seq.num_completion_tokens != length+1:
                    raise RuntimeError("单步输出超过一个 token")
                updates.append((i, [seq.last_token], seq.is_finished))
            if seq.is_finished:
                del self.active[i]
        return updates

    def close(self):
        self.engine.exit()


def run_batch(client, prompts, limits, timing):
    """只用可见输出时间推进两种引擎，包含排队与 step，不计分词和准备采样参数。"""
    params = [client.prepare(n) for n in limits]
    n = len(prompts)
    arrivals = list(timing.get("arrival_ms", [0]*n))
    gates = timing.get("after_tokens", [0]*n)
    if len(limits) != n or len(arrivals) != n or len(gates) != n or not n:
        raise ValueError("工作量不完整")
    if arrivals != sorted(arrivals) or gates != sorted(gates) or gates[0] or gates[-1] >= limits[0]:
        raise ValueError("到达时间或进度不合法")
    rows = [dict(input_tokens=len(ids), max_tokens=limit, token_times=[])
            for ids, limit in zip(prompts, limits, strict=True)]
    active = set()
    i = 0
    begin = perf_counter()
    while i < n or active:
        while i < n and arrivals[i] <= (perf_counter()-begin)*1000:
            if gates[i]:
                if len(rows[0]["token_times"]) < gates[i]:
                    if 0 not in active:
                        raise RuntimeError("进度驱动请求无法释放")
                    break
                arrivals[i] = rows[0]["token_times"][gates[i]-1]
            rows[i]["arrival_ms"] = arrivals[i]
            client.add(i, prompts[i], params[i])
            active.add(i)
            i += 1
        if not active:
            sleep(max(0, arrivals[i]/1000 - (perf_counter()-begin)))
            continue
        updates = client.step()
        elapsed = (perf_counter()-begin)*1000
        for idx, ids, done in updates:
            if idx not in active or len(ids) > 1:
                raise AssertionError("未按单个 token 增量返回")
            row = rows[idx]
            if ids:
                row["token_times"].append(elapsed)
            if done:
                active.remove(idx)
                if len(row["token_times"]) != limits[idx]:
                    raise AssertionError("输出长度不符")
                row["finish_ms"] = elapsed
    for row in rows:
        row.update(calculate_metrics(row["arrival_ms"], row["token_times"]))
    return rows


def measure(client, mode, out, rounds):
    import torch
    out.mkdir(parents=True, exist_ok=True)
    info = dict(client.info, torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    (out/"engine.json").write_text(json.dumps(info, indent=2))
    client.reset()
    for n in (1, 3, 32):
        run_batch(client, [[10+i]*64 for i in range(n)], [2]*n, {})
    results = []
    for i in range(rounds):
        for scenario in V30_SCENARIOS:
            labels = "ACSBCASB" if scenario == "hot" else [scenario]
            batches = [workload(label, (2600+i)*100+j) for j, label in enumerate(labels)]
            client.reset()
            torch.manual_seed(2600+i)
            torch.cuda.synchronize()
            reports = [run_batch(client, *batch) for batch in batches]
            torch.cuda.synchronize()
            rows = [row for batch in reports for row in batch]
            elapsed = sum(max(row["finish_ms"] for row in batch) for batch in reports)
            stats = summarize(rows)
            delay = stats["latency_ms"]
            result = dict(mode=mode, scenario=scenario, run=i+1, requests=len(rows),
                          input_tokens=sum(r["input_tokens"] for r in rows),
                          output_tokens=stats["output_tokens"], duration_ms=elapsed,
                          tok_s=stats["output_tokens"]*1000/elapsed,
                          ttft_p50=delay["ttft"]["p50"], ttft_p95=delay["ttft"]["p95"],
                          itl_p95=delay["itl"]["p95"], e2e_p95=delay["e2e"]["p95"])
            print(mode, scenario, i+1, *(round(result[k], 2) for k in ("tok_s", "ttft_p95", "itl_p95")), flush=True)
            results.append(result)
            save(out/"rounds.csv", results)
            (out/f"{i+1}_{scenario}.json").write_text(json.dumps(reports))
    client.reset()
    if isinstance(client, Nano):
        info["graphs"] = client.engine.graph_stats
        (out/"engine.json").write_text(json.dumps(info, indent=2))


MODES = ("vllm", "bf16", "w8a8")


def compare(out, repeat=False, *, with_int8=False, before=False, skip_first=False):
    rows, summary, totals = [], [], []
    reference = None
    folders = [out, out/"repeat"] if repeat else [out]
    modes = list(MODES)
    if with_int8:
        modes.append("vllm-w8a8")
    if before:
        modes.append("w8a8-before")
    for mode in modes:
        data = []
        for session, folder in enumerate(folders, 1):
            old = mode == "w8a8-before"
            path = folder/"before"/"w8a8" if old else folder/mode
            with (path/"rounds.csv").open() as stream:
                batch = list(csv.DictReader(stream))
            runs = sorted({int(r["run"]) for r in batch})
            expected = [(i, name) for i in range(1, len(runs)+1) for name in V30_SCENARIOS]
            if not expected or [(int(r["run"]), r["scenario"]) for r in batch] != expected:
                raise ValueError("缺失或重复的轮次")
            if any(r["mode"] != ("w8a8" if old else mode) for r in batch):
                raise ValueError("对照组与目录不匹配")
            for r in batch:
                r["mode"] = mode
            work = [(r["requests"], r["input_tokens"], r["output_tokens"]) for r in batch]
            if reference is not None and work != reference:
                raise ValueError("各组的输入和输出量不一致")
            reference = work
            if skip_first and len(runs) < 2:
                raise ValueError("排除首轮至少需要两轮数据")
            data.extend(dict(session=session, **r) for r in batch if not skip_first or int(r["run"]) > 1)
        rows.extend(data)
        for scenario in V30_SCENARIOS:
            group = [r for r in data if r["scenario"] == scenario]
            fields = ("tok_s", "ttft_p50", "ttft_p95", "itl_p95", "e2e_p95")
            summary.append(dict(mode=mode, scenario=scenario, rounds=len(group),
                                **{k: median(float(r[k]) for r in group) for k in fields}))
        tokens = sum(int(r["output_tokens"]) for r in data)
        elapsed = sum(float(r["duration_ms"]) for r in data)
        totals.append(dict(mode=mode, output_tokens=tokens, duration_ms=elapsed, tok_s=tokens*1000/elapsed))
    if repeat:
        out = out/"combined"
    if skip_first:
        out = out/"steady"
    out.mkdir(exist_ok=True, parents=True)
    save(out/"rounds.csv", rows)
    save(out/"summary.csv", summary)
    save(out/"totals.csv", totals)


def run_nano(args):
    import torch
    torch.manual_seed(26)
    mode = args.mode.removeprefix("train-")
    source = args.output/("train-"+mode)
    with TemporaryDirectory() as tmp:
        if args.mode == mode:
            shutil.copytree(source/"history", tmp, dirs_exist_ok=True)
        client = Nano(args.model, "auto" if mode == "bf16" else mode, tmp)
        try:
            if args.mode != mode:
                source.mkdir(parents=True, exist_ok=True)
                train(client.engine, source)
                shutil.copytree(tmp, source/"history", dirs_exist_ok=True)
            else:
                if not client.info["startup_graphs"].get("preloads"):
                    raise RuntimeError("没有成功预捕获，请先采集当前环境的训练历史")
                print(client.info, flush=True)
                measure(client, mode, args.output/mode, args.rounds)
        finally:
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "vllm-w8a8", "train-bf16", "train-w8a8", "summary"))
    parser.add_argument("--model", default="/mnt/d/sdxx/models/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, default=Path(".cache/day29/vllm035"))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--include-repeat", action="store_true", help="汇总时一并读取 repeat 子目录的复测数据")
    parser.add_argument("--with-int8", action="store_true", help="汇总时加入官方 vllm-w8a8")
    parser.add_argument("--before", action="store_true", help="汇总时加入 before/w8a8 的优化前数据")
    parser.add_argument("--skip-first", action="store_true", help="所有组统一排除首轮，另存至 steady 子目录")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("至少测一轮")
    if args.mode == "summary":
        compare(args.output, args.include_repeat, with_int8=args.with_int8, before=args.before,
                skip_first=args.skip_first)
    elif args.mode in ("vllm", "vllm-w8a8"):
        client = Official(args.model, w8a8=args.mode == "vllm-w8a8")
        try:
            measure(client, args.mode, args.output/args.mode, args.rounds)
        finally:
            client.close()
    else:
        run_nano(args)


if __name__ == "__main__":
    main()
