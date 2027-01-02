# HTTP 流式推理压测

[压测客户端](../bench_http.py) · [HTTP 服务](../server.py) · [逐轮数据](http_rounds.csv)

## 排队时间花在哪里

原服务允许调大 `LLM_MAX_ACTIVE_REQUESTS`，但调度器的 `max_num_seqs` 固定为 8。设置 16 个名额时，16 条请求可以同时进入引擎，每轮仍至多处理 8 条。现在单步序列上限取生成名额和单步 token 预算的较小值。每条序列至少要处理一个 token，因此这台服务的上限为 512。

在 WSL2 的 RTX 5070 Ti 上用 Qwen3-0.6B BF16 测试。客户端与单进程 Uvicorn 服务分开运行，通过本机回环地址读取 `/generate`。各组开启 Decode CUDA Graph，单步预算 512，最大上下文 4096，显存利用率设置为 0.6。关闭令牌桶限流以测量处理能力。每轮均以温度 0 生成至多 64 个 token，允许提前遇到 EOS。

## 固定短输入

每档 64 条数字序列续写，每次恰好生成 64 个 token。先测每秒 10 条，再交替测每秒 30 条和同时到达，各三轮。表内每个指标取同类负载三轮的中位数。延迟单位为毫秒。

| 生成名额 | 单步序列上限 | 每秒 30 条时输出 token/s | 排队 P95 | TTFT P95 | TPOT P95 | 同时到达时输出 token/s |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 1046 | 1532 | 1567 | 8.06 | 1535 |
| 16 | 8 | 1158 | 848 | 886 | 13.66 | 1210 |
| 16 | 16 | 1564 | 232 | 260 | 9.91 | 2623 |
| 32 | 32 | 1687 | 0.10 | 48 | 14.37 | 4067 |

比较中间两行可以隔离单步上限的影响。生成名额相同，吞吐提升 35.0%，TTFT P95 降低 70.6%。继续加到 32 个名额，首 token 到得更快，但后续输出间隔变长。每秒 10 条时四种配置只有 624～626 token/s，基本由到达速率决定。

## ShareGPT 变长输入

同一组 192 条首轮提问按原清单顺序、每秒 30 条等间隔到达。输入含模板，长度为 13～773 个 token。两轮对照都固定 16 个生成名额，第一轮先测旧版，第二轮先测新版。中间额外测了一次 32 个名额。每次均完成 192 条，结束时没有活动流，256 个 KV 块全部恢复可用。

| 轮次 | 生成名额 | 单步序列上限 | 实际输出 token 数 | token/s | 排队 P95 (ms) | TTFT P95 (ms) | TPOT P95 (ms) | E2E P99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 第 1 轮 | 16 | 8 | 11580 | 1082 | 3523 | 3557 | 18.91 | 4382 |
| 第 1 轮 | 16 | 16 | 11631 | 1596 | 529 | 558 | 11.91 | 1146 |
| 额外对照 | 32 | 32 | 11637 | 1702 | 104 | 150 | 18.64 | 1236 |
| 第 2 轮 | 16 | 16 | 11675 | 1610 | 469 | 500 | 9.79 | 1116 |
| 第 2 轮 | 16 | 8 | 11593 | 1065 | 3753 | 3813 | 20.75 | 4563 |

固定 16 个名额，两轮吞吐分别提升 47.4% 和 51.2%。主要改善来自排队时间缩短。增加到 32 个名额后，首 token 更快，但后续每个 token 的平均耗时 P95 和整条请求的 E2E P99 都比 16 个名额时更高。

这里复用了真实提问，发送节奏和输出上限由脚本指定。提前停止的请求数有差异，按实际收到的 token 计量，未评估回答质量。该实验只比较本项目在单卡上的两种服务配置，与仓库的跨引擎 W8A8 实验采用不同模型、生成长度和计时范围。

## 复现

在仓库根目录设置 `MODEL` 为本地 Qwen3-0.6B 目录。对照版本 `b387b2c` 已包含相同压测客户端。要测旧版，可运行 `git show b387b2c:server.py > .cache/server_baseline.py`，启动命令中改用 `--app-dir .cache server_baseline:app`。每种配置重新启动一个服务。

```bash
mkdir -p .cache
LLM_RATE_LIMIT_RPS=0 LLM_MAX_ACTIVE_REQUESTS=16 LLM_MAX_WAITING_REQUESTS=64 \
  python -m uvicorn server:app --host 127.0.0.1 --port 8000 --no-access-log
```

另开终端运行短输入测试。客户端整组开始前发 8 条预热请求，`0` 表示同时到达。

```bash
python bench_http.py --warmup 8 --requests 64 --concurrency 64 --max-tokens 64 \
  --rates 10 30 0 30 0 30 0 --output .cache/http-short.json
```

ShareGPT 使用[仓库已有的请求清单](../experiments/w8a8_dispatch/SHAREGPT.md#如何复现)，将模板化的 ID 还原为字符串，重新分词校验通过后再回放。准备数据的终端也需要设置 `MODEL`。重启服务时将 `LLM_MAX_WAITING_REQUESTS` 设为 192，避免因队满丢失较慢的请求。

```bash
python - <<'PY'
import json, os
from pathlib import Path
from tokenizers import Tokenizer

t = Tokenizer.from_file(str(Path(os.environ["MODEL"]) / "tokenizer.json"))
plan = json.loads(Path(".cache/sharegpt/requests.json").read_text(encoding="utf-8"))
with open(".cache/http-prompts.jsonl", "w", encoding="utf-8") as output:
    for batch in plan["batches"]:
        for row in batch:
            text = t.decode(row["prompt"], skip_special_tokens=False)
            assert t.encode(text).ids == row["prompt"]
            print(json.dumps(text), file=output)
PY
python bench_http.py --prompts .cache/http-prompts.jsonl --warmup 8 --requests 192 \
  --concurrency 192 --max-tokens 64 --rates 30 --output .cache/http-sharegpt.json
```

## 统计口径

- `queue` 和 `engine` 取自服务端响应头。前者是等待生成名额的时间，后者包含分词、引擎内等待和首 token 生成。每条请求的两项时长可以相加，各项 P95 不能直接相加。
- 客户端从计划到达开始计时，TTFT 截至收到首个 token，E2E 截至流结束。`client_wait` 记录等待客户端名额和事件循环唤醒的耗时。TPOT 对每条请求计算首末 token 时间差除以间隔数，ITL 汇总所有相邻 token 间隔。
- 吞吐分母从首条计划到达到最后一条流结束，包含把积压请求处理完的时间。表内每秒 30 条是输入速率。实际完成速率见 CSV 的 `completed_rps`。测试覆盖短时负载，不能据此承诺长期可持续的请求速率。
