# InterleaveLLM · 单卡大模型推理引擎

InterleaveLLM 面向长提示词与短对话同时到达的场景。通过 **Prefill / Decode 混合调度**，引擎可以在同一次前向计算中处理长提示词的一部分，同时为正在生成的短对话输出下一个 token。开启延迟感知策略后，调度器根据首 token 等待时间和连续输出间隔分配每一步的 token 预算。

围绕混合批次，引擎支持 **KV Cache 共享与写时复制、变长 CUDA Graph 分桶复用、W8A8 量化推理**。仓库提供 Qwen3 的调度对照、CUDA 算子实验和 ShareGPT 回放脚本。

[快速开始](#quickstart) · [HTTP 流式服务](#http) · [OpenAI SDK 调用](#openai) · [调度原理](docs/scheduling.md) · [性能实测](#results) · [代码导读](#code) · [来源与许可](#origin)

## 两个请求如何共享 512 个 token 的预算

一条短对话还差 1 个 token 就能结束。此时收到一条长达 2,048 个 token 的提示词，每轮最多处理 512 个 token。

| 调度策略 | 长请求到来后第一轮的 512 个位置 | 短对话何时输出下一个 token |
|---|---|---|
| 原版 nano-vLLM | 全部用于新提示词 | 第 5 轮 |
| InterleaveLLM 开启混合调度 | 1 个用于继续生成，511 个用于新提示词 | **第 1 轮** |

在这次[双请求回放](docs/experiments.md#replay)中，短对话提前四轮完成，长请求的首个 token 晚了一轮。

另一组实验在 RTX 5070 Ti 上用 Qwen3-0.6B 回放短、长、短三条请求。在同一进程中交替运行默认和混合调度，[10 对回放](docs/experiments.md#paired)的中位数显示，首个短请求的最长输出间隔从 **75.91 ms 降至 30.24 ms（缩短 60.2%）**，长请求的首 token 延迟从 63.02 ms 增至 109.46 ms。

<a id="results"></a>
## 单卡性能实测

### ShareGPT 首轮对话

在 RTX 5070 Ti 上，用同一组 192 条真实提问对比两个引擎的 W8A8 推理。每轮同时提交一组请求，按参考回答的 token 数生成。表中为输出吞吐量，单位为 token/s。

| 模型 | 每轮提交请求数 | 官方 vLLM | InterleaveLLM | 相对官方 |
|---|---:|---:|---:|---:|
| Qwen3-1.7B | 64 | 3329.4 | 3448.5 | +3.6% |
| Qwen3-4B | 64 | 2029.9 | 2034.1 | +0.2% |
| Qwen3-4B | 32 | 1514.9 | 1218.9 | −19.5% |

**4B 在每轮 64 条时吞吐基本持平，但用户感受到的等待不同。** 官方 vLLM 和 InterleaveLLM 的首 token 延迟 P95 分别为 3114.9 ms 和 244.5 ms，后续输出间隔 P95 分别为 12.3 ms 和 19.9 ms。两边每步最多调度 32 条请求，首 token 延迟包含排队时间。每轮只提交 32 条时，两边首 token 延迟 P95 都约为 126 ms。

这组对话只回放一次，请求集中到达。延迟指标取各轮 P95 的中位数。[采样与复现方法](experiments/w8a8_dispatch/SHAREGPT.md) · [逐轮数据](experiments/w8a8_dispatch/sharegpt_rounds.csv)

### 四种合成负载

在同一张卡上，使用相同的输入与输出长度，分别测试定时到达、重复热点、固定混合和变长混合。表中为四种负载的综合输出吞吐量，单位为 token/s。

| 模型 | 投影精度 | 官方 vLLM 0.35.0 | InterleaveLLM | 相对官方 |
|---|---|---:|---:|---:|
| Qwen3-1.7B | BF16 | 1895.3 | 1883.5 | −0.6% |
| Qwen3-1.7B | W8A8 | 1953.3 | **2515.0** | **+28.8%** |
| Qwen3-4B | BF16 | 898.7 | 792.7 | −11.8% |
| Qwen3-4B | W8A8 | 1305.4 | **1438.6** | **+10.2%** |

**吞吐与流畅度有取舍。** 在 4B W8A8 的定时到达测试中，本项目的首 token 延迟 P95 为 723 ms，官方为 986 ms。后续 token 的间隔 P95 则分别为 91 ms 和 46 ms。对流式对话，两个指标都值得看。

- **本项目的优化收益**来自单独的前后对照。扩展宽行激活量化并融合反量化后，W8A8 吞吐在 1.7B 和 4B 上分别提高 35.6% 和 64.2%。交换执行顺序另测三轮，增幅分别为 25.6% 和 37.1%。
- **合成负载测试范围**为 WSL2 单卡、每步最多调度 32 条请求和 4096 个 token、最大序列长度 1024。表中所有组取第 2–5 轮的总输出量除以总耗时，排除首轮即时编译。计时覆盖引擎内排队、调度和生成，不含模型启动、分词或 HTTP。
- **W8A8** 将投影权重和激活量化为 INT8，KV Cache 保留 BF16。官方 W8A8 使用该卡可运行的 Triton 后端。优化前后按相同调度重放 730 条贪心请求，11,068 个输出 token 全部一致。尚未评估 W8A8 相对 BF16 的任务质量。

[完整跨模型报告](experiments/w8a8_dispatch/CROSS_MODEL.md) · [4B BF16 耗时分析](experiments/w8a8_dispatch/BF16_PROFILE.md) · [248 组逐轮数据](experiments/w8a8_dispatch/cross_model_rounds.csv) · [原版 nano-vLLM 与调度消融](experiments/w8a8_dispatch/V30.md) · [0.6B 官方对照](experiments/w8a8_dispatch/VLLM.md)

<a id="quickstart"></a>
## 快速开始

需要 Linux 或 WSL2、NVIDIA GPU 和 Python 3.10–3.12。先安装匹配 CUDA 环境的 PyTorch 与 FlashAttention 2。运行自定义 CUDA 内核还需要 C++ 编译器、CUDA 头文件和 NVRTC。可参考[实测环境](docs/experiments.md)。

```bash
git clone https://github.com/jfffyy/InterleaveLLM.git
cd InterleaveLLM
python -m pip install -e .
export MODEL="$HOME/models/Qwen3-0.6B"
hf download Qwen/Qwen3-0.6B --local-dir "$MODEL"
python example.py --model-path "$MODEL" --max-tokens 32
```

已有模型时，将 `MODEL` 指向本地权重目录并跳过下载。下面用同一组短、长、短请求比较默认调度和延迟感知调度。每轮回放应生成 144 个 token，记录 141 个相邻输出间隔。

```bash
python bench_online.py --model-path "$MODEL" --cuda-graph --output .cache/default.json
python bench_online.py --model-path "$MODEL" --cuda-graph --scheduling-policy latency --output .cache/latency.json
```

### 在一个引擎上并发读取两条 token 流

运行 `python example_async.py --model-path "$MODEL"`。示例先提交 A，收到第一个 token 后再提交 B。A 最多生成 64 个 token，B 最多生成 8 个，日志会显示两者交替输出以及各自的结束时间。

```python
import asyncio
import os
from nanovllm import AsyncLLM, SamplingParams

async def read(engine, name, prompt):
    params = SamplingParams(temperature=0, max_tokens=32)
    async for event in engine.stream(prompt, params, request_id=name):
        print(event.request_id, event.token_ids, event.finish_reason)

async def main():
    async with AsyncLLM(os.environ["MODEL"], decode_first=True, max_num_seqs=4,
                        max_num_batched_tokens=512, max_model_len=1024) as engine:
        await asyncio.gather(read(engine, "A", "Hello"), read(engine, "B", "你好"))

asyncio.run(main())
```

一个工作线程负责加载和推进模型，事件循环负责分发结果。每条异步流支持 `n=1`，只返回本轮新增的 token ID，投机解码时可能一次返回多个。最后一个事件携带 `length`、`stop` 或 `cancelled`。提前退出时，在同一事件循环调用 `engine.cancel(request_id)` 或对流执行 `await stream.aclose()`。工作线程会在步骤之间释放 KV 引用。

默认最多同时接收 256 条请求，每条流最多积压 32 个普通输出事件，可分别通过 `max_requests` 和 `queue_size` 调整。队列满时会取消该条流，消费者读完已排队的数据后收到 `BufferError`。同步批量接口 `LLM.generate()` 仍然可用。

<a id="http"></a>
### HTTP 流式服务

在仓库根目录安装服务依赖并启动 [server.py](server.py)。一个进程持有一个常驻的 `AsyncLLM`，多个客户端共享调度器。默认使用本地回环地址，示例服务没有登录鉴权。

```bash
python -m pip install -e '.[server]'
export MODEL="$HOME/models/Qwen3-0.6B"
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

另开终端检查引擎状态并发送请求。`curl -N` 关闭客户端输出缓冲，便于观察首个事件到达的时间。

```bash
curl -sS http://127.0.0.1:8000/health
curl -N http://127.0.0.1:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"一月、二月、三月、四月、五月、","max_tokens":32,"temperature":0,"stream":true}'
```

`POST /generate` 直接续写原始文本 `prompt`。默认 `max_tokens=64`、`temperature=0`、`stream=false`。普通 JSON 响应包含 `request_id`、`text`、`token_ids`、`output_tokens` 和 `finish_reason`。服务默认使用 4096 个位置的上下文和 0.6 的显存利用率配置，后者可通过环境变量 `GPU_MEMORY_UTILIZATION` 调整。

设置 `stream=true` 时，响应为 `text/event-stream`。每个事件的 `data` 是单行 JSON，包含与响应头 `X-Request-ID` 一致的请求 ID。

| 事件 | 客户端处理方式 |
|---|---|
| `token` | 按 `index` 从 0 开始依次收集 `token_id` 并拼接 `text`。汉字和 Emoji 可能跨多个 token，暂时的空文本也要保留对应 ID。 |
| `done` | 读取 `finish_reason` 和 `output_tokens` 后结束。特殊 token 计入输出数量，解码时跳过。 |
| `error` | 读取 `code` 和 `message` 后结束。响应头发出后的错误通过这个事件报告，不再发送 `done`。 |

<a id="openai"></a>
#### 使用 OpenAI Python SDK 调用本地模型

按上面的步骤启动服务。在客户端环境安装 SDK，运行 [example_openai.py](example_openai.py)。

```bash
python -m pip install -e '.[client]'
python example_openai.py '请用一句话解释 KV Cache。'
python example_openai.py '请用一句话解释 KV Cache。' --stream
```

客户端向本地地址发送请求，`api_key="local"` 只是占位字符串，无需真实密钥。可以从 `/v1/models` 读取模型名，默认取本地模型目录名，启动前设置 `SERVED_MODEL_NAME` 可以指定别名。

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", max_retries=0) as client:
    model = client.models.list().data[0].id
    reply = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "什么是连续批处理？"}],
        temperature=0,
        max_completion_tokens=128,
    )
    print(reply.choices[0].message.content)
    print(reply.usage)
```

| 接口 | 支持范围 |
|---|---|
| `GET /v1/models` | 返回当前进程加载的一个模型 |
| `POST /v1/chat/completions` | 按顺序传入多轮 `messages`，支持字符串内容和 `system`、`user`、`assistant` 角色。`developer` 映射到 `system`。工作线程应用模型的聊天模板，对 Qwen3 关闭思考模式 |
| `POST /v1/completions` | 直接续写单个字符串 `prompt`，可用 `client.completions.create()` 调用 |

两个生成接口共享 `/generate` 的队列、限流、超时和指标。默认 `temperature=0`、`top_p=1`、`max_tokens=64`。聊天请求可用 `max_completion_tokens` 指定长度，不能同时传两个长度参数。当前只支持 `n=1` 的纯文本生成，工具调用、多模态输入和未实现的参数会返回 400，模型名不匹配返回 404。

使用 [Chat Completions 流式格式](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) 时，设置 `stream=True`，依次读取 `chunk.choices[0].delta.content`。若设置 `stream_options={"include_usage": True}`，成功结束前会额外收到一个 `choices=[]` 的用量分片，随后服务发送 `data: [DONE]`。输入 token 数包含模板，输出 token 数包括模型实际生成的结束符。中途失败时，SDK 会抛出异常。

#### 限流、排队和超时

服务启动时读取下列环境变量。每个进程共享一个令牌桶，每接纳一个生成请求消耗一枚令牌。等待名额用完时直接拒绝新请求，不扣令牌。建议单卡启动一个进程。

| 环境变量 | 默认值 | 作用 |
|---|---:|---|
| `LLM_MAX_ACTIVE_REQUESTS` | 8 | 生成名额上限。单步调度最多处理同样多的序列，同时受 512 个 token 的预算限制 |
| `LLM_MAX_WAITING_REQUESTS` | 64 | 进入引擎前最多允许多少条请求排队，设为 0 可关闭排队 |
| `LLM_RATE_LIMIT_RPS` | 10 | 每秒补充的令牌数，设为 0 可关闭限流 |
| `LLM_RATE_LIMIT_BURST` | 20 | 令牌桶容量，启动时为满桶 |
| `LLM_QUEUE_TIMEOUT_S` | 10 | 等待生成名额的最长秒数 |
| `LLM_FIRST_TOKEN_TIMEOUT_S` | 30 | 获得名额后，等待引擎输出第一个 token 的最长秒数 |
| `LLM_REQUEST_TIMEOUT_S` | 120 | 请求体验证通过后，排队、生成和发送响应共用的总时限（秒） |

请求体中可加 `"timeout_ms": 5000` 把本次总时限缩短到 5 秒。各时限以最先到期的为准。超时或客户端断开时，服务归还名额并关闭生成流，工作线程在推理步骤之间释放该请求持有的 KV 引用。

发送响应头前，参数或长度错误返回 422，引擎不可用返回 503。队满（`overloaded`）或限流（`rate_limited`）返回 429，客户端可按 `Retry-After` 指定的秒数等待后重试。排队、首 token 和总时限超时均返回 504，错误码分别为 `queue_timeout`、`first_token_timeout` 和 `request_timeout`。已开始的 SSE 流通过 `error` 事件报告超时。

#### 在线指标

```bash
curl -sS http://127.0.0.1:8000/metrics | python -m json.tool
```

- `active` 和 `waiting` 是 HTTP 层占用的生成和等待名额。`engine.running`、`engine.waiting`、`engine.kv_blocks_used` 和 `engine.kv_blocks_free` 来自工作线程最近一次完成的调度快照。
- 成功开始生成后，响应头 `Server-Timing` 用毫秒报告本次请求的 `queue`（等待名额）和 `engine`（获得名额至首个 token，包括分词与引擎调度）。两者相加是服务端的首 token 耗时。
- `requests_total` 统计通过请求体和模型名校验的生成请求，`outcomes` 按完成、拒绝、超时和断开等结果计数。`throughput_tok_s` 用服务端读取的输出 token 总数除以服务运行秒数，计入中断前的输出和空闲时间。
- `latency_ms` 对每项指标保留最近 1024 个成功样本，返回 P50、P95、P99。排队时长看 `queue`，首个和最后一个 token 到达服务端的耗时看 `ttft` 和 `e2e`，两者都包含排队时间。后续每个 token 的平均耗时为 `tpot = (e2e - ttft) / (输出 token 数 - 1)`，只有一个 token 的请求跳过该项。

运行 `python -m unittest discover -s tests -p test_server.py` 可在不加载权重的情况下验证服务行为。

#### HTTP 并发压测

[bench_http.py](bench_http.py) 从独立客户端读取 `/generate` 的 SSE 流。每个 token 都有序号，汉字尚未解码出可见字符时也能准确计时。服务启动后，另开终端运行以下命令。

```bash
python bench_http.py --rates 5 10 0 --requests 32 --concurrency 64 --max-tokens 64 --output .cache/http.json
```

- 每档单独发 32 条，按计划等间隔到达，`0` 表示同时到达。客户端在整组测试前预热 2 条。默认用短数字序列续写。可加 `--prompts 文件路径` 循环读取每行一条的文本，含换行的提示词用 `.jsonl` 文件，每行一个 JSON 字符串。
- 默认限流会让部分突发请求收到 429。要测引擎容量，在本机启动服务前设置 `LLM_RATE_LIMIT_RPS=0`。终端会列出各轮成功数、失败原因、吞吐和延迟，JSON 额外记录各请求的时间戳及 P50、P95、P99。
- TTFT 从计划到达到客户端收到首个 token，E2E 到整条流结束。客户端等待时间包含并发上限带来的延迟。只有完成的请求参与生成延迟统计，成功输出的 token 数除以整轮耗时得到吞吐。失败请求仍占用整轮时间。

在 RTX 5070 Ti 上测试 Qwen3-0.6B，固定 16 个生成名额和每秒 30 条短请求，将引擎单步序列上限从 8 调到 16 后，三轮吞吐中位数从 **1158 提高到 1564 token/s**，客户端 TTFT P95 从 886 降至 260 ms。这组测试关闭了限流。低负载时差异很小，默认仍为 8 个名额。[ShareGPT 复测、取舍与复现命令](docs/http-benchmark.md) · [逐轮数据](docs/http_rounds.csv)

### 试用双模型投机解码

准备两套词表和 token ID 映射相同的本地 BF16 Qwen3 权重。在单卡上运行，使用默认的投影层、KV 精度和 `graph_policy="off"`。

```bash
export TARGET="$HOME/models/Qwen3-1.7B"
export DRAFT="$HOME/models/Qwen3-0.6B"
python example.py --model-path "$TARGET" --draft-model "$DRAFT" --speculative-k 4 --temperature 0 --max-tokens 32
```

也可以在 Python 中使用 `LLM(target_path, draft_model=draft_path, speculative_k=4, enforce_eager=True)`。省略草稿模型或设 `speculative_k=0` 即可关闭。两个模型各有一份 KV 缓存，共用块编号。纯 Decode 时，草稿模型最多连续提出 4 个 token，目标模型一次验证整段。遇到首个拒绝就输出已接受的前缀和一个修正 token，全部接受则多输出一个奖励 token。混合批次或额外 KV 空间不足时走普通 Decode。

用同一组输入比较吞吐量，建议先检查输出是否一致。速度取决于草稿模型开销和接受长度。

```bash
python bench_online.py --model-path "$TARGET" --gpu-memory-utilization 0.8 --simultaneous --output .cache/target.json
python bench_online.py --model-path "$TARGET" --gpu-memory-utilization 0.8 --simultaneous --draft-model "$DRAFT" --speculative-k 4 --output .cache/speculative.json
python bench_online.py --model-path "$TARGET" --gpu-memory-utilization 0.8 --simultaneous --draft-model "$DRAFT" --speculative-k 4 --speculative-policy adaptive --output .cache/adaptive.json
```

默认策略是 `fixed`。设置 `speculative_policy="adaptive"` 后，`speculative_k` 是候选数上限。控制器按当前纯 Decode 批大小向上取整到 2 的幂，分别学习各桶的耗时。比如 3 条和 4 条请求共用一份历史，剩下 2 条时改用另一个桶。

每个桶先跑 3 轮普通 Decode，再从 K=2 开始探测（受上限约束）。跳过首轮补算开销后，用平滑系数为 0.2 的移动平均估算收益。估算加速比为 `(1 + 每行平均额外输出数) × 普通整批耗时 / 投机整批耗时`。达到 1.05 倍时启用，低于 0.95 倍且没有更好选择时回到普通 Decode，冷却 10 轮再探测。启用期间每 20 轮尝试一次样本不足的 K，切换要求预计收益比当前值再高 5% 以上。

用 `llm.speculative_stats` 查看各桶的状态和推荐值 `current_k`。`by_k` 按实际执行值统计，剩余长度、预算和可用 KV 页都会影响本轮的 K。`steps` 包含探测预热，`samples` 只计参与估算的轮次，样本不足时 `speedup` 记为 0。`bench_online.py` 的 `speculative_history` 包含预热阶段。比较端到端吞吐时请单独跑一组只加载目标模型的基线。

#### 延迟草稿 Prefill

默认两个模型都在 Prefill 期间生成 KV。加 `--lazy-draft-prefill` 或在 Python 中设置 `lazy_draft_prefill=True` 后，首次交付 token 只需要目标模型。只有真正执行 K>0 的验证轮次才会让草稿模型补齐缺失的历史。固定 K 和自适应 K 都可使用这个选项。

```bash
python bench_online.py --model-path "$TARGET" --gpu-memory-utilization 0.8 --simultaneous --draft-model "$DRAFT" --speculative-k 4 --speculative-policy adaptive --lazy-draft-prefill --output .cache/lazy.json
```

例如，输入 100 个 token，首次采样后又走了 3 轮普通 Decode。此时目标模型已经缓存 103 个 token。若下一轮开始投机，草稿模型会补齐这 103 个历史位置，并用最新输入生成首个候选。若请求提前结束，草稿模型就省掉了这部分工作。两套权重和 KV 池仍常驻显存。

完整的物理页单独记录草稿 KV 的就绪状态。同批共享页只补算一次，私有尾部尽量合入首个候选的前向。单次补算前向受 `max_num_batched_tokens` 限制，长输入可能在同一个调度步骤内执行多次前向，因此首个投机步骤的等待时间可能增加。

`llm.scheduler_stats` 的 `draft_prefill_tokens` 统计立即计算的输入量，`draft_deferred_tokens` 统计推迟的输入量，`draft_backfill_tokens` 统计投机时实际补算的历史量，包含普通 Decode 积累的输入和上轮全接受时落后的一个位置。推迟的输入可能稍后补算，不能直接把推迟量当作节省量。

`scheduler_stats` 中的 `speculative_steps` 统计投机轮数，`speculative_rows` 累加每轮参与验证的请求数，`draft_tokens` 统计全部候选，`speculative_outputs` 统计投机轮次实际输出的 token，包含修正和奖励。一次交付的多个 token 共用时间戳，组内 ITL 为 0。

用下面的命令定位时间开销。脚本用相同短输入测量单请求和 4 请求并发，先跑不加载草稿模型的基线，再测试每种候选数。每条请求贪心生成 32 个 token，忽略 EOS，逐个核对输出。此时每个参与验证的请求每轮恰好获得一个修正或奖励 token，候选接受率为 `(speculative_outputs - speculative_rows) / draft_tokens`。

```bash
python bench_speculative.py --model-path "$TARGET" --draft-model "$DRAFT" --ks 1 2 4 --output .cache/spec-profile.json
python bench_speculative.py --model-path "$TARGET" --draft-model "$DRAFT" --ks 1 2 4 --cuda-graph --output .cache/spec-graph.json
```

默认预热 2 次，取 3 次端到端耗时的中位数计算吞吐。另跑一轮用 CUDA Event 记录每个投机步骤中的准备、草稿首步（含补算）、草稿其余步骤合计、目标模型前向和验证采样。事件间隔包含 GPU 等待 CPU 提交任务的空闲时间。草稿占比仅以这五段为分母，不含 Prefill、普通 Decode、结果回传和调度器更新。

加 `--cuda-graph` 后，单模型基线和双模型的普通 Decode 都会重放图，草稿模型也会按批大小重放自己的图。上一轮全接受时，草稿模型先补算缺失位置，其余请求跳过写入。若有请求需要处理超过 2 个输入 token，首步走变长 Prefill，后续草稿步仍可重放。目标模型的整段验证仍走 Eager。对应的 Python 参数是 `enforce_eager=False`，在 `example.py` 中用 `--no-enforce-eager`。

### 在 Python 中启用 W8A8 和混合图

为兼容已有脚本，InterleaveLLM 保留 `nanovllm` 作为 Python 导入名。

```python
import os
from nanovllm import LLM, SamplingParams

llm = LLM(
    os.environ["MODEL"],
    max_num_seqs=32, max_num_batched_tokens=4096, max_model_len=1024,
    gpu_memory_utilization=0.72,
    scheduling_policy="latency",
    graph_policy="benefit", mixed_graph_bucket_size=32,
    linear_backend="w8a8",
)
try:
    prompt = llm.tokenizer.apply_chat_template(
        [{"role": "user", "content": "请用一句话解释 KV Cache 的作用。"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    result = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=64))
    print(result[0]["text"])
finally:
    llm.exit()
```

单条输入可以检查推理路径。观察混合批次需要在已有请求生成时继续加入新请求。首次运行会收集图的使用统计，后续进程可按预估收益提前捕获常用形状。上面的配置使用 BF16 Qwen3 和默认 KV 精度，不能同时开启 INT8 KV Cache。

<a id="code"></a>
## 代码导读

| 关注点 | 实现入口 | 设计与验证 |
|---|---|---|
| 在线服务 | [HTTP 接口](server.py) · [OpenAI 格式](nanovllm/openai_api.py) · [请求限制与指标](nanovllm/serving.py) · [AsyncLLM](nanovllm/async_llm.py) | [流式生成、限流和超时配置](#http) |
| 请求调度 | [Scheduler](nanovllm/engine/scheduler.py) · [ModelRunner](nanovllm/engine/model_runner.py) | [按 token 预算生成 StepPlan，只对需要输出的行采样](docs/scheduling.md) |
| 前缀复用 | [BlockManager](nanovllm/engine/block_manager.py) · [KV 复制](nanovllm/kernels/kv_copy.py) | [同批前缀共享、多候选写时复制和 INT8 Split-KV](docs/kv-cache.md) |
| CUDA Graph | [图管理](nanovllm/engine/graph_manager.py) · [历史选图](nanovllm/engine/graph_history.py) | [按显存预算选图](experiments/w8a8_dispatch/V24.md) · [变长输入分桶](experiments/w8a8_dispatch/V29.md) |
| W8A8 投影 | [量化与矩阵乘法](nanovllm/kernels/linear_int8.py) · [CUDA 内核](nanovllm/kernels/linear_int8.cu) | [整模型对照](experiments/w8a8_dispatch/CROSS_MODEL.md) · [算子实验](experiments/w8a8_dispatch/README.md) |

### 运行测试

```bash
python -m unittest discover -s tests
python -m unittest discover -s experiments/w8a8_dispatch
PYTHONPATH=. python tests/stress_scheduler.py --trials 2000
```

[与 Hugging Face 的数值对照](tests/test_accuracy.py) 和 [Prefill / Decode 性能分析](tests/profile_step.py) 需要本地模型。

<a id="origin"></a>
## 来源与许可

InterleaveLLM 基于 [GeeeekExplorer/nano-vllm 的 bb823b3 提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8)，沿用上游的分块 Prefill、前缀缓存和 Decode CUDA Graph，保留 [MIT 许可](LICENSE)。本仓库在此基础上扩展了混合调度、共享块写时复制、混合批次图复用和量化推理，具体实现见[代码导读](#code)。
