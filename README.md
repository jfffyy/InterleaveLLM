# InterleaveLLM · 单卡大模型推理引擎

InterleaveLLM 面向长提示词与短对话同时到达的场景。通过 **Prefill / Decode 混合调度**，引擎可以在同一次前向计算中处理长提示词的一部分，同时为正在生成的短对话输出下一个 token。开启延迟感知策略后，调度器根据首 token 等待时间和连续输出间隔分配每一步的 token 预算。

围绕混合批次，引擎支持 **KV Cache 共享与写时复制、变长 CUDA Graph 分桶复用、W8A8 量化推理**。仓库提供 Qwen3 的调度对照、CUDA 算子实验和 ShareGPT 回放脚本。

[快速开始](#quickstart) · [调度原理](docs/scheduling.md) · [性能实测](#results) · [代码导读](#code) · [来源与许可](#origin)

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
