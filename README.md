# nano-vLLM · 单卡混合请求推理优化

基于 [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) 开发的单卡推理引擎，面向长提示词和短对话同时到达的场景。项目改动覆盖 **Prefill / Decode 混合调度、KV Cache 共享、CUDA Graph 复用和 W8A8 量化**，并在 Qwen3 上与原版 nano-vLLM 和官方 vLLM 分别做了对照。

[快速开始](#quickstart) · [性能结果](#results) · [调度实验](docs/experiments.md) · [代码导读](#code) · [复现跨模型测试](experiments/w8a8_dispatch/CROSS_MODEL.md)

## 长请求到来时，短对话要等多久？

一条对话正在生成回答，此时又收到一条长达 2,048 个 token 的提示词。每轮最多处理 512 个 token。即使长提示词已经分块，调度器仍然可以连续四轮把预算全部分给它。

| 调度策略 | 长请求到来后第一轮的 512 个位置 | 短对话何时输出下一个 token |
|---|---|---|
| 原版 nano-vLLM | 全部用于新提示词 | 第 5 轮 |
| 开启混合调度 | 1 个用于继续生成，511 个用于新提示词 | **第 1 轮** |

这次[双请求回放](docs/experiments.md#replay)中，短对话只剩一个 token 就能结束。它提前了四轮完成，长请求的首个 token 则晚了一轮。项目提供延迟感知调度，结合排队时间和输出停顿决定下一轮优先处理哪些请求。

<a id="results"></a>
## 单卡性能

在 RTX 5070 Ti 上用相同的输入和输出长度，对比定时到达、重复热点、固定混合和变长混合四种负载。表中为**综合输出吞吐量**，单位为 token/s，越高越好。每一行只比较相同精度。

| 模型 | 投影精度 | 官方 vLLM 0.35.0 | 本项目 | 相对官方 |
|---|---|---:|---:|---:|
| Qwen3-1.7B | BF16 | 1895.3 | 1883.5 | −0.6% |
| Qwen3-1.7B | W8A8 | 1953.3 | **2515.0** | **+28.8%** |
| Qwen3-4B | BF16 | 898.7 | 792.7 | −11.8% |
| Qwen3-4B | W8A8 | 1305.4 | **1438.6** | **+10.2%** |

**吞吐与流畅度有取舍。** 在 4B W8A8 的定时到达测试中，本项目的首 token 延迟 P95 为 723 ms，官方为 986 ms。后续 token 的间隔 P95 则分别为 91 ms 和 46 ms。对流式对话，两个指标都值得看。

- **本项目的优化收益**来自单独的前后对照。扩展宽行激活量化并融合反量化后，W8A8 吞吐在 1.7B 和 4B 上分别提高 35.6% 和 64.2%。交换执行顺序另测三轮，增幅分别为 25.6% 和 37.1%。
- **测试范围**为 WSL2 单卡、最多 32 条并发请求、每步 4096 个 token、最大序列长度 1024。所有组取第 2–5 轮的总输出量除以总耗时，排除首轮即时编译。计时覆盖引擎内排队、调度和生成，不含模型启动、分词或 HTTP。
- **W8A8** 将投影权重和激活量化为 INT8，KV Cache 保留 BF16。官方 W8A8 使用该卡可运行的 Triton 后端。优化前后按相同调度重放 730 条贪心请求，11,068 个输出 token 全部一致。尚未评估 W8A8 相对 BF16 的任务质量。

[完整跨模型报告](experiments/w8a8_dispatch/CROSS_MODEL.md) · [248 组逐轮数据](experiments/w8a8_dispatch/cross_model_rounds.csv) · [原版 nano-vLLM 与调度消融](experiments/w8a8_dispatch/V30.md) · [0.6B 官方对照](experiments/w8a8_dispatch/VLLM.md)

<a id="quickstart"></a>
## 快速开始

需要 Linux 或 WSL2、NVIDIA GPU 和 Python 3.10–3.12。先安装匹配 CUDA 环境的 PyTorch 与 FlashAttention 2。运行自定义 CUDA 内核还需要 C++ 编译器、CUDA 头文件和 NVRTC。可参考[实测环境](docs/experiments.md)。

```bash
git clone https://github.com/jfffyy/nano-vllm-mixed-workloads.git
cd nano-vllm-mixed-workloads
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

### 在 Python 中启用 W8A8 和混合图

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

## 来源与许可

本项目基于 [GeeeekExplorer/nano-vllm 的 bb823b3 提交](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8)，沿用上游的分块 Prefill、前缀缓存和 Decode CUDA Graph，保留 [MIT 许可](LICENSE)。
