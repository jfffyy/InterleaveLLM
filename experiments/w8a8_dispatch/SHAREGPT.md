# ShareGPT 首轮对话回放

[测试脚本](bench_sharegpt.py) · [逐轮数据](sharegpt_rounds.csv) · [合成负载对照](CROSS_MODEL.md)

## 这次测到了什么

使用同一组 192 条 ShareGPT 对话测试 W8A8。每轮同时提交 64 条时，本项目在 Qwen3-1.7B 上的输出吞吐比官方高 3.6%，在 Qwen3-4B 上高 0.2%，后者基本持平。原来四种合成负载的综合增幅为 28.8% 和 10.2%，不能直接推广到这组对话。

**4B 在两种批量下的结果明显不同。** 每轮 64 条时，本项目较早给出首个 token，后续 token 的间隔更长。每轮降到 32 条，两边的首 token 延迟 P95 都在 126 ms 左右，本项目的吞吐比官方低 19.5%。因此，64 条时的首 token 优势与排队和调度有关，不能据此判断单次前向计算快了多少。

| Qwen3 | 每轮条数 | 引擎 | 输出 token/s | TTFT P95（ms） | ITL P95（ms） | E2E P95（ms） |
|---|---:|---|---:|---:|---:|---:|
| 1.7B | 64 | 官方 vLLM | 3329.4 | 2048.6 | 7.1 | 3981.2 |
| 1.7B | 64 | 本项目 | 3448.5 | 118.1 | 12.2 | 4051.4 |
| 4B | 64 | 官方 vLLM | 2029.9 | 3114.9 | 12.3 | 6316.4 |
| 4B | 64 | 本项目 | 2034.1 | 244.5 | 19.9 | 6844.1 |
| 4B | 32 | 官方 vLLM | 1514.9 | 125.4 | 8.6 | 4520.7 |
| 4B | 32 | 本项目 | 1218.9 | 126.8 | 10.6 | 5673.8 |

64 条组共 3 轮，32 条组共 6 轮。各轮使用不同的样本，整套请求只回放一次。4B 在 64 条组先运行本项目，1.7B 和 32 条对照先运行官方引擎。两套软件环境不同，GPU 状态也可能波动，结果只描述本机这次回放。

## 怎样读这些结果

- 每轮的请求在同一时刻入队，温度 0.8，忽略 EOS。生成长度取自原回答，模型只收到用户提问。首 token 延迟（TTFT）包含排队时间，ITL 衡量连续两个输出 token 的时间间隔，E2E 是一条请求从入队到完成的时间。
- 吞吐按所有轮次的输出 token 总量除以总耗时计算。每轮先对请求的 TTFT、E2E 和所有输出间隔分别取 P95，再报告各轮 P95 的中位数。端到端计时从开始提交请求到最后一条请求返回，包含调度、排队和采样，排除启动、预热、分词、文本解码和 HTTP。
- 两边均设置 `max_num_seqs=32`、`max_num_batched_tokens=4096`、`max_model_len=1024`、`gpu_memory_utilization=0.72`。项目的 [调度器](../../nanovllm/engine/scheduler.py) 每步最多选择 32 条序列，允许先为下一批做 Prefill，再轮转已有请求。64 条同时提交时，两边的接纳和排队方式会影响延迟。32 条对照保持对话、顺序、输出长度不变，每 32 条单独跑完并清空前缀缓存。
- 本实验使用真实问题和参考回答长度，集中到达由测试脚本设定。样本以英文短上下文为主，不覆盖多轮聊天、长上下文、真实线上到达分布或量化后的回答质量。

## 样本从哪里来

使用 [ShareGPT_Vicuna_unfiltered 的 V3 清洗切分版](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/192ab2185289094fc556ec8ce5ce1e8e587154ca/ShareGPT_V3_unfiltered_cleaned_split.json)。共 94,145 条分段记录，按种子 26 打乱索引。只取原对话起始段的第一组 human / gpt 消息。Qwen3 使用 `apply_chat_template` 加入生成提示并关闭思考模式。参考回复单独分词，不加特殊 token。按输入 token ID 去重，输入与输出合计超过 1024 时跳过整条。

采样在凑齐 200 条后停止。实际检查了 413 条，跳过 213 条（51.6%），其中 203 条是续段或格式不符合要求，8 条因长度被跳过，2 条输入重复。这个筛除比例只描述本次抽样。前 8 条用于预热，正式 192 条互不重复。本项目的每个进程从空的图历史启动，不载入专项测试的预捕获记录。保留正常 Decode 图和引擎自身的运行时优化。

| 正式样本 | 总 token | 最短 | 中位数 | P95 | 最长 |
|---|---:|---:|---:|---:|---:|
| 输入（含模板） | 15,442 | 13 | 41.5 | 237.25 | 773 |
| 输出（按参考长度） | 49,811 | 6 | 243.5 | 595.95 | 773 |

## 如何复现

在仓库根目录运行。原始数据和请求清单存放在已忽略的 `.cache/sharegpt/`，清单中的输入 ID 可以还原文本，请勿提交。脚本只向 CSV 写入校验值、请求数量、长度与性能指标。

```bash
set -e
export PYTHONPATH=. HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2
nano="${NANO_PYTHON:-$HOME/.venvs/nano-vllm/bin/python}"
official="${VLLM_PYTHON:-$HOME/.venvs/vllm/bin/python}"
models="${MODEL_ROOT:-$HOME/models}"
lab=experiments/w8a8_dispatch
bench="$lab/bench_sharegpt.py"
root=.cache/sharegpt
mkdir -p "$root"
data="$root/ShareGPT_V3_unfiltered_cleaned_split.json"
revision=192ab2185289094fc556ec8ce5ce1e8e587154ca
if [ ! -f "$data" ]; then
    curl -fL --retry 3 -o "$data.part" \
        "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/$revision/${data##*/}"
    mv "$data.part" "$data"
fi
echo "35f0e213ce091ed9b9af2a1f0755e9d39f9ccec34ab281cd4ca60d70f6479ba4  $data" | sha256sum --check
"$nano" "$bench" prepare --model "$models/Qwen3-4B"
"$nano" "$bench" prepare --model "$models/Qwen3-4B" --requests 32 --rounds 6 --plan "$root/requests32.json"
```

两个模型的分词器相同。实测使用 Transformers 4.57.6 生成一次请求清单。每个进程校验分词器文件，汇总时再次核对清单 SHA-256 和每轮 token 数。在独立环境中顺序运行两套引擎，避免同时占用 GPU。若只测项目，可直接运行下方的 `w8a8` 命令，使用本地原始 BF16 模型。

```bash
function run_sharegpt_pair() {
    local size="$1" plan="$2" out="$3" first="$4"
    local model="$models/Qwen3-$size" quant="$root/quantized-$size"
    if [ ! -d "$quant" ]; then
        "$nano" "$lab/export_w8a8.py" "$model" "$quant"
    fi
    if [ "$first" = nano ]; then
        "$nano" "$bench" w8a8 --model "$model" --plan "$plan" --output "$out"
    fi
    VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel \
        "$official" "$bench" vllm-w8a8 --model "$quant" --plan "$plan" --output "$out"
    if [ "$first" = official ]; then
        "$nano" "$bench" w8a8 --model "$model" --plan "$plan" --output "$out"
    fi
    "$nano" "$bench" summary --precision w8a8 --plan "$plan" --output "$out"
}
run_sharegpt_pair 4B "$root/requests.json" "$root/4B" nano
run_sharegpt_pair 1.7B "$root/requests.json" "$root/1.7B" official
run_sharegpt_pair 4B "$root/requests32.json" "$root/control/4B" official
```

本次硬件为 WSL2 单卡 RTX 5070 Ti。项目使用 PyTorch 2.8.0 / CUDA 12.8，官方 vLLM 0.35.0 使用 PyTorch 2.14.0 / CUDA 13.0，开启默认异步调度。官方环境需可用的 CUDA 13 工具链。上面的 `VLLM_DISABLED_KERNELS` 用于复现本机 SM120 上可用的官方 Triton INT8 路径，硬件背景见[跨模型对照](CROSS_MODEL.md)。两边的 W8A8 都只量化投影层，KV Cache 保持 BF16。

如需 BF16 对照，两边分别使用 `bf16` 和 `vllm` 模式，都传原始 BF16 模型，汇总时传 `--precision bf16`。本页实测结果只包含 W8A8。
