# Qwen3-1.7B 和 4B 同卡同精度对照

RTX 5070 Ti 上，W8A8 优化提高了两个模型的综合吞吐。与官方 vLLM 的 INT8 Triton 路径相比，本项目在混合负载下更快，定时到达时的相邻输出间隔 P95 更长。BF16 在 1.7B 上与官方接近，4B 落后约 12%。

[项目首页](../../README.md) · [逐轮记录](cross_model_rounds.csv) · [ShareGPT 对话回放](SHAREGPT.md) · [4B BF16 性能分析](BF16_PROFILE.md) · [基准脚本](bench_vllm.py) · [权重转换](export_w8a8.py)

## 预热后综合吞吐（输出 token/s）

官方 W8A8 的两份日志均显示，第 1 轮定时到达请求触发了 Triton 的 scaled_mm_kernel 即时编译。为衡量持续服务速度，以下吞吐和延迟统一取每个配置第 2–5 轮。含首轮的结果和交换顺序的复测另列。

| 模型 | 基线 | 基线吞吐 | 对照 | 对照吞吐 | 变化 |
|:---|---:|---:|---:|---:|---:|
| 1.7B | 项目 W8A8 优化前 | 1854.8 | 项目 W8A8 优化后 | 2515.0 | +35.6% |
| 4B | 项目 W8A8 优化前 | 876.2 | 项目 W8A8 优化后 | 1438.6 | +64.2% |
| 1.7B | 官方 W8A8 | 1953.3 | 项目 W8A8 优化后 | 2515.0 | +28.8% |
| 4B | 官方 W8A8 | 1305.4 | 项目 W8A8 优化后 | 1438.6 | +10.2% |
| 1.7B | 官方 BF16 | 1895.3 | 本项目 BF16 | 1883.5 | -0.6% |
| 4B | 官方 BF16 | 898.7 | 本项目 BF16 | 792.7 | -11.8% |

## 分场景吞吐（输出 token/s）

### Qwen3-1.7B

| 配置 | 定时到达 | 重复热点 | 固定混合 | 变长混合 | 综合 |
|:---|---:|---:|---:|---:|---:|
| 官方 BF16 | 1760.1 | 1011.5 | 2589.1 | 2726.5 | 1895.3 |
| 本项目 BF16 | 1748.6 | 975.1 | 2739.8 | 2680.5 | 1883.5 |
| 官方 W8A8 | 1826.5 | 1349.0 | 2531.0 | 2044.5 | 1953.3 |
| 项目 W8A8 优化前 | 1567.1 | 908.6 | 3129.7 | 3080.2 | 1854.8 |
| 项目 W8A8 优化后 | 2182.9 | 1342.6 | 3940.0 | 4030.4 | 2515.0 |

### Qwen3-4B

| 配置 | 定时到达 | 重复热点 | 固定混合 | 变长混合 | 综合 |
|:---|---:|---:|---:|---:|---:|
| 官方 BF16 | 830.5 | 453.3 | 1347.6 | 1311.8 | 898.7 |
| 本项目 BF16 | 788.0 | 429.1 | 1027.0 | 1019.5 | 792.7 |
| 官方 W8A8 | 1227.6 | 763.0 | 1805.7 | 1598.0 | 1305.4 |
| 项目 W8A8 优化前 | 768.9 | 448.9 | 1362.0 | 1359.8 | 876.2 |
| 项目 W8A8 优化后 | 1405.6 | 700.4 | 2061.2 | 2044.9 | 1438.6 |

各场景的批次组成不同。以 1.7B 为例，官方 W8A8 变长混合的五轮吞吐范围为 1355–2953 token/s。各轮结果受 GPU 状态、调度、编译缓存和系统负载影响。

## 定时到达延迟 P95（毫秒，越低越好）

| 模型 | 配置 | 首 token 等待 | 相邻输出间隔 | 整条请求完成 |
|:---|---:|---:|---:|---:|
| 1.7B | 官方 BF16 | 488.5 | 32.3 | 653.0 |
| 1.7B | 本项目 BF16 | 518.6 | 67.6 | 745.4 |
| 1.7B | 官方 W8A8 | 480.5 | 33.3 | 628.0 |
| 1.7B | 项目 W8A8 优化前 | 665.6 | 89.9 | 898.7 |
| 1.7B | 项目 W8A8 优化后 | 263.9 | 54.8 | 537.4 |
| 4B | 官方 BF16 | 1713.9 | 77.7 | 1955.1 |
| 4B | 本项目 BF16 | 1843.0 | 155.0 | 2215.1 |
| 4B | 官方 W8A8 | 985.8 | 45.6 | 1182.8 |
| 4B | 项目 W8A8 优化前 | 1780.0 | 71.2 | 2336.4 |
| 4B | 项目 W8A8 优化后 | 722.6 | 91.0 | 1076.7 |

## 保留首轮的综合吞吐（输出 token/s）

| 模型 | 官方 BF16 | 本项目 BF16 | 官方 W8A8 | 项目 W8A8 优化前 | 项目 W8A8 优化后 |
|:---|---:|---:|---:|---:|---:|
| 1.7B | 1873.6 | 1856.3 | 1826.5 | 1849.0 | 2517.8 |
| 4B | 900.0 | 792.7 | 1275.9 | 871.8 | 1408.5 |

## 交换执行顺序后的 W8A8 复测（输出 token/s）

主实验先测优化前的代码。复测先运行优化版，再运行原版，各用独立进程重复前三轮输入。这批数据单独计算，未并入主实验。

| 模型 | 基线 | 基线吞吐 | 对照 | 对照吞吐 | 变化 |
|:---|---:|---:|---:|---:|---:|
| 1.7B | 项目 W8A8 优化前 | 1985.7 | 项目 W8A8 优化后 | 2493.2 | +25.6% |
| 4B | 项目 W8A8 优化前 | 964.6 | 项目 W8A8 优化后 | 1322.4 | +37.1% |

4B 定时到达时，主实验预热后的相邻输出间隔 P95 从 71.2 ms 变为 91.0 ms，复测从 211.9 ms 变为 111.5 ms。P95 在各轮间波动，不能从吞吐推断单个用户的流畅度。

## 正确性检查

| 模型 | 导出矩阵和 scale 核对数量 | 贪心请求 | 输出 token | 不同 token 数 |
|:---|---:|---:|---:|---:|
| 1.7B | 196 | 365 | 5534 | 0 |
| 4B | 252 | 365 | 5534 | 0 |

逐层检查 vLLM 导出文件与项目实际加载的 INT8 投影权重及 FP32 scale。另用优化版的贪心推理记录请求入队步骤与调度时钟，在修改前代码上重放，核对两版 W8A8 的逐请求输出。没有要求两个不同引擎生成相同的随机采样内容。

## 这次调整了什么

- W8A8 的 MLP 下投影在 Qwen3-4B 上每行有 9728 个元素。之前超过 8192 就退回 PyTorch 分步量化。新增每线程处理 40 个元素的 CUDA 内核，单个线程块最多覆盖 10240 个元素。
- INT8 矩阵乘法仍使用 PyTorch 的 `_int_mm`。无偏置、连续布局的常用路径把 INT32 累加结果转浮点、乘两组 scale、转回原精度合到一次 CUDA 启动中，减少中间张量的读写。带偏置或不满足布局条件时保留原计算。
- 在 RTX 5070 Ti 上，部分宽度对齐到 8 仍会触发 `CUBLAS_STATUS_NOT_SUPPORTED`。K 和 N 现在对齐到 16，计算结束裁掉额外部分。两个测试模型本身的投影宽度都已对齐到 16。
- 在相同预捕获形状下，1.7B 的 Prefill 与混合图私有池总占用从 272 降至 176 MiB，4B 从 150 降至 88 MiB。这是图的私有池用量，不代表总显存。BF16 没改算子。

## 测试口径

- 在 WSL2 的单张 RTX 5070 Ti 上顺序运行，Qwen3-1.7B 和 Qwen3-4B 均为本地权重。每步上限 32 条请求、4096 个 token，最大序列长度 1024，显存利用率配置 0.72。温度 0.8，忽略 EOS。相同种子生成相同的输入 token ID，要求各引擎按指定长度输出。输出内容可不同。
- 每个模型测 5 个配置。主实验每组每场景 5 轮，共 200 组、18250 条请求、276700 个输出 token。预热后的场景吞吐取第 2–5 轮的中位数。综合吞吐按所有输出 token 除以总计时时间计算。每轮先算 P95，再对纳入统计的各轮取中位数。使用本地 `add_request` 和 `step`，从该批开始到最后一个 token，计入到达等待、排队和调度。排除加载、分词、图训练与预捕获、HTTP 和文本解码。
- 定时到达有 141 条请求，分三波发送。重复热点依次执行 8 批共 82 条。固定混合与变长混合都有 31 条持续生成的请求，第一条每多生成一个 token 就放入一条短请求，共 40 条。短输入固定为 64，或在 49 到 65 的奇数间循环。两组混合请求的到达时刻取决于引擎生成速度。
- 本项目使用 PyTorch 2.8.0 + CUDA 12.8，KV 块为 256 个 token，开启延迟感知调度、按收益预捕获、32 token 混合分桶。各模型分别用额外的合成流量采集历史，其中有与计时负载相同的热点形状，优化前后共享历史快照。官方 vLLM 0.35.0 使用 PyTorch 2.14.0 + CUDA 13.0，KV 块为 64 个 token，V1 单进程异步调度，FULL_AND_PIECEWISE 图模式。两套软件栈和调度策略有差别。同引擎前后对照更适合评估这次优化。
- W8A8 两侧的投影权重按输出通道对称量化，激活按 token 动态对称量化，嵌入层、LM Head 和 KV 保留 BF16。此卡上官方默认 CUTLASS INT8 路径报 SM120 不支持，改用官方自带的 Triton INT8，启动后核对 1.7B 的 112 个和 4B 的 144 个合并投影均走该实现。不同激活量化内核可能存在舍入差异。
- 合成短上下文结果只适用于本机和本次流量。没有评估量化相对 BF16 的任务质量、长上下文、多卡和 HTTP 服务性能。

## 从逐轮数据核对吞吐

[CSV](cross_model_rounds.csv) 中 `main` 是 200 组主测试，`reverse` 是 48 组反向复测。`w8a8-before` 和 `w8a8` 分别表示项目优化前后，`vllm-w8a8` 表示官方 INT8。以下代码只用 Python 标准库，输出表中两种模型的各组综合吞吐。

```python
import csv
from collections import defaultdict

totals = defaultdict(lambda: [0, 0.0])
with open("experiments/w8a8_dispatch/cross_model_rounds.csv", newline="") as f:
    for row in csv.DictReader(f):
        if row["session"] == "main" and int(row["run"]) >= 2:
            pair = totals[row["model"], row["mode"]]
            pair[0] += int(row["output_tokens"])
            pair[1] += float(row["duration_ms"])
for (model, mode), (tokens, ms) in totals.items():
    print(model, mode, round(tokens * 1000 / ms, 1))
```

## 复现同精度对照

在仓库根目录执行。将 `NANO_PYTHON` 和 `VLLM_PYTHON` 分别设为项目与 vLLM 0.35.0 环境的 Python 可执行文件路径。官方环境需能运行本机 CUDA 13 工具链。把本地模型放在 `$HOME/models` 下，或用 `MODEL_ROOT` 指定父目录。导出的 `quantized` 目录必须尚不存在，重复运行时换用新的输出目录。下方的 `VLLM_DISABLED_KERNELS` 仅为复现本机 SM120 的 Triton 路径。

```bash
set -e
export PYTHONPATH=. HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2
nano="${NANO_PYTHON:-$HOME/.venvs/nano-vllm/bin/python}"
official="${VLLM_PYTHON:-$HOME/.venvs/vllm/bin/python}"
lab=experiments/w8a8_dispatch
bench="$lab/bench_vllm.py"
for size in 1.7B 4B; do
    model="${MODEL_ROOT:-$HOME/models}/Qwen3-$size"
    out=".cache/qwen-comparison/$size"
    "$nano" -B "$lab/export_w8a8.py" "$model" "$out/quantized"
    for mode in train-w8a8 w8a8 train-bf16 bf16; do
        "$nano" -B "$bench" "$mode" --model "$model" --output "$out" --rounds 5
    done
    VLLM_DISABLED_KERNELS=CutlassInt8ScaledMMLinearKernel \
        "$official" -B "$bench" vllm-w8a8 --model "$out/quantized" --output "$out" --rounds 5
    "$official" -B "$bench" vllm --model "$model" --output "$out" --rounds 5
    "$nano" -B "$bench" summary --output "$out" --with-int8 --skip-first
done
```


结果写入各模型的 `steady/totals.csv` 与 `steady/summary.csv`。若需要包含首轮，去掉 `--skip-first`，汇总文件将放在 `$out` 下。

### 重建优化前对照

实测时前后两份引擎仅有 `cuda_kernels.cpp`、`linear_int8.cu` 和 `linear_int8.py` 不同。下面在临时目录还原这三个文件，其他模块保留 [51bb06b](https://github.com/jfffyy/InterleaveLLM/commit/51bb06b9120f422b49b5f86dfcd064834a3b3021) 的调度和图管理逻辑。先执行上面的命令，再在同一个 Bash 会话运行。需要本地 Git 历史包含这两次提交。

```bash
before=$(mktemp -d)
git archive 51bb06b nanovllm | tar -x -C "$before"
git archive e416f69 nanovllm/kernels/{cuda_kernels.cpp,linear_int8.cu,linear_int8.py} | tar -x -C "$before"
for size in 1.7B 4B; do
    model="${MODEL_ROOT:-$HOME/models}/Qwen3-$size"
    out=".cache/qwen-comparison/$size"
    mkdir -p "$out/before/train-w8a8"
    cp -r "$out/train-w8a8/history" "$out/before/train-w8a8/"
    PYTHONPATH="$before:." "$nano" -B "$bench" w8a8 --model "$model" --output "$out/before" --rounds 5
    "$nano" -B "$bench" summary --output "$out" --with-int8 --skip-first --before
done
```
