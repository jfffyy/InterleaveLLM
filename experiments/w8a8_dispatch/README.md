# Qwen3 推理实验

[项目首页](../../README.md) · [跨模型对照](CROSS_MODEL.md) · [逐轮数据](cross_model_rounds.csv)

| 要验证的问题 | 报告 | 实验入口 |
|---|---|---|
| 换到 1.7B 和 4B，W8A8 收益如何变化？ | [官方 vLLM 同精度对照](CROSS_MODEL.md) | [权重导出](export_w8a8.py) · [计时与汇总](bench_vllm.py) |
| 等待时间与吞吐如何取舍？ | [调度策略对照](V30.md) · [0.6B 官方对照](VLLM.md) | [引擎回放](bench_graph_engine.py) |
| 输入长度变化时，哪些请求能复用一张图？ | [分桶与填充](V29.md) · [图的显存预算](V24.md) | [图策略](../../nanovllm/engine/graph_policy.py) |
| 哪些矩阵形状适合自定义 CUDA 内核？ | [共享权重](V12.md) · [性能回退分析](V11.md) | [算子分派](../../nanovllm/kernels/w8a8/dispatch.py) |

下文记录早期动态分派实验。当前默认保留模型原精度。`linear_backend="w8a8"` 启用 INT8 投影，`"w8a8_dispatch"` 按形状选择融合内核，`"w8a8_v12"` 只针对 Qwen3-0.6B 的两种 32 行 Decode 投影形状。最新跨模型实验使用 `"w8a8"`。

## V10 · Qwen3 整模型 W8A8 动态分派

[Day28 的 Prefill CUDA Graph 对照](PREFILL.md) 测量固定长度输入的首 token 延迟，并用 Nsight Systems 区分内核执行时间与启动间隙。

[V12 共享权重与批量加载](V12.md) 给出了 32 行图的可选后端、分块示例和整模型对照。

[V11 分析 32 并发的性能回退](V11.md) 对比了四种投影组合、GPU 内核时间线和不同权重访问方式。

在 RTX 5070 Ti 上，Qwen3-0.6B 的 1、4、9 并发解码受益于动态分派，32 并发未表现出稳定收益。原版和动态分派版都采用 W8A8 投影。下面的比较不涉及原始 BF16 模型的精度或性能。

## 使用

运行环境为单卡 Linux 或 WSL、PyTorch 2.8.0+cu128、BF16 Qwen3，使用本项目已有 CUDA 依赖。默认的 linear_backend="auto" 保留模型原有投影。选择 "w8a8" 可启用项目原有的 INT8 投影。选择 "w8a8_dispatch" 可在捕获 Decode 图前加载本机调优缓存。

```bash
export PYTHONPATH=.
export MODEL=/mnt/d/sdxx/models/Qwen3-0.6B
lab=experiments/w8a8_dispatch
python -B "$lab/bench_dispatch.py" --model "$MODEL"
```

```python
import os
from nanovllm import LLM, SamplingParams

llm = LLM(os.environ["MODEL"], linear_backend="w8a8_dispatch",
          enforce_eager=False, max_num_seqs=32)
print(llm.generate(["解释一下前缀缓存"], SamplingParams(temperature=0, max_tokens=32)))
```

- 加载权重后，nanovllm/layers/w8a8.py 把每层的 QKV、O、Gate + Up、Down 转为 W8A8。28 层共 112 个投影共享一份分派表。嵌入、LM Head、注意力和 KV Cache 保持各自配置。只量化投影层，加载模型时仍要能容纳 BF16 权重。
- 分派时使用捕获图的 M、N、K。9 条请求可复用 16 行的图。Prefill、Eager、带偏置或缓存未命中的投影走普通 W8A8。引擎只读本地表，不在请求执行时重跑调优。指定缓存位置时，LLM 的 w8a8_cache_dir 对应标定脚本的 --cache-dir。更新策略后需要重新启动引擎以捕获新图。
- 融合内核和缓存代码位于 nanovllm/kernels/w8a8/。CUDA 模块由引擎持有，释放图后再卸载。通过 llm.model_runner.w8a8.captures 可以检查每个形状实际被捕获的投影数。每个图只统计捕获时的调用，回放次数另由基准记录。

## 整模型复现

```bash
python -B "$lab/bench_engine.py" --model "$MODEL" --rounds 5 --tokens 32
python -B "$lab/bench_engine.py" --model "$MODEL" --paired --rounds 12 --tokens 32
```

默认输出在 .cache/w8a8_dispatch_engine/。基准固定每条输入 64 个 token，贪心生成 32 个 token，忽略 EOS。第一轮为整批 Prefill，随后 31 次 Decode 图回放。计时从已分词的请求入队开始，到最后一轮 step 完成并同步为止，包含模型前向、调度与采样，排除了加载、预热、分词、文本解码和网络。每组先预热两次。

- TTFT 为整批入队起点到首个 token 传回 CPU 的时间，单位 ms。每轮满足 `ttft_ms = add_request_ms + first_step_ms`。
  - `add_request_ms` 统计整批已分词请求的创建和入队耗时。
  - `first_step_ms` 统计第一次 `llm.step()` 的墙钟耗时，包含调度、KV 块分配、输入准备、Prefill、采样、回传和结果回填。
- TPOT 为首个 token 到最后一个 token 的用时除以 31，单位 ms。
- 输出吞吐量为批内所有输出 token 数除以整批完成时间，单位 token/s。汇总表各列分别取中位数，因此两个阶段的中位数之和可能与 TTFT 中位数不同。

在 `--paired` 模式下，按 `batch` 和 `sample` 配对查看 `paired_rounds.csv`。每对使用相同输入，`position` 为 1 或 2，表示该方案在本轮先跑或后跑。推荐使用偶数轮，使两种顺序出现的次数相同。

## 同进程交替结果

同一个模型、相同 KV 池，分别捕获两套图，各自保留静态缓冲区。每个并发档 12 对，交替先后顺序。552 对请求的所有生成 token 均一致。各列从项目原有 W8A8 到动态分派版。

| 并发 | 图行数 | V8 投影数 | TTFT (ms) | TPOT (ms) | 输出吞吐 (token/s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 112/112 | 65.74 → 33.77 | 3.523 → 3.198 | 182 → 237 |
| 4 | 4 | 112/112 | 32.16 → 37.50 | 3.816 → 3.410 | 802 → 890 |
| 9 | 16 | 112/112 | 36.50 → 42.51 | 3.810 → 3.544 | 1857 → 1899 |
| 32 | 32 | 56/112 | 40.17 → 39.56 | 4.078 → 4.260 | 6134 → 5871 |

同进程 1、4、9、32 并发的 12 对测试中，分派版分别有 11、12、12、2 对的 TPOT 较低。32 行图只有 O 和 Down 投影选择了 V8。该档 TPOT 增加 4.45%，整体吞吐下降 4.27%。单层调优无法保证整模型更快。

Prefill 的运算实现相同，首 token 延迟波动较大。以 1 并发为例，原版 TTFT 约 28 至 101 ms，两组中位数差约 32 ms，同一对的时间差中位数只有约 5 ms。因此不将首 token 和吞吐量的全部变化归因于分派。首次尝试配对时，第二套图捕获的默认设备和 dtype 设置与模型初始化不同，预热输出校验失败，该轮数据已丢弃。统一设置后才进行了表中测试。

## 独立进程交叉检查

第一条命令分别按原版在先和分派版在先运行两轮，比较四个进程的输出。共 460 对请求，逐 token 一致。10 次测量的 TPOT 中位数在 1、4、9、32 并发时分别从 3.461、3.816、4.066、4.274 ms 变为 3.209、3.158、3.384、4.197 ms。32 并发的变化方向与同进程结果不同，建议在目标设备按真实负载复测。

## V9.1 缓存和增量标定


在 nano-vLLM 根目录激活 WSL 虚拟环境。依赖当前项目的 nanovllm/kernels/linear_int8.py 及其 CUDA 构建环境、PyTorch、Triton 和 safetensors。默认读取 /mnt/d/sdxx/models/Qwen3-0.6B/model.safetensors，其他本地模型目录可通过 --model 指定，需使用相同的首层投影命名和单文件格式。

```bash
export PYTHONPATH=.
lab=experiments/w8a8_dispatch
python -B "$lab/bench_dispatch.py"
python -B "$lab/bench_dispatch.py" --add-m 20
python -B "$lab/bench_dispatch.py" --add-m 20 --validate
```

默认 21 种 M 对应 4 种不同的 (N,K)，总计 84 组。追加 20 后共 88 组。程序先从 safetensors 头部读取权重尺寸，按 (M,N,K) 去重。全部命中时只读取元数据和缓存，不加载模型权重到显卡，也不编译融合内核。使用 --validate 会主动对本次请求的所有形状执行独立复测，包含已命中的形状，结果写入同目录的 .validation.csv。

| 参数 | 作用 |
|---|---|
| --sizes 1 16 | 只请求这两个 M 的所有投影 |
| --add-m 20 24 | 追加 M，重复值会自动去重 |
| --refresh --sizes 20 | 只重测 M=20，保留其他条目 |
| --cache-dir .cache/demo | 指定独立缓存目录，可用于复现首次标定 |
| --validate | 从磁盘加载选择表后，对比项目、V8 和实际分派路径的图回放 |

## 从哪里读代码

1. **nanovllm/kernels/w8a8/autotune.py** 的 prepare 负责集合差集。required 是想测的形状，entries 是已保存的字典。核心逻辑是 `missing = required - entries.keys()`。不管哪个算子获胜，都会存入字典。选择项目原版也意味着已经测过。
2. **bench_dispatch.py** 的 calibrate 只接收 missing。正序和反序各测一轮，比较激活量化、INT8 矩阵乘及 BF16 输出的总时间。两个实现都要通过逐元素对照和更换激活后的图回放检查。两轮中 V8 都至少节省 5% 才切换到 V8。每轮取 18 次测量的中位数，每次包含 12 次线性层调用。
3. **nanovllm/kernels/w8a8/runtime.py** 的 environment 负责匹配环境。摘要包括 GPU 型号与架构、SM 数量、驱动、PyTorch、CUDA、NVRTC、Triton、精度和测试参数。源码指纹覆盖参与计算的项目源码、V8 内核、写有编译参数的构建脚本和相关 CUDA 头文件。改变 M 列表不影响指纹。不同环境各有自己的文件，换回原环境仍可复用。
4. **runtime.py** 的 load_graph_linear 从磁盘读取匹配的表，返回 dispatch.py 中的 GraphLinear。只读加载不会触发标定。应在 CUDA Graph 捕获前调用一次，在图生命周期内保留 FusedMMA 实例。捕获时按实际输入行数选择。回放时不读文件，不再执行 Python 查表。更新策略后需要重新捕获受影响的图。

缓存位于 `$XDG_CACHE_HOME/nanovllm/w8a8_dispatch/`，未设置时使用 `~/.cache/nanovllm/w8a8_dispatch/`。每个 results 键形如 `"20,4096,1024"`，对应两轮的 project 和 v8 耗时（微秒）以及 chosen。缓存文件使用同目录临时文件原子替换，进程间用文件锁协调写入。不能解析的文件会被视为未命中，单项的算子名或耗时字段非法时只重测该项。只读分派在未命中时回退到项目实现。

## 验证

```bash
python -B "$lab/test_autotune.py"
python -B "$lab/test_dispatch.py"
```

第一组测试使用临时目录和模拟耗时，不依赖显卡。第二组需要 CUDA，覆盖回放、未知形状、偏置、FP16 和非连续输入的处理。

本次在 RTX 5070 Ti 上使用 Qwen3-0.6B 首层权重和随机 BF16 激活。首次标定 84 组，重启后重测 0 组。追加 M=20 后复用 84 组且只调优 4 组，再次重启后 88 组全部命中。35 组选用 V8，53 组保留项目实现。独立验证中 88 组均与项目的量化线性层逐元素一致。结果只覆盖单层和本机环境，不能直接推算整模型收益。
