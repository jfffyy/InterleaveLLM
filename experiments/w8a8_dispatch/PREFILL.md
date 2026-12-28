# Day28 · 让 CPU 一次提交整段 Prefill

在 RTX 5070 Ti 上运行 Qwen3-0.6B，32 条请求各输入 64 个 token。两次各 30 轮的配对实验中，CUDA Graph 的首 token 延迟每轮都低于 Eager。两次的中位数降幅分别为 **7.54% 和 26.60%**。当前实现只在实验脚本里启用。

## 一张图怎样减少等待

假设 GPU 在第 30 微秒执行完内核 A，CPU 到第 37 微秒才开始提交内核 B，GPU 在第 40 微秒启动 B。那么两个内核之间有 10 微秒空隙，其中 7 微秒可以直接观察到 CPU 还没提交 B。余下 3 微秒还可能包含驱动、调度和启动开销。

Eager 模式逐次调用算子，CPU 可以提前提交后面的工作。当它跟不上 GPU 时，流上就会出现这样的空隙。CUDA Graph 预先记录内核与依赖关系，重放时 CPU 一次提交整张图。

在单独的 Nsight Systems 进程中，固定输入和 KV 位置，只采集一次模型前向到 logits 的区间。两种模式各测 6 次，内核名称和顺序完全一致。下表各列分别取中位数。

| 单次前向 | GPU 内核数 | 对应的主机启动调用数 | 内核耗时之和 | 相邻内核间隙之和 | 间隙中 CPU 尚未开始下次启动的时间 |
|---|---:|---:|---:|---:|---:|
| Eager | 928 | 928 | 32.32 ms | 16.36 ms | 6.52 ms |
| Graph | 928 | 1 | 34.00 ms | 0.33 ms | 0 ms |

最后一列已经包含在间隙里。这里的间隙只对应本次前向的 CUDA 流，不能推断整张显卡都在空闲。开启节点跟踪会干扰提交速度，因此用未开启分析器的端到端测试衡量实际收益。

## 怎样保证前后做了相同的计算

两组共用同一份 W8A8 模型和 KV 池。使用原版 W8A8 投影以隔离 Prefill 的影响，Decode 都走引擎原有的 32 行图。每批输入总计 2048 个 token，没有历史缓存，贪心生成 32 个 token，忽略 EOS。

1. 预热后捕获模型前向和 logits 计算。调度、构造输入、采样和结果回填仍由原有代码运行。
2. 更换 token ID 和物理页，先跑 Eager 并保存 logits 和所有层的有效 KV，再清零目标区域、重放图。检查两次结果逐元素相同。
3. 正常生成时，把输入 ID、位置、KV 写入槽位、两组累积长度和采样下标复制到地址固定的张量里，再重放一次。复制的开销包含在 TTFT 里。
4. 每轮两组接收相同请求，交替先跑，逐条核对生成 token。每组先预热 2 轮。每次实验有 960 条计时请求，每批后续 31 次 Decode 图重放均经过计数验证。

## 无分析器的端到端结果

| 实验 | Eager TTFT | Graph TTFT | 逐对节省时间的中位数 | Eager 总吞吐 | Graph 总吞吐 |
|---|---:|---:|---:|---:|---:|
| 第一次 | 40.79 ms | 37.72 ms | 2.79 ms | 6,028 token/s | 6,266 token/s |
| 第二次 | 51.66 ms | 37.92 ms | 13.95 ms | 5,619 token/s | 6,181 token/s |

计时从整批已分词请求入队开始。TTFT 截止到首 token 返回 CPU，吞吐统计全部输出直到整批完成。使用 Linux 的 CLOCK_MONOTONIC_RAW，避免与此前使用 perf_counter 的实验直接相减。百分比按两组各自的中位数计算，逐对节省时间先对同一轮做差再取中位数。第二次 Eager 波动更大，不能把 26.60% 当作固定收益。

捕获本身用时约 117 至 126 ms，未计入稳态 TTFT。第二次在清理空闲显存后，PyTorch 的活跃张量分配量增加 9.27 MiB，保留显存增加 262 MiB。二者不能相加。后一个数字包含图内存池的空间，具体数值受分配器状态影响。

## V13 实验 · 总 token 数相同，怎么选图

现在可以让两张图同时留在显存里。每张图都有自己的输入缓冲区和输出。用字典保存图，键是 `(请求数, 每条长度)`。这里只考虑一次完成、无历史缓存、每行都采样的等长 Prefill。

| 输入 | 32 条各 64 个 token | 16 条各 128 个 token |
|---|---:|---:|
| 总 token 数 | 2048 | 2048 |
| 累积边界 cu_seqlens_q | 0, 64, 128, …, 2048 | 0, 128, 256, …, 2048 |
| 累积边界元素数 | 33 | 17 |
| 采样下标 sample_token_indices | 63, 127, …, 2047 | 127, 255, …, 2047 |
| 采样行数 | 32 | 16 |
| 图的键 | (32, 64) | (16, 128) |

累积边界包含开头的 0，所以请求数等于边界元素数减一。每一段的右边界减一就是该请求最后一个 token 的下标。

在 [profile_prefill.py](profile_prefill.py) 中，`prefill_key` 先检查是否有历史 KV、是否全部需要采样，再用 `total_tokens == batch * max_seqlen_q` 判断等长。这条等式成立，是因为每条长度都不超过最大值，只要一条比最大值短，总和就会变小。这里只读已有的主机元数据和张量形状。

`PrefillBuckets` 用键查字典。命中后，`FixedPrefill.replay` 将新 token、位置、KV 写入槽位、两组累积长度和采样下标复制到图已经绑定的地址，再调用 `replay()`。未命中或输入不匹配时执行原来的前向函数。Decode 继续使用已有的 Decode 图。

### 两张图交替重放

每组预热 2 轮、计时 10 轮，三种输入交替运行，分别与 Eager 比较。TTFT 取中位数。共 800 条计时请求，每条生成 32 个 token，全部与 Eager 输出相同。捕获后还更换了 token ID 和 KV 写入页，两张图的 logits 和有效 KV 数据都与 Eager 逐元素一致。

| 输入 | 执行路径 | Eager TTFT | 开启选图后的 TTFT |
|---|---|---:|---:|
| 32 × 64 | 图 A | 40.09 ms | 37.95 ms |
| 16 × 128 | 图 B | 40.05 ms | 37.84 ms |
| 16 条长 63，16 条长 65 | 回退 Eager | 40.60 ms | 39.76 ms |

最后一组也有 2048 个 token，但 32 × 65 = 2080，因此不能选图 A。这组两边实际都用 Eager，耗时差异说明短测存在波动。两张图捕获时 PyTorch 的保留显存分别增加约 262 MiB，合计约 524 MiB。选图仍只在实验进程内启用，正式引擎保持原有行为。

## V13 实验 · 让两张图复用临时显存

图 A 处理 32 × 64，图 B 处理 16 × 128。每次只运行一张图时，A 的临时计算结果用完后，B 可以复用那片显存。两张图仍有各自的输入张量、采样下标和输出。模型权重和 KV 缓存一直由引擎持有，未放进这次测量的图池。

### 看懂两行代码

在 [profile_prefill.py](profile_prefill.py) 的 `capture_buckets` 中，初始的 `pool` 是 `None`。打开 `--share-pool` 后，第一张图捕获完成时保存 `bucket.graph.pool()` 返回的池句柄。捕获第二张图时把句柄传给 `torch.cuda.graph`。两次使用同一个捕获流。

```python
# 示意代码，静态输入和预热已准备好
with torch.cuda.graph(graph_a, stream=stream):
    logits_a = forward_a()

with torch.cuda.graph(graph_b, pool=graph_a.pool(), stream=stream):
    logits_b = forward_b()
```

这里的 `graph_a.pool()` 用来告诉分配器可以从哪个池申请空间。它不包含 A 的输出值。项目中 [Decode 图捕获](../../nanovllm/engine/model_runner.py) 也使用了这个接口。

### 为什么可以连续重放 A

[PyTorch 2.8 文档](https://docs.pytorch.org/docs/2.8/notes/cuda.html#sharing-memory-across-captures)给出了按捕获顺序串行重放的安全用法。[PyTorch 开发版文档](https://docs.pytorch.org/docs/main/notes/cuda.html#sharing-memory-across-captures)进一步说明，互不依赖对方输出的独立图也可以共享池，前提是它们不并发运行。这里使用两个单独捕获的 CUDA Graph，遵循[同一捕获流的建议](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.graph.html)，只在指定的重放流上串行调用。

每次重放都写入本批输入和 KV 槽位。A 的下一次重放会覆盖 A 的 logits。只写 `old = logits` 会保留同一块显存的引用。[ModelRunner](../../nanovllm/engine/model_runner.py) 在下一次重放前已经完成采样，`sampler(...).tolist()` 返回的 token ID 在 CPU 上独立保存，因此无需复制整张 logits。要在重放后继续检查旧 logits，先保存所需数据，例如用 `logits.clone()`。单独同步不会保存旧值。

例如按 A、B 捕获，随后输入 A、A、A、B、A、B。原先的轮流选择规则会让第二、三次 A 回退。现在每次根据本批形状选图，六次都能命中。切换到其他流、形状不匹配或有历史缓存时，仍走原有路径。此改动仅用于独立实验，正式引擎的调度行为保持不变。

用 `--replay-order AAABAB` 验证了这一点。每轮六批后再加一批变长请求，计时 4 轮。24 次匹配输入都命中对应的图，4 次变长输入全部回退。768 条请求各生成 32 个 token，与 Eager 逐条一致。共享池保留量仍为 262 MiB。

### 实测省下多少显存

RTX 5070 Ti，PyTorch 2.8.0+cu128，Qwen3-0.6B。图 A、B 分别为 32 × 64 和 16 × 128。每组均从新进程启动。四组都在同一条侧流上捕获两张图。

| 捕获及重放顺序 | 方式 | 图池数量 | 两张图合计保留 | 其中仍分配给活跃张量 |
|---|---|---:|---:|---:|
| A → B | 独立 | 2 | 524 MiB | 13.91 MiB |
| A → B | 共享 | 1 | 262 MiB | 13.91 MiB |
| B → A | 独立 | 2 | 524 MiB | 13.91 MiB |
| B → A | 共享 | 1 | 262 MiB | 13.91 MiB |

两种顺序下，Prefill 图池的保留量都下降了 50%。这个比例只适用于本次两张图。其他形状可能需要更大的临时空间，更多长期保留的输出也可能让池继续增长。

每组预热 2 轮，计时 4 轮，每轮交替运行 A、B 和一批 63、65 交替的变长输入。四组共 1,280 条计时请求，生成的 32 个 token 均与 Eager 逐条一致。变长批次全部回退。独立验证还更换了输入和 KV 页，在下一次重放前逐元素检查有效 KV 与 logits。单元测试覆盖了改变顺序、重复请求、跨流和回退后的选择。

### 复现显存对照

从项目根目录依次执行。每条命令各用一个新进程，避免前一次捕获的显存池影响后一次。

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1
script=experiments/w8a8_dispatch/profile_prefill.py
out=.cache/day28/pool-repro
python -B "$script" --buckets --rounds 4 --output "$out/private_ab"
python -B "$script" --buckets --rounds 4 --share-pool --output "$out/shared_ab"
python -B "$script" --buckets --rounds 4 --reverse --output "$out/private_ba"
python -B "$script" --buckets --rounds 4 --reverse --share-pool --output "$out/shared_ba"
python -B "$script" --buckets --rounds 4 --share-pool --replay-order AAABAB --output "$out/aaabab"
```

每个目录的 `memory.csv` 在每张图捕获后记录一次累计值。先按池句柄去重，再用 `torch.cuda.memory_snapshot` 统计这些池的显存段。`reserved_mib` 表示保留量，`allocated_mib` 表示其中仍分配给活跃张量的部分。比较两张图的总量时直接读最后一行。

## V13 实验 · 同一张图，采样行数可以变吗

可以。[profile_dynamic_head.py](profile_dynamic_head.py) 把 CUDA Graph 的终点放在 Transformer 输出处。每轮处理 1024 个 token，Qwen3-0.6B 为每个 token 输出 1024 个数，所以四次重放的 `hidden_states` 形状都是 `[1024, 1024]`。图外，LM Head 只取本轮已完成输入的请求对应的行，再为每一行计算 151936 个词表分数。

以 A、B、C、D 四条请求为例。它们的输入长度依次是 100、200、300、800。第一轮预算只有 1024，D 分到 `1024 - 100 - 200 - 300 = 424` 个 token。

| 请求 | 本轮在扁平数组中的下标 | 已处理 / 总长度 | 传给 LM Head 的行 |
|---|---:|---:|---:|
| A | 0 至 99 | 100 / 100 | 99 |
| B | 100 至 299 | 200 / 200 | 299 |
| C | 300 至 599 | 300 / 300 | 599 |
| D | 600 至 1023 | 424 / 800 | 跳过 |

`cu_seqlens_q = [0, 100, 300, 600, 1024]` 划分注意力计算的请求边界。D 占用最后一段，已经写入 424 个位置的 KV。采样用的 `sample_token_indices = [99, 299, 599]` 由 `StepPlan.get_sample_indices()` 生成。下标 1023 只对应 D 的第 424 个输入 token，还要再读 376 个才能预测第一个输出。

在 `DynamicHeadGraph.__call__` 中，先把 token、位置、KV 写入槽位和累积长度复制到固定地址。然后执行下面两步。

```python
self.graph.replay()  # 每次都运行 Transformer，更新 KV
return self.model.compute_logits(self.hidden) if do_sample else None
```

`ParallelLMHead.forward` 从当前上下文读取采样行号。`ModelRunner._run` 按请求下标把采样结果填回原位置。即使本轮四条请求都没有读完，KV 写入仍然会执行。

### 单图重放的实测结果

在 RTX 5070 Ti、Qwen3-0.6B、W8A8 投影层和 BF16 KV 上，四组输入使用同一张图。每组在空 KV 池上分别运行 Eager 和图重放，比较隐藏状态、整个 KV 池、实际生成的 logits 和贪心采样结果，四组均逐元素一致。第 3、4 组用手工安排的分块测试多个请求同时未完成的情况。

| 本轮各请求处理量 | 读完的请求 | 采样行号 | logits 形状 | 采样结果 |
|---|---|---|---|---|
| 256、256、256、256 | A、B、C、D | 255、511、767、1023 | [4, 151936] | [198, 1064, 220, 198] |
| 100、200、300、424 | A、B、C | 99、299、599 | [3, 151936] | [558, 311, 198, None] |
| 100、200、300、424 | B、D | 299、1023 | [2, 151936] | [None, 71, None, 198] |
| 256、256、256、256 | 无 | 空 | 跳过 LM Head | [None, None, None, None] |

再把第 2 组的输入长度交给真实调度器，让每条请求生成两个 token。第一轮重放图，D 的缓存长度达到 424。第二轮有 3 个 Decode token 和 D 剩余的 376 个 Prefill token，走原有混合执行路径，D 的缓存达到 800 并生成首个 token。第三轮只有 D 做一次 Decode，完成后释放 KV。两种执行方式产生的 8 个 token 完全一致。

实验限定为 4 条无历史 KV 的请求、总计 1024 个 token、每条本轮最多 512 个。512 是捕获时固定的上限，实际长度由累积边界给出。超出范围时使用引擎原有路径。实验关闭了引擎自带的 Decode 图，单独捕获这张 Prefill 图，验证正确性，未测量提速。

```bash
PYTHONPATH=. HF_HUB_OFFLINE=1 python -B experiments/w8a8_dispatch/profile_dynamic_head.py
```

结果保存在 `.cache/day28/dynamic-head/` 下。`dynamic-head.csv` 记录四组受控输入，`generation.csv` 记录真实调度的三个步骤。

下一步见 [V13 尾部填充和选桶实验](PADDING.md)。这次保留图外采样，允许实际 token 总数小于桶容量，并测量填充对首 token 延迟的影响。

## 复现单图与分桶实验

在项目根目录激活 Linux 或 WSL 环境。默认模型路径为 `/mnt/d/sdxx/models/Qwen3-0.6B`，可通过 `--model` 替换。

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1
lab=experiments/w8a8_dispatch
out=.cache/day28/repro-prefill
python -B "$lab/profile_prefill.py" --rounds 30 --output "$out"
python -B "$lab/profile_prefill.py" --rounds 30 --output "$out/repeat"
python -B "$lab/profile_prefill.py" --buckets --rounds 10 --output "$out/buckets"
python -B -m unittest discover -s "$lab" -p 'test_*.py'
```

以下步骤需要 Nsight Systems CLI。脚本用 NVTX 范围选出 CPU 启动调用，再按 correlationId 关联 GPU 内核，避免 GPU 记录恰好跨过 CPU 标记边界时漏掉事件。

```bash
nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o "$out/prefill" \
  python -B "$lab/profile_prefill.py" --trace 6 --output "$out"
nsys export --type sqlite --output "$out/prefill.sqlite" "$out/prefill.nsys-rep"
python -B "$lab/read_prefill_trace.py" "$out/prefill.sqlite"
```
