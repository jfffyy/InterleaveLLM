# 长短请求如何共享一个调度步

[返回首页](../README.md) · [实验复现](experiments.md) · [KV Cache](kv-cache.md)

短请求 A 刚生成第一个 token，这时来了一个输入长度为 2,048 的长请求 B。每轮最多处理 512 个 token。**A 什么时候能拿到第二个 token？**

在 [原版 nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm/commit/bb823b3e06983d71485a8e1f23715ebd87d98ef8) 上，A 连续等了 4 轮。虽然 B 的输入已经分块，调度器每轮仍然优先处理 Prefill，直到第 5 轮才轮到 A 继续生成。

| B 到达后的调度轮次 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 |
|---|---|---|---|---|---|
| 原版实测 | B × 512 | B × 512 | B × 512 | B × 512 | A × 1 |
| 本项目开启混合调度 | **A × 1** + B × 511 | B × 512 | B × 512 | B × 512 | B × 1 |

这次回放中 A 只需再生成 1 个 token。混合调度让 A 提前 4 轮完成，B 的首个 token 则晚一轮生成。**这个项目研究如何在单张 GPU 上分配计算预算和 KV Cache，兼顾短请求的生成间隔、长请求的首 token 延迟和整体吞吐量。**

[复现双请求实验](experiments.md#replay) · [查看分块采样对照](experiments.md#sampling) · [回放在线负载](experiments.md#online)

## 从调度计划到混合批次

[自适应调度](../experiments/w8a8_dispatch/V27.md) 可在新请求积压时优先处理输入。[延迟感知模式](../experiments/w8a8_dispatch/V28.md) 还会保护等待过久的 Decode。[混合图分桶](../experiments/w8a8_dispatch/V29.md) 支持同一并发数下的变长输入。三个功能均按需启用，默认行为保持不变。使用示例、原版对照和限制见 [V30 实测报告](../experiments/w8a8_dispatch/V30.md)。

开启 `decode_first=True` 后，[调度器](../nanovllm/engine/scheduler.py) 先为 Decode 分配预算，再用剩余位置处理 Prefill。[执行器](../nanovllm/engine/model_runner.py) 按 `StepPlan` 把两类请求合成一次前向，只对需要采样的行计算 logits，并按请求顺序回填结果。默认含 Prefill 的批次走 Eager，浮点与 INT8 KV 缓存的纯 Decode 都支持 CUDA Graph。

单卡 BF16 Qwen3 使用默认 KV 时，可通过 [`graph_policy`](../experiments/w8a8_dispatch/V25.md) 为纯 Prefill 和混合批次启用 CUDA Graph。支持按历史频率或预计净收益预捕获，默认关闭。不同请求到达方式的结果见 [V26 原版对照和消融实验](../experiments/w8a8_dispatch/V26.md)。

在 RTX 5070 Ti 上用 Qwen3-0.6B 回放短、长、短三条请求。保持 CUDA Graph 开启，在同一进程内交替切换调度策略。下表为 [10 对回放](experiments.md#paired) 各项指标的中位数。

| 指标 | 默认调度 | 混合调度 |
|---|---:|---:|
| 首个短请求的最长输出间隔 | 75.91 ms | 30.24 ms |
| 长请求首 token 延迟 | 63.02 ms | 109.46 ms |
| 总输出吞吐量 | 463.70 token/s | 432.09 token/s |

这一轮中，首个短请求的最长停顿缩短了 60.2%，长请求首 token 延迟增加了 73.7%。再测 10 对时，这两项变化方向相同，吞吐量则从首轮下降 6.8% 变为小幅上升 2.1%。这组小样本还无法确定吞吐量的变化方向。

## 跳过中间分块的词表投影和采样

在 RTX 5070 Ti 上用 Qwen3-0.6B 做单请求对照，输入 2,048 个 token，每轮预算 512，贪心生成 1 个 token。

| 每个请求的统计 | [优化前 `a665110`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/a665110c1b9e23890d2d68646aecb8ea8717c5dc) | [优化后 `593501a`](https://github.com/jfffyy/nano-vllm-mixed-workloads/commit/593501ada60eb72e59fc3b1d7d0596a4e39059d5) |
|---|---:|---:|
| Transformer 前向次数 | 4 | 4 |
| LM Head 调用次数 | 4 | 1 |
| 采样器调用次数 | 4 | 1 |
| 输出 token ID | 291 | 291 |

前三轮要预测的 token 都已经包含在输入中。[ModelRunner](../nanovllm/engine/model_runner.py) 仍计算并写入 KV，只有整批请求都还没读完输入时，才跳过词表投影和采样。5 组输入长度的输出 ID 均与优化前一致。

单独跳过采样减少了中间分块的计算。保留原有调度顺序时，双请求复测中的 A 仍要等 4 轮。

运行 `python tests/test_chunked_prefill.py`，检查 `prompt=2048` 的四次前向。前三轮应为 `logits=[] calls=0`，最后一轮应为 `calls=1 sampled=1 appended=1`。
