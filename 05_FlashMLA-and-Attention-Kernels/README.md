# FlashMLA & Attention Kernels

本目录是算子开发主线中的**真实 Attention Kernel 案例区**。通过 MLA / FlashMLA 观察数学结构、任务调度、Kernel 数据流和硬件优化怎样结合。

## 主要内容

- Attention 与 MLA：MHA/MLA 的计算结构、低维 latent 表示、解耦 RoPE。
- Decode 与 KV Cache：Prefill/Decode 差异、KV Cache 布局、Paged/Blocked KV。
- Split-KV：长序列切分、SM Partition、局部 Attention 结果。
- Online Softmax 与 Combine：局部 max/sum/accumulator、LSE 和跨 Split 合并。
- Scheduler Metadata：变长请求的工作量分配、Split 数量和前缀偏移。
- Kernel 执行机制：TMA、Producer-Consumer、Warp Specialization、Pipeline、Tiling。
- 性能研究：分 Kernel Benchmark、NCU 指标、PTX/SASS、数据搬运与计算重叠。

## 当前已有的研究线索

已经讨论过一个 Triton Split-KV 实验实现：
- 预处理 Scheduler 根据变长请求长度划分 KV 工作量。
- Split-KV Kernel 对不同请求区间和 KV Partition 执行局部 Attention。
- Combine Kernel 根据各 Split 的 LSE 合并局部输出。
- 初步性能分析发现，Scheduler 和 Combine 的时间差异较小，主要关注点落在 Split-KV Kernel。
- 曾观察到 L1 Cache Hit Rate 差异，并提出 TMA 相关假设；后续尝试和分析提示，Cache Hit Rate 不能直接作为根因，TMA 也不保证带来加速。

以上属于当前讨论形成的分析线索，不等于根因已经确定。需要进一步对应具体 Kernel、输入配置、PTX/SASS 和 NCU 指标验证。

## 后续逐步补充

- MLA：从数学结构到 KV Cache
- Decode Attention 的访存特征
- Split-KV 为什么需要 Combine
- Online Softmax 与跨 Split LSE 合并
- 变长请求的 Scheduler Metadata
- FlashMLA Kernel 数据流与流水线
- Triton 与 CUDA 实现的性能差异分析

**关联：** [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md) · [Triton 算子开发](../03_Triton-Operator-Engineering/README.md) · [Benchmark](../07_Benchmark-and-Experiments/README.md)
