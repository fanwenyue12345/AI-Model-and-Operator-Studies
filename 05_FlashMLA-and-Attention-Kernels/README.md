# FlashMLA & Attention Kernels

本专题以真实 Attention Kernel 为研究对象，连接 Attention 数学、KV Cache 数据组织、任务调度、GPU Kernel 实现和性能分析。

## 内容范围

1. **Attention 与 MLA 基础**：MHA/MLA 的计算结构、低维 latent 表示、解耦 RoPE。
2. **Decode 与 KV Cache**：Prefill/Decode 差异、KV Cache 布局、Paged/Blocked KV。
3. **Split-KV**：长序列切分、SM Partition、局部 Attention 结果。
4. **Online Softmax 与 Combine**：局部 max/sum/accumulator、LSE 和跨 Split 合并。
5. **Scheduler Metadata**：变长请求的工作量分配、Split 数量和前缀偏移。
6. **Kernel 执行机制**：TMA、Producer-Consumer、Warp Specialization、Pipeline、Tiling。
7. **性能研究**：分 Kernel Benchmark、NCU 指标、PTX/SASS、数据搬运与计算重叠。

## 计划文档

- MLA：从数学结构到 KV Cache
- Decode Attention 的访存特征
- Split-KV 为什么需要 Combine
- Online Softmax 与跨 Split LSE 合并
- 变长请求的 Scheduler Metadata
- FlashMLA Kernel 数据流与流水线
- Triton 与 CUDA 实现的性能差异分析

## 研究记录要求

必须区分官方实现事实、对源码的解释和性能根因假设。Cache Hit Rate、SM Throughput 或 Stall 指标是观察证据，不应直接等同于根因。性能对比要注明 GPU、软件版本、输入形状和计时范围。

## 关联专题

- [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md)
- [Triton 算子工程](../03_Triton-Operator-Engineering/README.md)
- [Benchmark 与实验](../07_Benchmark-and-Experiments/README.md)
