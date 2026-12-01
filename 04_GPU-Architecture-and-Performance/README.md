# GPU Architecture & Performance

本专题解释 GPU 为什么能够并行执行，以及硬件资源、调度机制和指令行为怎样影响 Kernel 性能。重点不是罗列指标，而是建立从硬件机制到性能现象的因果理解。

## 内容范围

1. **执行结构**：GPU、GPC、SM、CTA/Block、Warp、Thread，以及 Grid 到 SM 的调度关系。
2. **存储层级**：Register、Shared Memory、L1/L2 Cache、HBM/Global Memory。
3. **并行度与资源**：Occupancy、寄存器压力、Shared Memory 占用、Waves Per SM、Tail Effect。
4. **指令执行**：Warp Scheduler、Eligible Warps、Latency Hiding、指令数量和依赖链。
5. **性能阻塞**：Warp Stall、Memory Throttle、Math Pipe Throttle、Bank Conflict。
6. **分析工具**：Nsight Compute、Nsight Systems，以及如何从指标追到源头。

## 计划文档

- GPU 执行层级与 CTA 调度
- GPU 内存层级与数据搬运
- Occupancy、Waves Per SM 与 Tail Effect
- Warp Scheduler 与 Latency Hiding
- Warp Stall 和指令统计的正确解读
- Nsight Compute 性能分析流程

## 记录原则

指标名称和计数口径可能随 GPU 架构及 Nsight Compute 版本变化。记录具体指标时应附官方定义、硬件型号和工具版本；不能仅凭单个指标高低就断言根因。

## 关联专题

- [Triton 算子工程](../03_Triton-Operator-Engineering/README.md)
- [FlashMLA 与 Attention Kernels](../05_FlashMLA-and-Attention-Kernels/README.md)
- [Benchmark 与实验](../07_Benchmark-and-Experiments/README.md)
