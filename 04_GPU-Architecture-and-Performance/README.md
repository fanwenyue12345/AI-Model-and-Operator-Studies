# GPU Architecture & Performance

本目录是算子开发主线的**硬件参考区**，不是独立课程。编写 Kernel、分析 Layout 或排查性能时，遇到硬件执行问题再查阅这里。

## 主要内容

- GPU、GPC、SM、CTA/Block、Warp、Thread 与 Grid 调度。
- Register、Shared Memory、L1/L2 Cache、HBM/Global Memory。
- Occupancy、寄存器压力、Shared Memory 占用、Waves Per SM、Tail Effect。
- Warp Scheduler、Eligible Warps、Latency Hiding、指令依赖。
- Warp Stall、Memory Throttle、Math Pipe Throttle、Bank Conflict。
- Nsight Compute / Nsight Systems 的指标与分析方法。

## 与算子开发主线的关系

- 写 Triton Kernel 时：理解 Tile、Warp、CTA 怎样映射到硬件。
- 调整 Block、Warp 数量和 Layout 时：分析寄存器、共享内存和 Occupancy。
- Kernel 运行偏慢时：从时间线、指令、访存和 Stall 指标寻找证据。
- 研究 TMA 或 Pipeline 时：理解数据搬运路径和硬件资源。

## 当前已讨论的内容

已初步讨论 CTA、Warp、SM、Waves Per SM、Tail Effect、Warp Scheduler、Executed Warp-Level Instructions、Warp Cycles Per Instruction 和 Stall Math Pipe Throttle。后续需要结合 GPU 型号及 Nsight Compute 官方指标定义进一步核实。

## 后续逐步补充

- GPU 执行层级与 CTA 调度
- GPU 内存层级与数据搬运
- Occupancy、Waves Per SM 与 Tail Effect
- Warp Scheduler 与 Latency Hiding
- Warp Stall 和指令统计
- Nsight Compute 性能分析流程

指标名称和计数口径可能随架构及工具版本变化。不能仅凭单个指标高低就断言根因。

**关联：** [Triton 算子开发](../03_Triton-Operator-Engineering/README.md) · [FlashMLA 案例](../05_FlashMLA-and-Attention-Kernels/README.md) · [Benchmark](../07_Benchmark-and-Experiments/README.md)
