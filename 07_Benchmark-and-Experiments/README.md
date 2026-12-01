# Benchmark & Experiments

本目录是算子开发主线中的**验证与性能实验参考区**。正确性、精度和性能测量不是开发最后才补的步骤，而是贯穿每次实现与优化迭代。

## 主要内容

- 正确性验证：参考实现、边界条件、随机输入、形状与 dtype 覆盖。
- 数值精度：绝对误差、相对误差、容差、累加精度和稳定性。
- 计时边界：Warmup、同步、CPU 计时、CUDA Event、CUDA Graph。
- 性能指标：Latency、Throughput、Bandwidth、FLOPs、Speedup。
- Profiler：Nsight Systems 时间线、Nsight Compute Kernel 指标。
- 实验记录：硬件型号、驱动、CUDA/Triton/PyTorch 版本、编译选项、输入规模和重复次数。
- 性能归因：区分 Launch 开销、计算瓶颈、内存瓶颈、调度与同步瓶颈。

## 当前已讨论的内容

已解释 CPU Mode、CUDA Event、CUDA Graph 的计时边界；讨论过 Warmup、同步、Wrapper/Launch 开销，以及 NCU 的部分指令、Cache、Occupancy 和 Warp Stall 指标。尚未形成完整、可复现的 Benchmark 脚本和实验规范。

## 后续逐步补充

- GPU Kernel Benchmark 的计时边界
- CPU Mode、CUDA Event 与 CUDA Graph
- 正确性和精度验证规范
- Nsight Systems 与 Nsight Compute 的分工
- 性能实验记录模板
- 从性能现象到根因假设的分析方法

每组实验至少记录 GPU 型号、软件环境、输入形状、dtype、关键编译参数、预热方式、同步方式、重复次数、统计方式和基线实现。没有实际运行的数据必须明确标为估算或待验证。

**关联：** [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md) · [Triton 算子开发](../03_Triton-Operator-Engineering/README.md) · [FlashMLA 案例](../05_FlashMLA-and-Attention-Kernels/README.md)
