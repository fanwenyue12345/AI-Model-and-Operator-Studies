# Benchmark & Experiments

本专题保存算子正确性、数值精度和性能实验的可复现方法。目标是让性能结论能够被重新运行、比较和解释。

## 内容范围

1. **正确性验证**：参考实现、边界条件、随机输入、形状与 dtype 覆盖。
2. **数值精度**：绝对误差、相对误差、容差、累加精度和稳定性。
3. **计时边界**：Warmup、同步、CPU 计时、CUDA Event、CUDA Graph。
4. **性能指标**：Latency、Throughput、Bandwidth、FLOPs、Speedup。
5. **Profiler**：Nsight Systems 时间线、Nsight Compute Kernel 指标。
6. **实验记录**：硬件型号、驱动、CUDA/Triton/PyTorch 版本、编译选项、输入规模和重复次数。
7. **性能归因**：区分 Launch 开销、计算瓶颈、内存瓶颈、调度与同步瓶颈。

## 计划文档

- GPU Kernel Benchmark 的计时边界
- CPU Mode、CUDA Event 与 CUDA Graph
- 正确性和精度验证规范
- Nsight Systems 与 Nsight Compute 的分工
- 性能实验记录模板
- 从性能现象到根因假设的分析方法

## 实验记录最低要求

每组数据至少记录：GPU 型号、软件环境、输入形状、dtype、关键编译参数、预热方式、同步方式、重复次数、统计方式和基线实现。没有实际运行的数据必须明确标为估算或待验证。

## 关联专题

- [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md)
- [Triton 算子工程](../03_Triton-Operator-Engineering/README.md)
- [FlashMLA 与 Attention Kernels](../05_FlashMLA-and-Attention-Kernels/README.md)
