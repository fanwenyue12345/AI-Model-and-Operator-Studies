# Triton 算子开发：从计算问题到可运行 Kernel

本专题的主线不是按资料来源或技术名词分类，而是按照**真正开发一个算子时会经历的过程**组织：

```text
明确计算任务
   ↓
理解 GPU 如何执行并行任务
   ↓
用 Triton 描述数据和计算
   ↓
组织跨线程 / 跨 CTA 的算法
   ↓
编译、加载并启动 Kernel
   ↓
验证正确性与数值精度
   ↓
Profiling，定位瓶颈并优化
   ↓
将实现接入实际框架或不同硬件
```

这是一条学习和开发主线，不代表每个项目都严格按此顺序实现。实际开发中常常需要在算法、布局、编译和性能分析之间反复迭代。

## 1. 先明确算子要计算什么

开始写 Kernel 前，先明确：
- 数学定义、输入输出和张量形状；
- dtype、stride、layout、边界条件；
- 数值精度要求和参考实现；
- 输入规模范围，以及是否有变长、稀疏或不规则数据。

本专题已经用向量点积说明：先明确

$
d=\sum_i x_i y_i
$

再讨论如何拆分计算，而不是一开始就调 Block Size。

## 2. 理解 GPU 如何执行任务

需要逐步掌握：
- Grid、CTA/Block、SM、Warp、Thread 的关系；
- 一个 Kernel 的 CTA 如何分配到 SM；
- Warp 如何被调度，什么是可发射 Warp；
- Register、Shared Memory、L1/L2 Cache、Global Memory/HBM 的分工；
- 数据搬运、计算、同步为何会产生等待。

**当前状态：** 已初步讨论 CTA、Warp、SM、Waves Per SM、Tail Effect、Warp Scheduler 和内存层级；Triton Layout 与真实线程映射尚未系统展开。

## 3. 用 Triton 描述计算与数据布局

需要掌握：
- `@triton.jit`、Kernel Function、Device Function、Builtin；
- `tl.program_id`、`tl.arange`、`tl.load`、`tl.store`、mask；
- Tile、Grid、BLOCK_SIZE；
- Tensor Layout、每线程元素分配、Threads Per Warp、Warps Per CTA；
- Warp 内归约、跨 Warp 数据交换。

**当前状态：** 已通过向量点积示例介绍 Tile、Grid、mask 和 `tl.sum`；已完成 Tile、Program、CTA、Warp、Thread、BlockedLayout、SliceLayout 和 Layout Conversion 的概念性学习。具体线程映射、PTX/SASS 和性能影响仍需实测。

## 4. 设计并行算法与跨 CTA 协作

一个算子常常不止是逐元素计算。需要理解：
- Pointwise：逐元素计算；
- Reduce：多个元素合并为少量结果；
- Scan：计算前缀累计结果；
- Sort：利用 Histogram、Prefix Sum 和 Scatter 排序；
- 多 CTA 如何写入局部结果并合并；
- Atomic、Global Counter、Acquire/Release、Memory Ordering；
- Chained Scan 与 Decoupled Lookback 的跨 CTA 依赖。

**当前状态：** 已建立 Reduce、Scan、Radix Sort 的概念关系；已讨论 Two-Kernel Reduce、Atomic、Global Counter、Scan-then-Propagate、Reduce-then-Scan、Chained Scan 和 Decoupled Lookback。具体 Triton 实现和同步正确性还需要逐项验证。

## 5. 编译、运行和接入框架

理解 Kernel 从代码到设备执行的完整路径：
- JIT、constexpr、编译特化和缓存；
- Triton IR、Lowering、PTX/SASS 等编译产物；
- Compiler、Backend、Driver、Device、Stream；
- 参数签名、参数 ABI 和 Kernel Launch；
- PyTorch Dispatcher、ATen、Structured Kernel、Meta Function；
- C++ Runtime、CPython 扩展和多后端适配。

**当前状态：** 已讨论 PyTorch Dispatcher/Meta、`torchgen/gen.py` 静态分发辅助函数、Triton JIT 运行调用栈、NVIDIA Driver C 扩展、C++ Runtime 多后端及昇腾参数布局。部分源码细节需要固定版本后继续核实。

## 6. 验证、测量和优化

算子不能只“运行成功”，还要证明正确并解释性能：
- 参考实现与边界条件测试；
- dtype、精度、误差和数值稳定性；
- Warmup、同步、CPU 计时、CUDA Event、CUDA Graph；
- Nsight Systems 与 Nsight Compute；
- 指令数量、Occupancy、Waves、Warp Stall、Cache、Memory/Compute Throughput；
- Tiling、寄存器、Shared Memory、Bank Conflict、TMA、Pipeline、Warp Specialization；
- 从性能现象提出假设，再通过代码、PTX/SASS 和实验验证原因。

**当前状态：** 已讨论计时方法、Waves Per SM、Tail Effect、Executed Warp-Level Instructions、Warp Cycles Per Instruction、Stall Math Pipe Throttle；已分析 LayerNorm 和 FlashMLA 性能案例。还没有形成可复现的系统 Benchmark 流程。

## 7. 用真实算子串联全部知识

最终通过具体算子检验前面的知识是否真正掌握：
- 向量加法、向量点积；
- Reduce、Scan、Sort；
- LayerNorm；
- Matmul；
- Attention / MLA / FlashMLA；
- 不同硬件上的算子适配。

每个案例都沿用同一条开发思路：计算定义 → 数据布局 → 并行划分 → Kernel 实现 → 编译运行 → 正确性验证 → 性能分析 → 优化迭代。

## 当前已经形成的笔记

| 笔记 | 内容 |
|---|---|
| [C++ 怎样启动一个 Triton 算子？](01_Runtime-and-Compilation.md) | Runtime、Compiler、Backend、Driver、参数布局 |
| [写一个两阶段向量点积](02_Tile-and-Dot-Product.md) | Tile、Grid、mask、局部归约与跨 CTA 合并 |
| [从 Reduce 到 Scan，再到稳定排序](03_Reduce-Scan-and-Sort.md) | 并行算法、前缀和与排序 |

代码示例：[examples/dot_product.py](examples/dot_product.py)。该示例目前未标记为 GPU 实测结果。

## 后续学习顺序

下一步优先补齐 **GPU 执行模型与 Triton Layout**，尤其是一个 Tile 中的数据怎样分配给线程和 Warp。随后用小型算子练习 Pointwise、Reduce、Scan，再进入更复杂的 Matmul 和 Attention Kernel。

通用 GPU 原理可参考 [GPU Architecture & Performance](../04_GPU-Architecture-and-Performance/README.md)；Attention 的具体实现可参考 [FlashMLA & Attention Kernels](../05_FlashMLA-and-Attention-Kernels/README.md)；运行时跨硬件适配可参考 [Cross-Hardware Runtime](../06_Cross-Hardware-Runtime/README.md)；测试规范可参考 [Benchmark & Experiments](../07_Benchmark-and-Experiments/README.md)。

## 记录原则

- 先把已经学到的内容写清楚，没学到的只列为待学习，不提前填充结论。
- 解释性例子、源码确认的事实和未验证假设必须区分。
- 性能数据必须注明硬件、软件版本、输入形状、dtype 和计时边界。
- 本专题沉淀算子开发知识；按日期的连续学习过程放在 [Learning Log](../08_Learning-Log/README.md)。
