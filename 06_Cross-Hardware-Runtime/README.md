# Cross-Hardware Runtime

本专题研究同一套算子逻辑如何接入不同硬件，以及运行时如何屏蔽设备差异。重点是接口边界、参数 ABI、编译产物加载和执行调度，而不是假设不同设备可以直接复用同一份二进制。

## 内容范围

1. **Runtime 分层**：调用方、C++ Runtime、Compiler、Backend、Driver、Device、Stream。
2. **Backend 抽象**：统一接口、Policy-Based Design、模板与 Concept。
3. **编译和缓存**：JIT/AOT、Kernel Cache、编译特化和元数据。
4. **参数 ABI**：指针数组、连续参数 Buffer、类型宽度、对齐和 constexpr。
5. **硬件适配**：CUDA、Ascend、MUSA 及其他后端的运行时差异。
6. **Python/C++ 边界**：CPython 扩展、签名提取、元数据传递。

## 计划文档

- Runtime、Compiler、Backend 与 Driver 的边界
- C++ Policy-Based Backend 设计
- Kernel 参数 ABI 与动态参数打包
- Python 编译阶段与 C++ 启动阶段的协作
- 多硬件适配中的可移植性边界

## 记录原则

不同厂商 Runtime 的参数格式、同步语义、内存模型和二进制格式必须按官方接口分别确认。不要将 CUDA 的接口规则直接推广到其他设备。

## 关联专题

- [Triton 算子工程](../03_Triton-Operator-Engineering/README.md)
- [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md)
