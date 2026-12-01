# Cross-Hardware Runtime

本目录是算子开发主线中的**工程接入与硬件适配参考区**。当一个 Kernel 已经能够表达并执行，需要接入 C++ Runtime、框架或其他硬件时，再深入这里。

## 主要内容

- Runtime 分层：调用方、C++ Runtime、Compiler、Backend、Driver、Device、Stream。
- Backend 抽象：统一接口、Policy-Based Design、模板与 Concept。
- 编译和缓存：JIT/AOT、Kernel Cache、编译特化和元数据。
- 参数 ABI：指针数组、连续参数 Buffer、类型宽度、对齐和 constexpr。
- 硬件适配：CUDA、Ascend、MUSA 及其他后端的运行时差异。
- Python/C++ 边界：CPython 扩展、签名提取、元数据传递。

## 当前已讨论的内容

已初步分析 C++ Runtime 的职责、Compiler 与 Driver 的边界、Backend Policy、Python 编译阶段生成参数布局元数据，以及 CUDA 与昇腾 Kernel 参数传递接口的差异。

这些内容来自一个具体的多后端 Runtime 设计案例。参数格式、对齐规则、同步语义和二进制格式都必须按实际后端 ABI 核实，不能推广成所有设备的统一规则。

## 后续逐步补充

- Runtime、Compiler、Backend 与 Driver 的边界
- C++ Policy-Based Backend 设计
- Kernel 参数 ABI 与动态参数打包
- Python 编译阶段与 C++ 启动阶段的协作
- 多硬件适配中的可移植性边界

**关联：** [Triton 算子开发](../03_Triton-Operator-Engineering/README.md) · [GPU 架构与性能](../04_GPU-Architecture-and-Performance/README.md)
