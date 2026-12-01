# AI Model and Operator Studies

个人 AI 模型、Attention 算法与高性能算子工程知识库。

本仓库记录具体模型、算子和工程实现的学习过程与技术理解。目标不是收集课件或资料，而是把学到的内容重新推导、验证并整理成开发时可以查阅的技术手册。

## 知识体系

| 编号 | 专题 | 主要内容 | 当前状态 |
|---|---|---|---|
| [01 — ReWY](01_ReWY/README.md) | 模型与算法研究 | Delta-Rule Attention、反向敏感度、伴随方法、源码与实现 | 持续学习 |
| [02 — HiLS-Attention](02_HiLS-Attention/学习记录.md) | 模型与 Attention 研究 | 分层稀疏注意力、Chunk 检索、模型源码与 GPU Kernel | 学习与源码分析中 |
| [03 — Triton Operator Engineering](03_Triton-Operator-Engineering/README.md) | 算子编程与实现 | Triton 编程模型、Tile、Layout、并行算法、Runtime | 已建立基础笔记 |
| [04 — GPU Architecture & Performance](04_GPU-Architecture-and-Performance/README.md) | GPU 硬件与性能机制 | SM、Warp、内存层级、调度、Occupancy、Stall、NCU | 待系统整理 |
| [05 — FlashMLA & Attention Kernels](05_FlashMLA-and-Attention-Kernels/README.md) | 高性能 Attention Kernel | MLA、KV Cache、Split-KV、Online Softmax、TMA、Warp Specialization | 待系统整理 |
| [06 — Cross-Hardware Runtime](06_Cross-Hardware-Runtime/README.md) | 异构运行时与适配 | C++ Runtime、Backend、Driver、参数 ABI、CUDA/Ascend/MUSA 等 | 待系统整理 |
| [07 — Benchmark & Experiments](07_Benchmark-and-Experiments/README.md) | 实验与性能验证 | 正确性、精度、Benchmark、Profiler、性能归因 | 待系统整理 |
| [08 — Learning Log](08_Learning-Log/README.md) | 按日期保存学习过程 | 每日学习内容、问题、源码阅读、实验与修正 | 持续记录 |

## 内容组织原则

- **知识手册**回答“这个技术是什么、为什么这样设计、怎样实现、怎样验证”。
- **日期记录**保存学习过程和问题演变，不替代整理后的知识手册。
- 同一技术可以在不同专题中从不同角度出现：例如 TMA 的硬件机制放在 04，TMA 在 FlashMLA 中的具体使用放在 05。
- 区分已由源码/论文/官方文档确认的事实、解释性示例、个人理解和待验证假设。
- 性能结论必须注明硬件、软件版本、输入形状、数据类型、精度和计时边界。
- 不把计划中的实验写成已经完成的结果，也不把项目作者的成果写成个人创新。
- 不存放原始课件作为知识主体；只保留必要的技术出处和链接，正文由自己的理解重新组织。

## 与 AI-Infra-Knowledge-Base 的关系

本仓库以具体模型、算子和工程实现为中心；通用优化理论放在 [AI-Infra-Knowledge-Base](https://github.com/fanwenyue12345/AI-Infra-Knowledge-Base)。

例如，某个 FlashMLA Kernel 的 TMA 使用方式放在本仓库；TMA 的通用硬件机制、内存优化原则和性能模型放在通用优化知识库，并通过链接互相引用。

## 推荐阅读路径

GPU 基础与执行模型 → Triton 编程模型 → 并行算法与跨 Block 通信 → 算子实现 → Attention/MLA 案例 → Benchmark 与性能归因 → 异构运行时适配。

第三方项目和具体算法可以按实际研究需要交叉阅读，不要求严格线性完成。
