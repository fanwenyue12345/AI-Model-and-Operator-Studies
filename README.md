# AI Model and Operator Studies

个人 AI 模型、Attention 算法与高性能算子研发知识库。

这个仓库的重点不是收集资料，而是把学习和研究中真正理解的内容整理成可复用的技术记录。对于算子方向，核心目标是逐步掌握：**明确计算任务 → 理解 GPU 执行 → 使用 Triton/CUDA 实现 → 验证正确性 → 分析性能 → 迭代优化 → 接入实际框架和硬件。**

## 一、主要研究项目

| 项目 | 研究主题 | 内容 |
|---|---|---|
| [01 — ReWY](01_ReWY/README.md) | 模型与算法研究 | Delta-Rule Attention、反向敏感度、伴随方法、源码与实现 |
| [02 — HiLS-Attention](02_HiLS-Attention/学习记录.md) | Attention 模型研究 | 分层稀疏注意力、Chunk 检索、模型源码与 GPU Kernel |
| [03 — Triton 算子开发](Operator-Implementation/03_Triton-Operator-Engineering/README.md) | 核心学习主线 | 从计算定义、GPU 执行模型、Triton 编程、并行算法，到编译运行、验证和性能优化 |

## 二、算子开发的学习主线

算子研发不是孤立地学习一组名词，而是围绕一次真实开发过程逐步建立能力：

```text
明确计算任务
    ↓
理解 GPU 如何执行并行任务
    ↓
用 Triton / CUDA 描述数据和计算
    ↓
组织并行算法与跨 CTA 协作
    ↓
编译、加载并启动 Kernel
    ↓
验证正确性与数值精度
    ↓
Profiling，定位瓶颈并优化
    ↓
接入框架或适配不同硬件
    ↓
在真实算子中反复验证
```

主线的详细内容、当前学习进度和下一步安排见 [03 — Triton 算子开发](Operator-Implementation/03_Triton-Operator-Engineering/README.md)。

## 三、辅助知识与案例入口

以下目录用于查找主线中需要的专项知识和真实案例。它们不是八个必须依次完成的课程，也不是互相独立的研究方向；实际学习时按问题需要交叉引用。

| 目录 | 用途 |
|---|---|
| [04 — GPU Architecture & Performance](Operator-Implementation/04_GPU-Architecture-and-Performance/README.md) | 查找 SM、Warp、内存层级、Occupancy、Stall、NCU 等硬件与性能知识 |
| [05 — FlashMLA & Attention Kernels](Operator-Implementation/05_FlashMLA-and-Attention-Kernels/README.md) | 查找 MLA、KV Cache、Split-KV、Online Softmax、TMA 等真实 Attention Kernel 案例 |
| [06 — Cross-Hardware Runtime](Operator-Implementation/06_Cross-Hardware-Runtime/README.md) | 查找 C++ Runtime、Backend、Driver、参数 ABI 和异构硬件适配 |
| [07 — Benchmark & Experiments](Operator-Implementation/07_Benchmark-and-Experiments/README.md) | 查找正确性、精度、计时方法、Profiler 和实验记录规范 |

这些目录的内容会随着实际学习逐步补充。尚未研究的部分保留为空缺或待学习状态，不提前编写成已掌握的结论。

## 四、知识记录原则

- 以自己的理解重新组织技术内容，不把原始资料逐页搬运进仓库。
- 公式要解释符号、张量形状、推导和适用条件。
- 区分源码/论文/官方文档确认的事实、解释性示例和待验证假设。
- 性能结论注明硬件、软件版本、输入形状、dtype、精度和计时边界。
- 不把计划中的实验写成已经完成的结果，也不把项目作者的成果写成个人创新。
- 日期日志保留学习过程；整理成熟的知识进入相应技术文章。

## 五、与通用优化知识库的关系

本仓库以具体模型、算子和工程实现为中心；通用优化理论放在 [AI-Infra-Knowledge-Base](https://github.com/fanwenyue12345/AI-Infra-Knowledge-Base)。

例如，某个 FlashMLA Kernel 的 TMA 使用方式和实验现象放在本仓库；TMA 的通用硬件机制、内存优化原则和性能模型放在通用优化知识库，并通过链接互相引用。
