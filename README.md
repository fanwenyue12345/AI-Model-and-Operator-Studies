# AI Model and Operator Studies

个人 AI 模型、Attention 算法与高性能算子研发知识库。

## 一、主要研究项目

| 项目 | 研究主题 | 内容 |
|---|---|---|
| [01 — ReWY](01_ReWY/README.md) | 模型与算法研究 | Delta-Rule Attention、反向敏感度、伴随方法、源码与实现 |
| [02 — HiLS-Attention](02_HiLS-Attention/学习记录.md) | Attention 模型研究 | 分层稀疏注意力、Chunk 检索、模型源码与 GPU Kernel |
| [03 — Matrix Knowledge](03_Matrix-Knowledge/README.md) | 数学基础知识 | 六类矩阵与张量计算：从线性代数到 Attention 模型计算 |
| [04 — Triton 算子开发](Operator-Implementation/03_Triton-Operator-Engineering/README.md) | 核心学习主线 | GPU 执行模型、Triton 编程、并行算法、验证和性能优化 |

## 二、算子开发主线

```text
明确计算任务 → 理解 GPU 执行 → 描述数据与计算
→ 组织并行算法 → 编译启动 Kernel → 验证正确性与精度
→ Profiling → 优化 → 接入框架或适配硬件
```

## 三、辅助知识与案例入口

| 目录 | 用途 |
|---|---|
| [GPU Architecture & Performance](Operator-Implementation/04_GPU-Architecture-and-Performance/README.md) | SM、Warp、内存层级、Occupancy、Profiler |
| [FlashMLA & Attention Kernels](Operator-Implementation/05_FlashMLA-and-Attention-Kernels/README.md) | MLA、KV Cache、Split-KV、Online Softmax、TMA |
| [Cross-Hardware Runtime](Operator-Implementation/06_Cross-Hardware-Runtime/README.md) | Runtime、Backend、Driver 和异构硬件适配 |
| [Benchmark & Experiments](Operator-Implementation/07_Benchmark-and-Experiments/README.md) | 正确性、精度、计时、Profiler 和实验规范 |

## 四、知识记录原则

- 以自己的理解重新组织技术内容，不搬运原始资料。
- 数学知识先给出定义、推导、性质、适用条件和计算过程，再连接工程应用。
- 公式优先采用 GitHub 可读的普通数学文本、Unicode 符号和代码块示意，不直接展示未渲染的 LaTeX 源码。
- 区分已验证事实、解释性示例和待验证假设。
- 性能结论注明硬件、软件版本、输入形状、dtype、精度和计时边界。

## 五、与通用优化知识库的关系

本仓库以具体模型、算子和工程实现为中心；通用优化理论放在 [AI-Infra-Knowledge-Base](https://github.com/fanwenyue12345/AI-Infra-Knowledge-Base)。
