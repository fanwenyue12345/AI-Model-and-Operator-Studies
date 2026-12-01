# Triton 算子工程

这个专题从一个具体问题开始：**数学计算怎样变成 GPU 上可执行、可验证、可优化的 Kernel？**

内容不是课件逐页转录，而是把运行时、编程模型和并行算法重新组织成可以独立阅读的技术笔记。每篇先解释问题，再给出数学关系、执行过程、代码例子和适用边界。

| 阅读顺序 | 内容 | 读完要能回答 |
|---|---|---|
| [1. C++ 怎样启动一个 Triton 算子？](01_Runtime-and-Compilation.md) | Runtime、Compiler、Backend、Driver、参数布局 | 编译和启动分别由谁负责？换硬件时哪些接口会变？ |
| [2. 写一个两阶段向量点积](02_Tile-and-Dot-Product.md) | Tile、Grid、mask、块内归约、跨块合并 | 为什么多个 CTA 不能随意写同一个输出？ |
| [3. 从 Reduce 到 Scan，再到稳定排序](03_Reduce-Scan-and-Sort.md) | Reduce、Prefix Scan、Radix Sort、Decoupled Lookback | 为什么排序需要前缀和？块间依赖怎样处理？ |

## 代码实验

[examples/dot_product.py](examples/dot_product.py) 是一个两阶段 FP32 向量点积示例。它面向安装了 PyTorch、Triton 和 NVIDIA GPU 的环境；当前只做了代码语法和 CPU 手算核对，没有声称已在 GPU 上实测。

## 记录边界

- 区分课件/源码中明确给出的事实、为解释而构造的教学例子，以及尚待验证的推断。
- 不把某个后端的接口细节推广为所有硬件的共同规则。
- 性能结论必须注明硬件、软件版本、输入形状、数据类型和计时边界。
- 通用 GPU 理论放在 [AI-Infra-Knowledge-Base](https://github.com/fanwenyue12345/AI-Infra-Knowledge-Base)，本专题保留具体算法和工程实现。

## 学习来源

- 澎峰科技，陈浩、张宾：《C++ Runtime 多后端与 Triton 算子开发》。
- 北京智源人工智能研究院，陈飞宇：《Reduce、Scan 和 Sort 算子的 Triton 实现 & Block 间通信》，2025-08-17。
