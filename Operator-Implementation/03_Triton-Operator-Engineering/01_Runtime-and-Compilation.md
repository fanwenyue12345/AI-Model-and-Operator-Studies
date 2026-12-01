# C++ 怎样启动一个用 Triton 写的算子？

设想有一个 C++ 推理程序，需要把设备上的一组数乘以 3。计算规则只有一行 y[i] = 3 * x[i]，但设备还得知道去哪里读、往哪里写、总共有几个数。这个例子可以串起编译器和运行时的分工：编译器生成目标设备能执行的程序；运行时为本次调用选择程序、准备参数，再把任务交给设备驱动。

## 1. 先把一次调用拆开

Triton Kernel 通常用 Python 定义：

~~~python
import triton
import triton.language as tl

@triton.jit
def scale_kernel(x_ptr, y_ptr, n, factor, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < n
    x = tl.load(x_ptr + index, mask=valid, other=0.0)
    tl.store(y_ptr + index, x * factor, mask=valid)
~~~

令输入为 [1, 2, 3, 4, 5, 6]，factor=3，BLOCK=4。启动规模为：

\[
grid=\left\lceil\frac{6}{4}\right\rceil=2.
\]

第一个 Program 处理下标 0–3；第二个 Program 的候选下标为 4–7。最后两个位置越过长度边界，由 mask 屏蔽。输出为 [3, 6, 9, 12, 15, 18]。

| 参数 | 作用 | 调用时的含义 |
|---|---|---|
| x_ptr、y_ptr | 定位输入和输出 | 设备内存地址 |
| n | 访问边界 | 本例为 6，作为运行时参数传入 |
| factor | 乘数 | 本例为 3.0，作为运行时参数传入 |
| BLOCK: tl.constexpr | 每个 Program 处理的逻辑块宽 | 编译期常量，本例按 4 特化 |

这里要区分**设备地址**和**保存设备地址的主机变量**。CUDA 的 kernelParams 是一个参数地址数组：若主机变量 x_addr 保存输入 Tensor 的设备地址，参数数组中放的是 &x_addr，驱动再从该主机地址取出设备地址值。

## 2. Compiler 与 Runtime 分工不同

- **Compiler**：把 Triton 函数转换成目标后端可执行的 Kernel，并可能针对 dtype、constexpr、布局和编译选项生成不同特化版本。
- **Runtime**：处理函数签名和参数，查找或触发编译，管理 Kernel 缓存，准备启动配置。
- **Backend / Driver**：封装具体设备的二进制加载、参数传递和 Kernel 启动接口。
- **Stream**：设备侧的执行队列。将相关操作提交到同一条 Stream，可以保持这些操作的先后顺序。

因此，“C++ Runtime 启动 Triton Kernel”不意味着 C++ 重新实现了 Triton 编译器。课件介绍的 libtriton_jit 是一个 C++ 运行时封装，它连接 C++ 调用方、Python 侧 Triton 编译能力和具体硬件后端。

## 3. 为什么需要 Kernel Cache？

首次遇到某个编译配置时，需要产生对应的 Kernel。相同特化条件再次出现时，可以复用编译产物，避免重复编译。

缓存键必须区分会影响生成代码的条件。例如，把 BLOCK 从 4 改为 8，可能需要另一个特化版本；但每次输入地址变化通常不意味着要重新编译。

缓存键不是简单的“函数名”。它需要反映函数签名、constexpr、目标设备及其他影响编译结果的选项。

## 4. 多后端的真正难点：参数 ABI 不同

CUDA Driver API 的 cuLaunchKernel 接收 void** kernelParams，即参数地址数组。课件介绍的昇腾 rtKernelLaunch 路径则需要构建连续参数内存块，并传入该块及其大小。

这不是只改一个函数名就能解决的差异：参数类型、顺序、宽度和对齐都必须符合目标后端约定。

课件给出的解决思路分两阶段：

1. **编译阶段**：Python 脚本分析 Kernel 签名，识别运行时参数和 constexpr，生成 arg_layout 并写入 JSON 元数据。
2. **启动阶段**：C++ Runtime 读取 JSON，根据参数布局动态构建后端要求的连续 Buffer，再调用设备 Runtime。

例如，BLOCK 已经作为 constexpr 编入 Kernel，不应再作为普通运行时参数混入参数 Buffer。若打包时多插入一个字段，后续参数就可能错位。

这说明多后端抽象的目标不是假定所有设备 ABI 相同，而是把差异收敛到 Backend 的加载、参数打包和启动策略中。

## 5. 这套工程结构怎样分层？

课件中的项目结构可以概括为：

- include/：公共接口、模板类和 Backend Policy。
- src/：模板实例化、签名解析、编译调用和缓存管理。
- scripts/：Python 与 Triton 编译器之间的桥接，例如签名提取和独立编译。
- cmake/：选择后端、设置编译宏并链接相应依赖。
- examples/：端到端使用示例。

其中 Policy-Based Design 通过 C++ 模板和 Concept 约束后端必须提供的接口。它让通用 Runtime 逻辑尽量复用，而把硬件差异放在具体 Backend 中。

## 6. 关键认识

~~~text
Python 中定义 Triton Kernel
        ↓
分析签名 / constexpr / 特化条件
        ↓
Compiler 生成目标后端 Kernel
        ↓
C++ Runtime 查缓存并准备参数
        ↓
Backend Driver 加载并启动
        ↓
GPU / NPU 执行
~~~

这条链路中，编译、缓存、参数 ABI 和设备启动是不同的问题。分析一个多后端 Runtime 时，应分别追踪它们，而不是把整个过程笼统地称为“调用 Triton”。

## 来源与边界

本篇依据澎峰科技陈浩、张宾《C++ Runtime 多后端与 Triton 算子开发》第 3–12 页重新组织。参数 Buffer 的具体字段宽度、对齐规则和额外参数由实际后端 ABI 决定，课件未提供完整通用规范。

- [libtriton_jit](https://github.com/flagos-ai/libtriton_jit)
- [NVIDIA CUDA Driver API：Kernel Execution](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html#kernel-execution)
- [Triton Vector Add Tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
