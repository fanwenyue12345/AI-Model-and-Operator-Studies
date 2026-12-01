# Tile、Layout 与 GPU 线程映射

## 1. 为什么需要理解数据映射？

Triton 代码通常以 Tensor 和 Tile 为单位表达计算，但 GPU 最终由 Thread 执行指令。编译器必须回答：Tensor 中的每个元素由哪个 CTA、Warp、Lane 和 Register 持有？

可以把映射关系写成：


$$
\text{Tensor index}
\longrightarrow
(\text{CTA},\text{Warp},\text{Lane},\text{Register}).
$$


数据怎样分配，会影响 Global Memory 访存是否合并、线程之间是否需要通信、寄存器使用量和最终性能。因此，理解 Tile 之后，还需要理解 Layout。

## 2. GPU 执行层级

在 NVIDIA GPU 的常见执行模型中：

- **Grid**：一次 Kernel Launch 中的全部 CTA。
- **CTA / Thread Block**：可以独立调度到 SM 上执行的线程组。
- **SM**：执行 CTA、调度 Warp，并提供寄存器文件、Shared Memory 等资源的硬件单元。
- **Warp**：NVIDIA GPU 上通常由 32 个 Thread 组成，是重要的调度和执行单位。
- **Lane / Thread**：Warp 中的线程位置及线程本身。
- **Register**：线程私有的高速存储资源，用于保存计算中的值。

一个 CTA 可以包含多个 Warp；一个 SM 可以同时驻留多个 CTA，但数量受线程数、寄存器、Shared Memory 和架构限制影响。CTA 不等于 Warp，Warp 也不等于 Tile。

## 3. Tile 与 Triton Program

Tile 是逻辑数据块。Triton 以 Program 为单位描述一份 Tile 计算；在 NVIDIA 后端的常规执行映射中，一个 Program 通常对应一个 CTA。

例如，长度为 8 的向量，设每个 Program 处理 4 个元素：


$$
P=\left\lceil\frac{N}{BLOCK}\right\rceil
=\left\lceil\frac{8}{4}\right\rceil=2.
$$


- Program 0 处理下标 0–3。
- Program 1 处理下标 4–7。

典型索引表达式：

~~~python
pid = tl.program_id(0)
offsets = pid * BLOCK + tl.arange(0, BLOCK)
~~~

其中 `tl.program_id(0)` 得到当前 Program 在 Grid 第 0 维的编号；`tl.arange` 构造 Tile 内的逻辑索引。若最后一个 Tile 越过输入边界，需要用 mask 限制访问。

**重要区别：** Tile 是逻辑数据块，不等于一个 Warp，也不自动等于一个 CTA。Tile 中的元素如何分给 CTA 内的 Warp、Lane 和 Register，取决于编译器推导出的布局或显式指定的 Layout。

## 4. Thread、Warp 与元素分配

先看一个简单的均匀分配示例：一个 CTA 有 4 个 Warp，每个 Warp 32 个 Thread，因此共有：


$$
4\times32=128
$$


个 Thread。

若一个 Tile 有 128 个元素，在一线程一元素的简单映射下，每个 Thread 持有一个元素。若 Tile 有 1024 个元素，则平均每个 Thread 持有 8 个元素。但这只是数量关系；具体由哪个 Thread 持有哪些下标，必须看 Layout，不能仅凭元素总数推断。

在实际 Triton Kernel 中，一个 Thread 通常可以持有多个元素，这些值一般保存在该 Thread 的寄存器中。不同线程之间的元素分配方式决定后续访存和通信方式。

## 5. Layout：数据分配地图

Layout 描述 Tensor 元素在执行层级中的分布。对于 Gluon，一个 Layout 可以确定某个元素由哪个 Warp、Lane 和 Register 持有；它不是 Tensor 的数学值，也不是简单的内存地址。

### 5.1 BlockedLayout

Gluon 中常见的布局是：

~~~python
gl.BlockedLayout(
    size_per_thread=[...],
    threads_per_warp=[...],
    warps_per_cta=[...],
    order=[...],
)
~~~

四个参数的含义：

| 参数 | 含义 |
|---|---|
| `size_per_thread` | 每个线程在每个 Tensor 维度上持有多少元素 |
| `threads_per_warp` | 一个 Warp 的线程如何分布到 Tensor 各维度 |
| `warps_per_cta` | 一个 CTA 的 Warp 如何分布到 Tensor 各维度 |
| `order` | 维度分块和遍历的优先顺序 |

官方教程中的二维例子：

~~~python
gl.BlockedLayout(
    size_per_thread=[2, 4],
    threads_per_warp=[16, 2],
    warps_per_cta=[2, 2],
    order=[1, 0],
)
~~~

逐层计算：

- 每个 Thread 持有 (2\times4=8) 个元素。
- 每个 Warp 有 (16\times2=32) 个 Thread。
- 每个 CTA 有 (2\times2=4) 个 Warp。
- 一个基础 Block 覆盖的逻辑形状为：


$$
[2,4]\times[16,2]\times[2,2]=[64,16].
$$


因此基础 Block 包含：


$$
64\times16=1024
$$


个逻辑元素，也等于：


$$
8\times32\times4=1024.
$$


这说明 Layout 分别描述 Thread 内部、Warp 内部和 CTA 内部的数据分布。若 Tensor 形状大于基础 Block，编译器还需要按 Layout 继续平铺；若 Tensor 较小，也可能出现广播或重复分布，不能把上述乘积永远当成 Tensor 的实际元素总数。

### 5.2 order

对于二维 Tensor，`order=[1,0]` 表示优先沿第 1 维组织分块，再处理第 0 维；`order=[0,1]` 则相反。

如果矩阵按行连续存储，相邻列通常位于相邻内存地址。让相邻 Lane 访问连续列，通常更容易形成合并访存（coalesced access）。若相邻 Lane 访问跨行、跨步长的数据，可能产生更多内存事务。

因此，Layout 应与 Tensor 的实际 stride 和访问模式一起考虑，不能只根据逻辑形状选择。

### 5.3 SliceLayout

二维矩阵索引常常需要分别构造一维行索引和列索引，再广播组合成二维偏移：


$$
offset=i\cdot stride_0+j\cdot stride_1.
$$


Gluon 的 `SliceLayout` 从一个父 Layout 中去掉指定维度，得到低一维的布局。例如：

~~~python
row_layout = gl.SliceLayout(1, parent_layout)
col_layout = gl.SliceLayout(0, parent_layout)
~~~

它描述的是索引 Tensor 如何继承父布局的线程分布，不会把原始矩阵数据真的切成两块，也不表示发生了数据复制。

## 6. Layout 怎样影响性能？

### 6.1 Global Memory 合并访存

若一个 Warp 中相邻 Lane 访问相邻地址，硬件通常可以用较少的内存事务完成访问。若地址分散，可能需要更多事务，降低有效带宽。

因此，Layout 要考虑：
- Tensor 的物理 stride；
- 哪个维度连续；
- 相邻 Lane 访问哪些元素；
- Tile 形状和访问方向。

### 6.2 线程通信与归约

若一行数据分布在一个 Warp 的多个 Lane 中，求和通常需要 Warp 内通信，例如 shuffle 或编译器生成的等价操作。

若一行跨多个 Warp，局部结果还需要跨 Warp 合并，常见方式涉及 Shared Memory 和同步。

如果 Layout 让需要一起归约的数据集中在同一 Thread，或以合适方式分配在同一 Warp，就可能减少通信；但这种布局也可能不利于 Global Memory 合并访存。实际选择要同时考虑访存与计算。

### 6.3 Register 与 Occupancy

增大 `size_per_thread` 会让每个线程持有更多元素，可能增加寄存器需求，也可能减少某些线程间通信或重复加载。

寄存器使用增加可能降低一个 SM 能同时驻留的 Warp/CTA 数量；寄存器使用太少也不代表一定更快。应结合寄存器数量、Occupancy、访存和指令执行实测。

## 7. Layout Conversion

Gluon 使用 `gl.convert_layout(x, new_layout)` 将 Tensor 从一种分布转换为另一种分布。数学元素值不变，改变的是元素由哪些 Warp、Lane 和 Register 持有。

转换可能包括：
- 同一 Thread 内寄存器重排；
- Warp 内线程之间的数据交换；
- 跨 Warp 通过 Shared Memory 等机制搬运数据。

因此，Layout Conversion 的成本可能差异很大。跨 Warp 转换可能增加 Shared Memory 使用、同步和额外指令；若只是 Thread 内寄存器重排，成本则可能很低。

## 8. 普通 Triton 与 Gluon 的区别

普通 Triton 通常由编译器根据算子和上下文推导数据布局，开发者主要描述 Tensor 运算和 Tile。

Triton Gluon 提供更显式的布局控制，例如 `BlockedLayout`、`SliceLayout` 和 `convert_layout`。它适合需要精细控制数据分布、线程通信和访存方式的 Kernel。

因此：
- 普通 Triton 并不要求开发者手动给每个 Tensor 指定 Gluon Layout。
- Gluon Layout API 不能直接当作普通 Triton 的同一套接口。
- 两者共享 Triton 的编译与硬件执行基础，但编程抽象和布局控制方式不同。

## 9. 本节结论

```text
Tensor：逻辑数据
   ↓
Tile / Program：划分计算任务
   ↓
Layout：规定元素分配
   ↓
CTA / Warp / Lane / Register：落实到执行资源
   ↓
Global Memory 访问、线程通信、寄存器使用
   ↓
Kernel 性能
```

最重要的关系是：


$$
Layout
\rightarrow
数据分布
\rightarrow
访存与通信
\rightarrow
性能.
$$


Layout 不是单纯的格式标签，而是连接逻辑 Tensor 与 GPU 并行执行方式的映射描述。

## 10. 当前学习边界

本节已解释 Tile、Program、CTA、Warp、Thread、BlockedLayout、SliceLayout、order、Layout Conversion 的基本概念和相互关系。

尚未深入：
- Gluon 的 SharedLayout、MmaLayout 等专用布局；
- Linear Layout 的数学表示；
- 普通 Triton 编译器如何推导具体 Layout；
- 不同 Layout 生成的 PTX/SASS 差异；
- Layout 对 Reduce、Matmul、Attention 的真实性能影响。

这些内容应在后续源码阅读和实际 Kernel 实验中逐步补充。

## 参考资料

1. [Triton 官方：Tensor Layouts](https://triton-lang.org/main/getting-started/tutorials/gluon/layouts.html)
2. [Triton 官方：BlockedLayout API](https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.BlockedLayout.html)
3. [Triton 官方：Gluon Tutorials](https://triton-lang.org/main/getting-started/tutorials/gluon.html)
4. [官方 Layout 教程源码：02-layouts.py](https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/02-layouts.py)
5. [Triton Vector Add Tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
