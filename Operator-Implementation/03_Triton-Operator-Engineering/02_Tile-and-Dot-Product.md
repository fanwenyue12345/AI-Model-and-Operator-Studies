# 写一个两阶段向量点积：从 Tile 到跨 CTA 归约

给定两个长度相同的实数向量，点积要求把对应位置的数相乘，再把全部乘积加起来：


$$
d=\sum_{i=0}^{N-1}x_i y_i.
$$


乘法可以按元素分给不同并行任务；难点在最后一步：多个任务各自算完局部结果后，怎样合成一个标量？

## 1. 手算九对数

取：


$$
x=[1,2,3,4,5,6,7,8,9],
\quad
y=[2,-1,0,3,1,2,-2,1,2].
$$


假设每个 Triton Program 处理四个元素，即 Tile 宽度为 4。总共需要：


$$
P=\left\lceil\frac{9}{4}\right\rceil=3
$$


个 Program。

| Program ID | 候选下标 | 有效乘积 | 部分和 |
|---:|---|---|---:|
| 0 | 0, 1, 2, 3 | 2, −2, 0, 12 | 12 |
| 1 | 4, 5, 6, 7 | 5, 12, −14, 8 | 11 |
| 2 | 8, 9, 10, 11 | 18 | 18 |

最后一个 Tile 的下标 9、10、11 越界。Mask 将这些位置排除，加载时用 0 填充，因此不改变部分和。

第一阶段得到：


$$
partial=[12,11,18].
$$


第二阶段再求：


$$
d=12+11+18=\boxed{41}.
$$


## 2. 为什么需要两个 Kernel？

不同 CTA 不应随意对同一个普通内存地址执行写操作。若三个 CTA 都把自己的部分和写到同一个输出位置，写入会互相覆盖；若用原子加法，则需要处理原子竞争和初始化等问题。

两阶段方案让第一阶段的每个 CTA 写入独立位置：


$$
partial[p]=\sum_{i\in tile_p}x_i y_i.
$$


第二个 Kernel 再读取部分和并合并。它的优点是阶段边界清楚，不需要在同一个普通 Kernel 中实现全局 CTA 同步；代价是额外一次 Kernel 启动，以及部分和数组的一次写入和读取。

## 3. Triton 实现

完整示例见 [examples/dot_product.py](examples/dot_product.py)。核心第一阶段：

~~~python
@triton.jit
def dot_partials(X, Y, Partial, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    x = tl.load(X + offsets, mask=offsets < n, other=0.0)
    y = tl.load(Y + offsets, mask=offsets < n, other=0.0)

    tl.store(Partial + pid, tl.sum(x * y, axis=0))
~~~

第二阶段：

~~~python
@triton.jit
def sum_partials(Partial, Out, count, WIDTH: tl.constexpr):
    offsets = tl.arange(0, WIDTH)
    values = tl.load(Partial + offsets, mask=offsets < count, other=0.0)
    tl.store(Out, tl.sum(values, axis=0))
~~~

这里的 tl.sum 是每个 Program 内部对 Tile 做归约；第二个 Kernel 对部分和数组做最终归约。Triton 编译器负责将 Tile 运算映射到 Warp/Thread。

## 4. 代码里的几个关键参数

- BLOCK：每个 Program 处理的元素数，本例固定为 4，便于手算，不代表性能最优。
- count = triton.cdiv(n, BLOCK)：向上取整，得到第一阶段 Program 数。
- mask=offsets<n：防止最后一个 Tile 访问越界。
- other=0.0：越界位置以零参与后续计算。
- Partial + pid：每个 Program 写入自己的部分和槽位。
- WIDTH：第二阶段使用的 Tile 宽度。示例取不小于部分和数量的 2 的幂。

## 5. 正确性与实验边界

脚本检查了长度 1、4、5、9 以及长度 4096 的输入，并与 torch.dot 对照。示例限定为同一张 NVIDIA GPU 上、连续的一维 FP32 向量，长度范围 1–4096。块宽 4 是教学选择；真实性能应在目标设备上扫描 BLOCK、num_warps 等配置。

当前记录只做了代码语法检查和 CPU 手算核对；没有在 GPU 上执行，因此不报告 GPU 正确性测试或性能结果。

## 延伸阅读

- [Triton Vector Add Tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
- [tl.load](https://triton-lang.org/main/python-api/generated/triton.language.load.html)
- [tl.sum](https://triton-lang.org/main/python-api/generated/triton.language.sum.html)

本例借鉴澎峰科技陈浩、张宾《C++ Runtime 多后端与 Triton 算子开发》第 20 页的两阶段 Vdot 归约思路。这里实现的是实数 FP32 点积；完整复数 Vdot 还涉及共轭定义和复数数据布局。
