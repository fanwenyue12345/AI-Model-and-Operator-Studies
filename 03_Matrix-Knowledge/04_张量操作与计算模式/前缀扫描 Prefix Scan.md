# 前缀扫描（Prefix Scan）

> **本篇学习目标：** 理解前缀和定义、inclusive/exclusive scan、结合运算要求，以及并行树形扫描的思想。

---

## 1. 什么是 Prefix Scan？

给定序列 x₀,x₁,…,xₙ₋₁，前缀扫描对每个位置输出从起点累积到当前位置的结果。以加法为例：

$$y_i=\sum_{j=0}^{i}x_j$$

这称为 inclusive scan，因为输出包含当前位置 xᵢ。

---

## 2. 数值例子

输入行向量：

$$
x=
\begin{bmatrix}
2&1&3&4
\end{bmatrix}
$$

逐步累积：

$$y_0=2$$

$$y_1=2+1=3$$

$$y_2=2+1+3=6$$

$$y_3=2+1+3+4=10$$

因此输出：

$$
y=
\begin{bmatrix}
2&3&6&10
\end{bmatrix}
$$

![前缀和扫描示意](../assets/prefix-scan.svg)

---

## 3. Inclusive 与 Exclusive Scan

Inclusive scan 包含当前位置：

$$y_i=\sum_{j=0}^{i}x_j$$

Exclusive scan 不包含当前位置：

$$z_i=\sum_{j=0}^{i-1}x_j$$

对输入 [2,1,3,4]，inclusive 结果为 [2,3,6,10]；exclusive 结果为 [0,2,3,6]，这里以 0 作为加法单位元。

---

## 4. 为什么并行扫描需要结合律？

Prefix Scan 适用于任何满足结合律的二元运算 ⊕：

$$(a\oplus b)\oplus c=a\oplus(b\oplus c)$$

结合律允许改变分组方式，但不要求交换律。因此并行扫描可以改变括号结构，却不能任意改变元素的先后顺序。

---

## 5. 并行扫描的树形思想

串行扫描的依赖深度为 O(n)。并行扫描可通过树形阶段先合并相邻区间，再把区间前缀传播到子区间。经典 Blelloch scan 包含 upsweep（向上归约）与 downsweep（向下传播）两个阶段。

![树形并行扫描的两个阶段](../assets/prefix-scan-tree.svg)

不同算法在总工作量、并行深度、同步次数和临时存储之间存在取舍。

---

## 6. AI 与 GPU 算子应用

前缀扫描用于线性注意力状态计算、序列偏移量构造、稀疏数据索引、压缩存储和并行分配。GPU 实现需要考虑 warp 内 scan、跨 warp 合并、跨 CTA 分段扫描和边界处理。

---

## 延伸思考

请说明输入与输出 shape、索引映射、stride 或存储行为，并尝试给出一个新的小型例子。
