# GEMV（General Matrix-Vector Multiplication）

> **本篇学习目标：** 理解矩阵—向量乘法、逐行内积，以及 GEMV 与 GEMM 的数据复用差异。

---

## 1. 计算任务

GEMV 将矩阵每一行与输入向量做点积，得到输出向量的一个分量。

![GEMV：矩阵每一行与向量做点积](../assets/gemv-computation.svg)

---

## 2. 数学原理与 Shape

设 A 为 m×n，x 为 n 维列向量：

$$
y=Ax,
\qquad
y_i=\sum_{j=1}^{n}A_{ij}x_j
$$

常见缩放累加形式：

$$y=\alpha Ax+\beta y$$

当 β≠0 时，右侧原 y 也参与计算。

---

## 3. 手算实例

**输入矩阵：**

$$
A=
\begin{bmatrix}
1&2\\
3&4
\end{bmatrix}
$$

**输入列向量：**

$$
x=
\begin{bmatrix}
5\\
6
\end{bmatrix}
$$

**逐行计算：**

$$y_1=1\times5+2\times6=17$$

$$y_2=3\times5+4\times6=39$$

**输出列向量：**

$$
y=
\begin{bmatrix}
17\\
39
\end{bmatrix}
$$

---

## 4. Transformer 中的位置与 Shape

单个 token 的隐藏状态 x：[H]，权重 W：[H,H′]，输出 y：[H′]。批量 token 通常形成 GEMM；batch 很小或逐 token 解码时，计算可能更接近 GEMV。

具体属于 GEMV 还是 GEMM，取决于并发请求数、batch 和矩阵形状。

---

## 5. 工程实现

每个矩阵元素通常只参与一次乘加，数据复用较少，因此 GEMV 常受内存带宽限制。实现需关注行方向线程映射、连续读取、长行归约、输出写回和 warp / CTA 组织。

---

## 6. 常见误区

**误区 1：GEMV 不需要归约。** 每个输出 yᵢ 都要累加一整行的 n 个乘积，行内仍然需要 reduction。

**误区 2：GEMV 一定比 GEMM 简单且更快。** 两者工作负载不同；GEMV 算术强度通常较低，可能更受带宽限制。

**误区 3：解码阶段必然是 GEMV。** 批量解码、并发请求和矩阵形状可能让计算重新形成 GEMM 或分组矩阵乘法。

---

## 延伸思考

请从数学定义重新推导核心公式，独立完成一个小例子，并说明 shape、数值精度与 GPU 执行之间的联系。
