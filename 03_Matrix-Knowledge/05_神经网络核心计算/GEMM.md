# GEMM（General Matrix-Matrix Multiplication）

> **本篇学习目标：** 理解矩阵乘法及缩放累加形式、维度规则、计算量和数据复用。

---

## 1. 计算任务

GEMM 是通用矩阵—矩阵乘法。A 的每一行与 B 的每一列做内积，形成输出矩阵中的一个元素。线性投影、MLP、QKᵀ 和 Attention 权重乘 V 都大量使用 GEMM。

![GEMM 行列乘法与输出 tile](../assets/gemm-computation.svg)

---

## 2. 数学原理

基本矩阵乘法：

$$C=AB$$

若 A 为 m×k，B 为 k×n，则 C 为 m×n，元素定义为：

$$C_{ij}=\sum_{r=1}^{k}A_{ir}B_{rj}$$

BLAS 常见形式：

$$C=\alpha AB+\beta C$$

α、β 为标量；当 β≠0 时，右侧旧 C 参与累加。

输出有 mn 个元素，每个元素约需 k 次乘法和 k 次加法，主要运算量约为 2mnk FLOPs。

---

## 3. 手算实例

$$
A=\begin{bmatrix}
1&2\\
3&4
\end{bmatrix},
\qquad
B=\begin{bmatrix}
5&6\\
7&8
\end{bmatrix}
$$

$$C_{11}=1\times5+2\times7=19$$

$$C_{12}=1\times6+2\times8=22$$

$$C_{21}=3\times5+4\times7=43$$

$$C_{22}=3\times6+4\times8=50$$

所以：

$$AB=\begin{bmatrix}
19&22\\
43&50
\end{bmatrix}$$

若 α=2、β=0，则输出为：

$$C=\begin{bmatrix}
38&44\\
86&100
\end{bmatrix}$$

---

## 4. Transformer 中的位置与 Shape

线性投影中，X：[B,S,H]，W：[H,H′]，Y：[B,S,H′]。把 B、S 合并为矩阵行数，可写成：

$$[BS,H]\times[H,H']\rightarrow[BS,H']$$

Q/K/V 投影、Attention 输出投影、MLP 上投影和下投影都可归结为 GEMM。

---

## 5. 工程实现

高性能 GEMM 将输出切成 tile，让一个 CTA / thread block 负责一块输出。A、B 的子块加载到片上存储或寄存器，在 K 维循环累加，最后写回 C。

关键因素包括数据复用、tile 尺寸、寄存器压力、occupancy、Tensor Core、访存布局和矩阵形状。数学 FLOPs 少不代表一定更快，实际性能还受内存带宽与启动开销影响。

---

## 6. 常见误区

**误区 1：GEMM 是逐元素相乘。** 正确理解：每个输出元素是 A 的一行与 B 的一列做点积；逐元素相乘是 Hadamard 积。

**误区 2：FLOPs 少一定更快。** 小矩阵可能无法充分占用 GPU，数据搬运与启动开销也可能占主导。

**误区 3：β≠0 时旧 C 可以不初始化。** 旧 C 是输入的一部分，必须具有确定值；β=0 时才无需读取旧 C。

**误区 4：shape 对上就能高效访问。** shape 决定数学上能否相乘，stride 和 layout 决定数据如何从内存访问。

---

## 延伸思考

请从数学定义重新推导核心公式，独立完成一个小例子，并说明 shape、数值精度与 GPU 执行之间的联系。
