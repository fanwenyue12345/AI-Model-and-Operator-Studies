# QR 分解（QR Decomposition）

> **本篇学习目标：** 理解正交化构造、QR 的代数性质，以及 QR 如何用于最小二乘求解。

---

## 1. 定义与形状

矩阵 A 可分解为：

$$A=QR$$

Q 的列向量正交归一，R 为上三角矩阵。对 m≥n 的满列秩矩阵，经济型 QR 中 Q 为 m×n，R 为 n×n。

---

## 2. 为什么要正交化？

若 Q 的列向量两两正交且长度为 1，则 QᵀQ=I。因此：

$$\|Qx\|_2^2=x^TQ^TQx=\|x\|_2^2$$

正交变换保持欧氏长度，具有良好的数值性质。

---

## 3. Gram–Schmidt 构造

设 A 的列向量为 a₁,…,aₙ。先令：

$$q_1=\frac{a_1}{\|a_1\|_2}$$

随后从 aⱼ 中减去在已有正交方向上的投影：

$$u_j=a_j-\sum_{i=1}^{j-1}(q_i^Ta_j)q_i$$

再归一化：

$$q_j=\frac{u_j}{\|u_j\|_2}$$

投影系数组成上三角矩阵 R。经典 Gram–Schmidt 在有限精度下可能丢失正交性，数值库常用 Householder 反射或 Givens 旋转。

---

## 4. 数值例子

取两个列向量：

$
a_1=\begin{bmatrix}
1\\
0
\end{bmatrix},
\qquad
a_2=\begin{bmatrix}
1\\
1
\end{bmatrix}
$

先归一化得到：

$
q_1=\begin{bmatrix}
1\\
0
\end{bmatrix}
$

a₂ 在 q₁ 上的投影系数为 1，因此：

$
u_2=a_2-q_1=
\begin{bmatrix}
0\\
1
\end{bmatrix},
\qquad
q_2=\begin{bmatrix}
0\\
1
\end{bmatrix}
$

$$Q=I,\qquad R=\begin{bmatrix}
1&1\\
0&1
\end{bmatrix}$$

于是 QR=A。

---

## 5. 结构可视化

![QR 分解：由投影构造正交基](../assets/qr-orthogonalization.svg)

Q 提供正交基，R 记录原列向量在正交方向上的组合系数。

---

## 6. 最小二乘

当 Ax=b 无精确解时，最小二乘寻找使 ||Ax−b||₂ 最小的 x。若 A=QR 且 Q 列正交归一，则问题可化为：

$$Rx=Q^Tb$$

对满列秩矩阵，R 为可逆上三角矩阵，使用回代即可求解。与直接构造 AᵀA 相比，QR 通常数值更稳定。

---

## 7. 应用

QR 用于最小二乘、正交化、特征值算法和数值优化。它是科学计算中常见的稳定矩阵分解。

---

## 延伸思考

请尝试从定义独立推导主要公式，并说明分解条件、信息保留方式及数值计算中的限制。
