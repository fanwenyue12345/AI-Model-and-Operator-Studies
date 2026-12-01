# LU 分解（LU Decomposition）

> **本篇学习目标：** 理解 LU 如何记录高斯消元过程，掌握置换矩阵、三角求解与重复求解的优势。

---

## 1. 定义

LU 分解将方阵 A 表示为下三角矩阵 L 与上三角矩阵 U 的乘积：

$$A=LU$$

实际计算中，为避免零主元或改善稳定性，常进行行交换，写为：

$$PA=LU$$

P 为置换矩阵。

## 2. 从高斯消元理解 L 与 U

消元过程把主元下方元素变为 0，最终得到上三角矩阵 U。每一步使用的消元乘数记录在 L 的严格下三角位置，L 的对角线通常为 1。U 记录消元结果，L 记录消元过程。

## 3. 二阶矩阵例子

原矩阵为：

$$A=\begin{bmatrix}
2&1\\
4&3
\end{bmatrix}$$

第二行减去第一行的 2 倍：

$$R_2\leftarrow R_2-2R_1$$

逐元素展开：

$$
\begin{bmatrix}
2&1\\
4&3
\end{bmatrix}
\longrightarrow
\begin{bmatrix}
2&1\\
4-2\times2&3-2\times1
\end{bmatrix}
=
\begin{bmatrix}
2&1\\
0&1
\end{bmatrix}
$$

所以：

$$U=\begin{bmatrix}
2&1\\
0&1
\end{bmatrix}$$

消元乘数为 2，记录在 L 的左下角：

$$L=\begin{bmatrix}
1&0\\
2&1
\end{bmatrix}$$

验证：

$$
LU=
\begin{bmatrix}
1&0\\
2&1
\end{bmatrix}
\begin{bmatrix}
2&1\\
0&1
\end{bmatrix}
=
\begin{bmatrix}
2&1\\
4&3
\end{bmatrix}=A
$$

## 4. 为什么需要置换矩阵？

如果主元为零，无法继续除法；如果主元很小，舍入误差可能被放大。部分主元选取会在当前列选择绝对值较大的元素作为主元，并交换对应行。P 记录这些交换。

## 5. 利用 LU 求解 Ax=b

由 PA=LU：

$$LUx=Pb$$

引入 y=Ux，先求解：

$$Ly=Pb$$

再求解：

$$Ux=y$$

第一步为下三角系统前代，第二步为上三角系统回代。

## 6. 完整数值求解

取：

$$b=\begin{bmatrix}
3\\
7
\end{bmatrix}$$

解 Ly=b，得到 y₁=3、y₂=1。再解 Ux=y，得到 x₂=1、x₁=1。因此：

$$x=\begin{bmatrix}
1\\
1
\end{bmatrix}$$

代回 Ax=b，得到 [3,7]ᵀ，验证成立。

## 7. 消元结构图

![LU 分解将消元乘数与上三角结果分开保存](../assets/lu-elimination.svg)

## 8. 复杂度与应用

稠密 n 阶矩阵 LU 分解约 O(n³)，分解后每次三角求解约 O(n²)。若 A 固定而 b 多次变化，只需分解一次。LU 用于线性系统、隐式时间推进、有限元与数值模拟。稀疏情形还需关注填充和排序。

---

## 延伸思考

请尝试从定义独立推导主要公式，并说明分解条件、信息保留方式及数值计算中的限制。