# LU 分解求解线性系统

> **本篇学习目标：** 理解 PA=LU 的来源，并通过前代、回代求解 Ax=b；掌握同一矩阵对应多个右端项时的复用优势。

---

## 1. 从 Ax=b 到三角系统

若 A 可以分解为：

$$PA=LU$$

其中 P 为置换矩阵，L 为下三角矩阵，U 为上三角矩阵。原方程左乘 P：

$$PAx=Pb\quad\Rightarrow\quad LUx=Pb$$

这样一般线性系统就变成两个三角系统。

---

## 2. 为什么引入中间变量？

令：

$$y=Ux$$

则原方程变成：

$$Ly=Pb$$

求解顺序是：先解下三角系统 Ly=Pb，得到 y；再解上三角系统 Ux=y，得到 x。第一步称为前代，第二步称为回代。

---

## 3. 完整的 2×2 分解例子

原矩阵：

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

---

## 4. 用 LU 求解方程组

取：

$$b=\begin{bmatrix}
3\\
7
\end{bmatrix}$$

先求解 Ly=b：

$$
\begin{cases}
y_1=3,\\
2y_1+y_2=7.
\end{cases}
$$

得到 y₁=3、y₂=1。再求解 Ux=y：

$$
\begin{cases}
2x_1+x_2=3,\\
x_2=1.
\end{cases}
$$

所以：

$$x=\begin{bmatrix}
1\\
1
\end{bmatrix}$$

代回 Ax=b，得到 [3,7]ᵀ，解正确。

---

## 5. 置换矩阵为什么重要？

若消元时需要交换行，就不能简单写成 A=LU，而应写成 PA=LU。P 记录行交换。例如交换 2×2 矩阵的两行：

$$P=\begin{bmatrix}
0&1\\
1&0
\end{bmatrix}$$

左乘 P 会交换矩阵的两行。实际 LU 算法通常采用部分主元选取，以改善数值稳定性。

---

## 6. 复杂度与复用

稠密 LU 分解约 O(n³)；分解完成后，每个右端项只需两次三角求解，约 O(n²)。如果 A 固定而 b₁、b₂、…不断变化，LU 只需分解一次：

$$Ly_j=Pb_j,\qquad Ux_j=y_j$$

这就是 LU 在工程求解器中的重要复用价值。

---

## 7. 算法结构图

![LU 分解、前代与回代](../assets/lu-solve-flow.svg)

---

## 延伸思考

请从定义重新推导核心公式，并说明适用条件、计算过程和数值实现中的限制。
