# 归约计算（Reduction）

> **本篇学习目标：** 理解沿指定维度聚合的数学定义、输出 shape、数值误差和 GPU 并行归约。


![归约计算 Reduction示意图](../assets/reduction.svg)

---

## 1. 什么是归约？

归约把多个输入元素聚合为较少的输出元素。常见操作包括求和、求平均、最大值和最小值，通常会消去一个或多个维度。

---

## 2. 沿指定轴求和

设矩阵 A 的 shape 为 (m,n)。沿列方向求和（axis=1），输出向量 y 长度为 m：

$$y_i=\sum_{j=0}^{n-1}A_{ij}$$

沿行方向求和（axis=0），输出向量 z 长度为 n：

$$z_j=\sum_{i=0}^{m-1}A_{ij}$$

---

## 3. 数值计算例子

$$A=\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}$$

每行求和：

$$\operatorname{sum}(A,axis=1)=[6,15]$$

每列求和：

$$\operatorname{sum}(A,axis=0)=[5,7,9]$$

若 keepdim=true，归约轴保留为长度 1 的维度，例如每行求和的输出 shape 从 (2,) 变为 (2,1)。

---

## 4. 其他常见归约

平均值：

$$\operatorname{mean}(x)=\frac1N\sum_{i=1}^{N}x_i$$

最大值：

$$\operatorname{max}(x)=\max_i x_i$$

平方和：

$$\operatorname{sum\_sq}(x)=\sum_i x_i^2$$

求和的单位元为 0；求最大值时，空集合归约常以负无穷作为单位元。

---

## 5. 并行归约与数值精度

求和满足结合律，可以把输入分成多个块分别求和，再合并块结果。GPU 常用树形归约减少串行依赖深度。

浮点加法在有限精度下不严格满足结合律：

$$(a+b)+c\quad\text{可能不等于}\quad a+(b+c)$$

因此并行归约的求和顺序可能影响最后几位结果。

---

## 6. AI 与算子应用

Softmax 需要沿特征轴做最大值归约和指数和归约；LayerNorm、RMSNorm 需要计算均值、方差或均方根；损失函数也常对 batch 或 token 维度归约。

高性能 Kernel 需要确定归约轴、CTA 数据范围、线程内累加方式和跨 warp/CTA 的合并方式。

---

## 延伸思考

请说明输入与输出 shape、索引映射、stride 或存储行为，并尝试给出一个新的小型例子。
