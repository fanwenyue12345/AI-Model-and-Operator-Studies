# Softmax

> **本篇学习目标：** 理解 Softmax 的归一化定义、平移不变性、数值稳定实现，以及 Attention 中的归一化轴。

---

## 1. 计算任务

Softmax 把一组实数分数转换为非负且总和为 1 的权重，常用于分类输出和 Attention 权重。

![Softmax 从分数到归一化权重](../assets/softmax-pipeline.svg)

---

## 2. 数学原理

对向量 x=(x₁,…,xₙ)：

$$p_i=\operatorname{softmax}(x)_i=\frac{e^{x_i}}{\sum_{j=1}^{n}e^{x_j}}$$

因此 pᵢ≥0，且：

$$\sum_{i=1}^{n}p_i=1$$

Softmax 对整体平移不变：

$$\operatorname{softmax}(x+c\mathbf 1)=\operatorname{softmax}(x)$$

令 m=maxᵢxᵢ，可稳定地计算：

$$p_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}}$$

减最大值避免指数参数过大，降低溢出风险，不改变理论结果。

---

## 3. 手算实例

输入分数行向量：

$$
x=
\begin{bmatrix}
2&1&0
\end{bmatrix}
$$

最大值 m=2：

$$
x-m=
\begin{bmatrix}
0&-1&-2
\end{bmatrix}
$$

$$
e^{x-m}\approx
\begin{bmatrix}
1&0.3679&0.1353
\end{bmatrix}
$$

指数和约为 1.5032，因此：

$$
p\approx
\begin{bmatrix}
0.6652&0.2447&0.0900
\end{bmatrix}
$$

三项之和约等于 1。

---

## 4. Transformer 中的位置与 Shape

缩放点积注意力先计算：

$$S=\frac{QK^T}{\sqrt{d_k}}$$

若 S 的 shape 为 [B,H,Sq,Sk]，Softmax 通常沿最后一维 Sk（key / source sequence 轴）计算，输出 shape 不变。因果 mask 在 Softmax 前将不可见位置设为负无穷，对应概率变为 0。

---

## 5. 工程实现

稳定 Softmax 需要最大值归约、指数计算、指数和归约、归一化。长序列 Attention 中，Online Softmax 可分块维护最大值 m 和指数和 l，并在新块到来时重标定旧累积量。

FlashAttention 使用这种可合并统计量流式处理分块，避免完整注意力矩阵写入显存；它改变的是计算组织方式，不是 Softmax 的数学定义。

---

## 6. 常见误区

**误区 1：Softmax 对整个张量归一化。** 必须指定轴；Attention 通常对每个 query 的 key 维归一化。

**误区 2：减最大值改变概率。** 平移不变性保证结果不变。

**误区 3：Mask 设成 0 就是屏蔽。** Softmax 前设为 0 仍会得到正权重；应使用负无穷或足够大的负数，并处理整行全部被屏蔽的边界情况。

**误区 4：Online Softmax 是另一种概率定义。** 它是同一结果的流式计算方法。

---

## 延伸思考

请从数学定义重新推导核心公式，独立完成一个小例子，并说明 shape、数值精度与 GPU 执行之间的联系。
