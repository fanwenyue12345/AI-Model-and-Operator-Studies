# RMSNorm（Root Mean Square Layer Normalization）

> **本篇学习目标：** 理解均方根缩放公式、与 LayerNorm 的差异，以及省去均值中心化后的计算结构。

---

## 1. 计算任务

RMSNorm 根据特征向量的均方根缩放各分量，不先减去均值。

![RMSNorm 平方、归约与缩放流程](../assets/rmsnorm-feature.svg)

---

## 2. 数学原理

对长度 H 的向量 x：

$$\operatorname{RMS}(x)=\sqrt{\frac1H\sum_{i=1}^{H}x_i^2+\epsilon}$$

RMSNorm 输出：

$$y_i=\gamma_i\frac{x_i}{\operatorname{RMS}(x)}$$

γᵢ 为可学习缩放参数，ε 用于数值稳定。标准 RMSNorm 不做均值中心化，通常也不包含 LayerNorm 中的 β 平移参数；模型实现可能有变体。

---

## 3. 手算实例

输入特征行向量：

$$
x=
\begin{bmatrix}
3&4
\end{bmatrix}
$$

$$\frac{3^2+4^2}{2}=12.5$$

忽略 ε：

$$\operatorname{RMS}(x)=\sqrt{12.5}\approx3.536$$

令 γ=1：

$$
y\approx
\begin{bmatrix}
0.849&1.131
\end{bmatrix}
$$

输出并不保证零均值，它只是按均方根缩放。

---

## 4. Transformer 中的位置与 Shape

输入 X：[B,S,H]，RMSNorm 通常沿最后一维 H 计算均方根，输出 shape 仍为 [B,S,H]。缩放参数 γ 的 shape 通常为 [H]。一些现代 Transformer 在 Attention 和 MLP 子层之前使用 RMSNorm。

---

## 5. 工程实现

RMSNorm 包含平方、求和归约、计算倒数均方根和逐元素缩放。它省去了 LayerNorm 的均值计算和中心化平方差计算。

实现可融合平方和归约与后续缩放；实际速度仍取决于 hidden 大小、数据类型、归约布局、访存和 Kernel 启动开销。

---

## 6. 常见误区

**误区 1：RMSNorm 只是 LayerNorm 换个写法。** LayerNorm 中心化后按方差缩放；RMSNorm 不减均值。

**误区 2：RMSNorm 输出均值为 0。** 不保证，例如 [3,4] 缩放后仍为正数。

**误区 3：RMSNorm 没有可学习参数。** 常见形式仍有逐特征缩放参数 γ。

**误区 4：少一个统计步骤就一定快很多。** 性能还取决于访存、融合、归约和硬件占用。

---

## 延伸思考

请从数学定义重新推导核心公式，独立完成一个小例子，并说明 shape、数值精度与 GPU 执行之间的联系。
