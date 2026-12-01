# Layer Normalization（LayerNorm）

> **本篇学习目标：** 理解按特征维计算均值和方差、标准化推导、仿射参数及与 BatchNorm 的区别。

---

## 1. 计算任务

LayerNorm 对每个样本位置的特征向量计算均值和方差，再标准化，并用可学习参数 γ、β 调整输出。

![LayerNorm 沿 hidden 特征维归一化](../assets/layernorm-feature.svg)

---

## 2. 数学原理

对长度 H 的向量 x：

$$\mu=\frac1H\sum_{i=1}^{H}x_i$$

总体方差：

$$\sigma^2=\frac1H\sum_{i=1}^{H}(x_i-\mu)^2$$

标准化：

$$\hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}$$

仿射变换：

$$y_i=\gamma_i\hat x_i+\beta_i$$

ε 是数值稳定项；γ、β 通常按 hidden 维学习。这里使用总体方差，分母为 H。

---

## 3. 手算实例

输入特征行向量：

$$
x=
\begin{bmatrix}
1&2&3
\end{bmatrix}
$$

$$\mu=\frac{1+2+3}{3}=2$$

$$\sigma^2=\frac{(1-2)^2+(2-2)^2+(3-2)^2}{3}=\frac23$$

忽略 ε，令 γ=1、β=0，输出为：

$$
y\approx
\begin{bmatrix}
-1.225&0&1.225
\end{bmatrix}
$$

---

## 4. Transformer 中的位置与 Shape

输入 X：[B,S,H]，LayerNorm 通常对最后一个 hidden 维 H 独立计算。每个 batch、每个 token 各自计算一组均值和方差，不跨 batch 或 sequence 位置。

输出 shape 仍为 [B,S,H]，γ、β 通常为 [H] 并沿前两维广播。Pre-LN Transformer 常在 Attention 或 MLP 子层前执行归一化。

---

## 5. 工程实现

计算包括均值归约、平方差归约、倒数标准差、逐元素标准化、乘 γ 加 β。高性能 Kernel 常把一行 hidden 特征作为归约单元，在一个 CTA 内完成统计和输出，减少中间张量写回。

低精度输入常使用更高精度累加统计量；hidden 维较大时需要分块归约。

---

## 6. 常见误区

**误区 1：LayerNorm 跨 batch 计算均值。** 标准 LayerNorm 对每个样本位置的指定特征维独立归一化。

**误区 2：方差一定除以 H−1。** 常见 LayerNorm 使用总体方差，分母为 H。

**误区 3：LayerNorm 只有减均值除标准差。** 常见形式还包含可学习 γ、β；具体变体可能关闭 bias 或 affine。

**误区 4：归一化只影响数学结果。** 均值和方差归约会影响同步、访存和 Kernel 性能。

---

## 延伸思考

请从数学定义重新推导核心公式，独立完成一个小例子，并说明 shape、数值精度与 GPU 执行之间的联系。
