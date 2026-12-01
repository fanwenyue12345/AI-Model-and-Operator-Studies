# Reshape 与 View

> **本篇学习目标：** 理解张量 shape、元素总数、逻辑顺序、stride，以及 view 与 reshape 的存储行为差异。


![Reshape 与 View示意图](../assets/reshape-view.svg)

---

## 1. 张量形状与元素总数

张量 shape 描述每个轴上的元素数量。若 shape 为 (d₀,d₁,…,dₙ₋₁)，元素总数为：

$$N=\prod_{i=0}^{n-1}d_i$$

reshape 前后元素总数必须相同，否则无法只通过重新组织元素得到目标形状。

---

## 2. Reshape 的数学含义

reshape 改变张量逻辑形状，但保留元素的逻辑顺序。以行优先顺序为例：

$$
X=\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
$$

shape=(2,3)，逻辑展开顺序为 [1,2,3,4,5,6]。reshape 成 (3,2) 后：

$$
Y=\begin{bmatrix}
1&2\\
3&4\\
5&6
\end{bmatrix}
$$

元素顺序不变，只是多维索引的解释方式改变。

---

## 3. View 与 Reshape 的区别

**View** 创建一个新的张量视图，共享原始数据存储。它要求原张量 stride 与目标形状兼容，不一定能对任意非连续张量成功执行。

**Reshape** 尝试返回目标形状的视图；若 stride 条件不满足，框架可能复制数据后再返回结果。

因此二者的逻辑形状结果可能相同，但底层存储行为不一定相同。

---

## 4. Stride 如何决定内存地址？

二维张量若起始偏移为 offset，行 stride 为 s₀、列 stride 为 s₁，则元素 (i,j) 的存储位置为：

$$\operatorname{address}(i,j)=offset+i\,s_0+j\,s_1$$

连续行优先矩阵的 stride 通常为 (列数,1)。例如 shape=(2,3)、stride=(3,1)，索引 (1,2) 对应偏移 5。

---

## 5. 数值例子与注意事项

$$X=\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}$$

reshape 为：

$$Y=\begin{bmatrix}
1&2\\
3&4\\
5&6
\end{bmatrix}$$

X 与 Y 元素总数都是 6。若 X 是转置或切片得到的非连续视图，reshape 可能需要复制；不能只凭 shape 判断是否发生数据搬运。

---

## 6. AI 与算子应用

Transformer 常把隐藏维拆成多个注意力头，例如从 [B,S,H] 变为 [B,S,n_heads,head_dim]。如果 stride 兼容，可以使用 view；否则可能触发重排或复制。算子优化时应同时检查 shape、stride、contiguous 状态和数据搬运成本。

---

## 延伸思考

请说明输入与输出 shape、索引映射、stride 或存储行为，并尝试给出一个新的小型例子。
