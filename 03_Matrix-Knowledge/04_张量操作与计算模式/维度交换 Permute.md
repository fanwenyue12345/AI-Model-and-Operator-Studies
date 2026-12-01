# 维度交换（Permute）

> **本篇学习目标：** 理解张量轴的含义、permute 的索引映射、shape 与 stride 的变化，以及何时需要实际搬运数据。


![维度交换 Permute示意图](../assets/permute-axes.svg)

---

## 1. 什么是张量轴？

三维张量可用三个索引访问：

$$X[i,j,k]$$

若 shape=(B,S,H)，三个轴可分别表示 batch、sequence、hidden。轴的顺序决定索引含义，但不改变元素总数。

---

## 2. Permute 的定义

permute 根据给定顺序重新排列轴。例如原张量 shape=(2,3,4)，执行 permute(1,0,2)，输出 shape 为：

$$(3,2,4)$$

输出第 0 轴来自原第 1 轴，第 1 轴来自原第 0 轴，第 2 轴保持不变。

---

## 3. 索引映射与 stride

原张量 shape=(d₀,d₁,d₂)、stride=(s₀,s₁,s₂)。执行 permute(1,0,2) 后：

- 新 shape=(d₁,d₀,d₂)；
- 新 stride=(s₁,s₀,s₂)。

逻辑索引映射为：

$$Y[i,j,k]=X[j,i,k]$$

常见框架的 permute 通常通过重排 shape 与 stride 元数据构造视图，不一定复制底层数据。

---

## 4. 具体例子

原张量 shape：

$$(2,3,4)$$

执行 permute(1,0,2)：

$$Y=X.\operatorname{permute}(1,0,2)$$

得到 shape：

$$(3,2,4)$$

原来第 0 轴长度 2 与第 1 轴长度 3 交换位置，最后一轴长度 4 保持不变。

---

## 5. Permute、Transpose 与连续性

二维矩阵的 transpose 是交换两个轴；permute 可以推广到任意维度的轴排列。若视图的 stride 不符合目标连续布局，后续算子可能无法直接按连续方式访问，需要调用 contiguous 或执行显式重排。

因此“逻辑上换轴”和“物理上搬动数据”是两个不同概念。

---

## 6. Attention 中的应用

多头注意力常把张量从 [B,S,n_heads,head_dim] 调整为 [B,n_heads,S,head_dim]，以便按 head 执行批量矩阵乘法。这种调整可能只是 view，也可能需要数据重排，取决于上游布局、stride 和下游 Kernel 的访问方式。

---

## 延伸思考

请说明输入与输出 shape、索引映射、stride 或存储行为，并尝试给出一个新的小型例子。
