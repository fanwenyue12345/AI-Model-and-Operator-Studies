# 02. FlashAttention：IO-aware 分块计算

> **目标：** 理解 Online Softmax 如何让 Attention 分块计算而不保存完整 S×S 矩阵。

## 1. 原始瓶颈

标准 Attention：

$$O=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

朴素实现会物化分数矩阵和概率矩阵。长度 S 时矩阵有 S² 个元素，写入 HBM 再读回会产生大量数据流量。

![FlashAttention 分块流程](../assets/flashattention-tiling.svg)

## 2. 核心思想

将 Q、K、V 分块，每次计算局部分数：

$$S_{ij}=\frac{Q_iK_j^T}{\sqrt{d_k}}$$

在片上更新 Softmax 统计量和 Value 累积，再继续下一块。改变的是数据流和存储方式，不是注意力定义。

## 3. Online Softmax 数学推导

对一行分数 x：

$$m=\max_i x_i,\qquad l=\sum_i e^{x_i-m}$$

对应 Value 为 vᵢ 时：

$$o=\sum_i e^{x_i-m}v_i,\qquad y=o/l$$

把输入分为 A、B 两块，分别得到 m_A,l_A,o_A 和 m_B,l_B,o_B。合并：

$$m=\max(m_A,m_B)$$

$$l=e^{m_A-m}l_A+e^{m_B-m}l_B$$

$$o=e^{m_A-m}o_A+e^{m_B-m}o_B$$

新块与旧块都被换算到同一个最大值基准 m。

## 4. 手算例子

分数 [1,2,0] 分成 A=[1,2]、B=[0]，Value 为 [10,20,30]。

$$m_A=2,\quad l_A=e^{-1}+1\approx1.3679$$

$$o_A=10e^{-1}+20\approx23.679$$

$$m_B=0,\quad l_B=1,\quad o_B=30$$

合并后：

$$l=l_A+e^{-2}l_B\approx1.5032$$

$$o=o_A+e^{-2}o_B\approx27.738$$

$$y=o/l\approx18.44$$

与完整 Softmax 加权求和一致，差异来自四舍五入。

## 5. Shape 与性能

Q：[B,H,Sq,d]，K：[B,H,Sk,d]，V：[B,H,Sk,dv]。局部分数 tile：

$$S_{\text{tile}}=Q_{\text{tile}}K_{\text{tile}}^T$$

Shape 为 [Bq,Bk]，而不是完整 [Sq,Sk]。不写出完整分数和概率矩阵，可减少 HBM 流量；但精确全注意力仍需 O(S²d) 量级计算。

Tile 太大增加寄存器/SRAM 压力；太小则增加循环和同步开销。还需考虑 causal mask、occupancy、低精度累加。

## 6. 常见误区

- FlashAttention 不会把精确全注意力的 O(S²) 计算直接变成 O(S)。
- 分块不等于近似；在线统计量合并保持数学等价。
- 仅使用 Tiling 不足以称为 FlashAttention。
- Tile 越大不一定越快，资源压力可能降低 occupancy。

## 7. 结论

FlashAttention 是 IO-aware 算法：让数据在片上流动，避免物化巨大中间矩阵。
