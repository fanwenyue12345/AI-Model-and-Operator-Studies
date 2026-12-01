# 02. FlashAttention：IO-aware 分块计算

> **本篇目标：** 理解 FlashAttention 为什么不物化完整注意力矩阵，掌握 Online Softmax 的合并公式，以及分块如何降低显存读写。

## 1. 原始 Attention 的瓶颈

标准 Attention：

$$O=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

朴素实现通常生成分数矩阵 QKᵀ、概率矩阵 P，再计算 PV。序列长度 S 时，分数矩阵有 S² 个元素。若中间分数和概率都写入 HBM，再读回来做下一步，会产生大量数据流量。

![FlashAttention 将 Q K V 切块并在片上累积输出](../assets/flashattention-tiling.svg)

## 2. 核心思想

将 Q、K、V 划分为小块，每次计算局部分数：

$$S_{ij}=\frac{Q_iK_j^T}{\sqrt{d_k}}$$

在片上完成当前块的 Softmax 统计和 Value 加权累积，再处理下一块。算法改变数据流和中间存储，不改变标准注意力的数学定义；浮点舍入顺序可能造成末位差异。

## 3. Online Softmax 推导

对一行分数 x，定义：

$$m=\max_i x_i,\qquad l=\sum_i e^{x_i-m}$$

若对应 Value 为 vᵢ，未归一化加权累积：

$$o=\sum_i e^{x_i-m}v_i$$

最终输出：

$$y=\frac{o}{l}$$

把分数划分为 A、B 两块，分别计算：

$$m_A=\max_{i\in A}x_i,\quad l_A=\sum_{i\in A}e^{x_i-m_A}$$

$$o_A=\sum_{i\in A}e^{x_i-m_A}v_i$$

块 B 同理。合并：

$$m=\max(m_A,m_B)$$

$$l=e^{m_A-m}l_A+e^{m_B-m}l_B$$

$$o=e^{m_A-m}o_A+e^{m_B-m}o_B$$

最终 y=o/l。两个块的统计量被重标定到相同最大值基准。

## 4. 手算例子：两个块合并

分数 [1,2,0] 分为 A=[1,2]、B=[0]，对应标量 Value 为 [10,20,30]。

块 A：

$$m_A=2,\quad l_A=e^{-1}+1\approx1.3679$$

$$o_A=10e^{-1}+20\approx23.679$$

块 B：

$$m_B=0,\quad l_B=1,\quad o_B=30$$

合并最大值 m=2：

$$l=l_A+e^{-2}l_B\approx1.5032$$

$$o=o_A+e^{-2}o_B\approx27.738$$

$$y=o/l\approx18.44$$

与完整 Softmax 后加权求和一致，差异仅来自四舍五入。

## 5. Shape 与数据驻留

Q：[B,H,Sq,d]，K：[B,H,Sk,d]，V：[B,H,Sk,dv]。Query tile 为 Bq×d，Key tile 为 Bk×d，Value tile 为 Bk×dv。

局部分数：

$$S_{\text{tile}}=Q_{\text{tile}}K_{\text{tile}}^T$$

Shape 为 [Bq,Bk]，而不是完整 [Sq,Sk]。Kernel 循环读取 K/V tile，更新每个 Query 行的 m、l、o，最后写回输出。

## 6. 性能收益

- 不把完整 S×S 分数矩阵写入 HBM。
- 不把完整 Softmax 概率矩阵写入 HBM。
- 让局部 Q/K/V tile 在片上复用。
- 将分数、Softmax 统计和 Value 累积组织在同一计算流程。

精确全注意力仍需 O(S²d) 量级计算；主要改变 IO 和中间存储，不是把二次计算直接变成线性计算。

## 7. 工程权衡

Tile 大，数据复用更充分，但寄存器和 SRAM 占用增加；Tile 小，资源占用下降，但循环、同步和地址计算可能增加。还需考虑 causal mask、不同 d/dv、低精度累加、occupancy 和寄存器压力。

## 8. 常见误区

- **FlashAttention 把 O(S²) 变成 O(S)：** 不是，精确全注意力仍需 Query-Key 交互。
- **分块就是近似注意力：** 标准 FlashAttention 通过在线统计量合并保持数学等价。
- **任何 Tiling 都是 FlashAttention：** 关键还包括在线 Softmax 和避免完整矩阵物化。
- **Tile 越大越快：** 过大可能导致寄存器溢出或 occupancy 下降。

## 9. 本篇结论

中间矩阵很大时，可以寻找可合并统计量，让数据在片上流动并直接产生最终结果。这是 IO-aware 算法和 Kernel Fusion 的典型案例。
