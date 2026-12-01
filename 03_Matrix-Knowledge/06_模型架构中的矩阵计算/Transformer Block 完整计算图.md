# 08. Transformer Block：完整计算图与矩阵追踪

> **目标：** 把 Attention、Norm、MLP 和 Residual 组合为完整计算图，追踪 Shape、计算量和性能瓶颈。

## 1. 模型任务

Transformer Block 通常包含 Attention 子层和 MLP/FFN 子层。Pre-Norm 在子层前归一化，并通过残差连接保留输入。

![Pre-Norm Transformer Block](../assets/transformer-block.svg)

## 2. Pre-Norm 数学结构

输入 X：[B,S,H]。以 RMSNorm 为例：

$$X_1=X+\operatorname{Attention}(\operatorname{RMSNorm}(X))$$

$$Y=X_1+\operatorname{MLP}(\operatorname{RMSNorm}(X_1))$$

具体模型也可能使用 LayerNorm；Pre-Norm 和 Post-Norm 顺序不同。

## 3. Attention 子层

$$Q=X_nW_Q,\qquad K=X_nW_K,\qquad V=X_nW_V$$

$$O=\operatorname{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$

$$A=OW_O,\qquad X_1=X+A$$

M 为 Mask。

## 4. MLP 子层

两层 MLP：

$$H_m=\operatorname{GELU}(X_1W_1+b_1)$$

$$M=H_mW_2+b_2$$

门控 MLP（例如 SwiGLU）：

$$M=(\operatorname{SiLU}(X_1W_g)\odot X_1W_u)W_d$$

## 5. Shape 追踪

设 hidden size H，MLP 中间维度 F，head 数 Hh，每头维度 d，且 H=Hh·d（忽略 GQA）。

| 步骤 | 输出 Shape |
|---|---|
| Input / RMSNorm | [B,S,H] |
| Q/K/V Projection | 每个 [B,Hh,S,d] |
| QKᵀ / Softmax | [B,Hh,S,S] |
| PV | [B,Hh,S,d] |
| Merge Heads / Output Projection | [B,S,H] |
| Attention Residual | [B,S,H] |
| MLP Up / Gate | [B,S,F] |
| Activation / Gate | [B,S,F] |
| MLP Down / Residual | [B,S,H] |

Head reshape 是逻辑形状变化；真实实现还需考虑 transpose、stride 和数据搬运。

## 6. 计算量估算

标准多头 Attention 的粗略 FLOPs：

- Q/K/V 投影：约 6BSH²。
- QKᵀ 与 PV：约 4BS²H。
- Attention 输出投影：约 2BSH²。
- 两层 MLP：约 4BSHF。

这里按一次乘加约 2 FLOPs 统计，忽略 bias 和常数项。门控 MLP、GQA、MLA 会改变计算量。

## 7. 训练与推理瓶颈

训练 / Prefill：多个 token 一起计算，大 GEMM 重要；长序列 Attention 的中间数据流量也大。

Decode：每个请求每次产生少量 Query，却要读取历史 KV，可能更受显存带宽、缓存容量和调度影响。

其他瓶颈：Norm/Softmax 归约、非连续布局、Residual/Activation 中间写回、Kernel Launch、CTA 数不足和尾部负载不均。

## 8. 优化对应关系

| 位置 | 优化 | 目标 |
|---|---|---|
| QKV / MLP | GEMM Tiling、Tensor Core | 提高矩阵吞吐 |
| Attention | FlashAttention | 减少中间矩阵 HBM 流量 |
| KV | GQA、MLA、Paged Cache | 降低缓存容量或改善管理 |
| Norm / Softmax | Fusion、Online Reduction | 减少中间写回 |
| MLP / Residual | Epilogue Fusion | 减少额外 Kernel 和读写 |
| Tensor Layout | stride、layout、Tiling | 避免不必要重排 |

## 9. 常见误区

- Transformer Block 不只有 Attention，MLP、Norm、Residual 同样重要。
- Shape 变化不一定复制数据；View/Permute 可能只改元数据，也可能触发搬运。
- 训练和 Decode 瓶颈不同。
- Kernel 融合过度可能增加寄存器压力、降低 occupancy。
- 单个 Kernel 快不代表端到端模型快。

## 10. 结论

完整分析路线：模型结构 → 数学公式 → 张量 Shape → FLOPs 与数据流 → GPU Kernel → 数值验证 → 端到端性能。
