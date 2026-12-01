# 03. KV Cache、GQA 与 MQA

> **目标：** 理解自回归生成为什么缓存历史 Key/Value，以及 GQA / MQA 如何改变缓存规模。

## 1. Prefill 与 Decode

每步生成新 token 时，当前 Query 需要访问历史 K/V。若每一步重新计算历史 token 的 K/V 投影，会重复计算。KV Cache 保存历史 K/V，新一步只计算当前 token 的 K/V 并追加。

![KV Cache 数据流](../assets/kv-cache-flow.svg)

## 2. 数学原理

$$K_{1:t}=\begin{bmatrix}
k_1^T\\
\vdots\\
k_t^T
\end{bmatrix},\qquad
V_{1:t}=\begin{bmatrix}
v_1^T\\
\vdots\\
v_t^T
\end{bmatrix}$$

当前输出：

$$o_t=\operatorname{Softmax}\left(\frac{q_tK_{1:t}^T}{\sqrt{d_k}}\right)V_{1:t}$$

缓存保存 K₁:ₜ 和 V₁:ₜ。

## 3. Prefill 与 Decode

| 阶段 | 输入 | 特点 |
|---|---|---|
| Prefill | 一段 Prompt | 多 token 并行，建立缓存 |
| Decode | 新 token | 读取历史缓存并追加当前 K/V |

Prefill 更容易形成大 GEMM；Decode 的 Query 少，却要读取长历史 KV，常受显存带宽影响。

## 4. Cache 容量

K：[B,Hkv,T,d]，V：[B,Hkv,T,dv]。若 d=dv，每元素 b bytes：

$$M_{\text{KV}}=2BTH_{kv}d\,b$$

## 5. GQA / MQA

MHA：Query head 与 KV head 数相同；GQA：多个 Query head 共享一个 KV head；MQA：所有 Query head 共享一个 KV head。

$$g=\frac{H_q}{H_{kv}},\qquad
h_{kv}=\left\lfloor\frac{h}{g}\right\rfloor$$

![MHA GQA MQA head 共享关系](../assets/gqa-mqa-heads.svg)

当 Hq 固定时，缓存容量与 Hkv 成正比。

## 6. 手算容量例子

B=1、T=4096、Hq=32、d=128、BF16 每元素 2 bytes。MHA 的 Hkv=32：

$$M_{\text{MHA}}=2\times1\times4096\times32\times128\times2\approx64\text{ MiB}$$

GQA 的 Hkv=8：

$$M_{\text{GQA}}=2\times1\times4096\times8\times128\times2\approx16\text{ MiB}$$

这是单层估算，不含层数、对齐和分页元数据。

## 7. 工程实现与误区

Paged KV Cache 将逻辑 token 位置映射到固定大小物理 block，减少显存碎片。KV Cache 不缓存 Attention 输出；它避免重复计算历史 K/V 投影，但当前 Query 仍需与历史 Key 计算相关性。GQA 减少的是 KV head 数，不必减少 Query head 数。

## 8. 结论

推理优化要同时研究计算量、缓存容量、访问带宽和请求调度。
