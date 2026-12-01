# FlashAttention 的分块思想

## 1. 解决什么问题

标准注意力显式生成 N×N 分数矩阵会产生大量中间数据。FlashAttention 分块处理 Q、K、V，并在线更新 Softmax 统计量，减少高带宽显存读写。

## 2. 数学原理

逐块计算 Q_block K_blockᵀ，维护每行最大值 m、指数和 l 与加权输出累积量。读入新块时在线合并统计量，避免保存完整分数矩阵。它改变计算顺序和中间数据存储方式，不改变注意力定义。

## 3. 计算关系示意

```text
Q 分块 + K 分块 → 局部分数
                    ↓
              在线 Softmax
                    ↓
             与 V 分块加权累积
                    ↓
                  输出
```

## 4. 小型计算例子

完整方式物化 N×N 分数矩阵；分块方式只处理局部 Q_block×K_blockᵀ，更新统计量后继续下一块。

## 5. 在 AI 与算子中的用途

Attention 高性能 Kernel 的代表方法，联系 IO-aware 算法、Tiling、Online Softmax 和 Kernel Fusion。
