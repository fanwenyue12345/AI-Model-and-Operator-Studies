# 从 Reduce 到 Scan，再到稳定排序

让同一内核的两个并行实例各处理两个整数。实例 0 拿到 [3, 2]，实例 1 拿到 [1, 4]。如果要算四个数的和，每个实例交出一个数就够了。如果要写出每个位置的累加和，实例 1 还得知道实例 0 算出了多少。这个多出来的依赖，也是读懂并行排序和注意力调度的入口。

## 1. 同一组输入，三种输出

| 问题 | 对 [3, 2, 1, 4] 的答案 | 输出中的数代表什么 |
|---|---|---|
| 求和归约（Reduce） | 10 | 整组总和 |
| Inclusive Scan | [3, 5, 6, 10] | 到当前位置为止的累计和 |
| Exclusive Scan（初值为零） | [0, 3, 5, 6] | 当前元素之前的累计和 |

Inclusive Scan 的最后一项就是 Reduce 的结果。若这些数字代表每批数据的长度，Exclusive Scan 就给出了每一批在拼接数组中的起始下标。

## 2. Reduce：把局部结果合并

把输入分成多个 Tile，每个 CTA 独立计算一个局部和：


$$
s_p=\sum_{i\in tile_p}x_i.
$$


最终结果为：


$$
S=\sum_{p=0}^{P-1}s_p.
$$


常见实现有三类：

1. **Sequential Reduce**：一个 CTA 依次处理多个 Tile。实现简单，但 Tile 之间没有 CTA 级并行。
2. **Two-Kernel Reduce**：第一阶段每个 CTA 写独立部分和；第二阶段再启动 Kernel 合并部分和。阶段清楚，不需要 Kernel 内的全局同步。
3. **Atomic Reduce / Global Counter**：通过原子操作合并结果，或通过全局计数器协调阶段。可能减少 Kernel Launch，但会引入竞争、轮询和调度约束。

Atomic Add 适合能用原子运算合并的操作；更一般的跨 CTA 算法还需要设计状态发布、可见性和同步。

## 3. Scan：为什么比 Reduce 多出一层依赖？

一个 Triton Program 处理一段连续数据，称为 Tile。先在各自 Tile 内计算，再把前面所有 Tile 的总和加回来。

| Program | 输入 | 块内前缀和 | 块总和 | 前面各块的总和 | 写回结果 |
|---|---|---|---:|---:|---|
| 0 | [3, 2] | [3, 5] | 5 | 0 | [3, 5] |
| 1 | [1, 4] | [1, 5] | 5 | 5 | [6, 10] |

一种直观的三阶段实现是：

1. 每个 CTA 计算块总和，得到 [5, 5]。
2. 对块总和做 Exclusive Scan，得到每块起点 [0, 5]。
3. 每个 CTA 重新读取自己的输入，计算块内 tl.cumsum，加上块起点后写回。

这就是 Reduce-then-Scan 的核心结构。它用多个 Kernel 和中间数据读写换取块间并行，不需要在单个 Kernel 内等待其他 CTA。

另一种 Scan-then-Propagate 先保存块内 Scan，再扫描块总和，最后把块起点加回局部结果。两种方法的中间数据和读写量不同，应结合输入规模和 Kernel Launch 成本选择。

## 4. Single-Pass 与 Decoupled Lookback

多阶段 Scan 会重复读写主数组。Single-Pass 的目标是在一次 Kernel 中完成主数组的读取和输出写入，但代价是 CTA 之间需要传递状态。

Chained Scan 让后一个 CTA 等待前一个 CTA 发布前缀，形成链式依赖。Decoupled Lookback 则让当前 CTA 向前检查多个 CTA 的状态：

- **未就绪**：等待或继续检查；
- **只有局部 Aggregate**：把局部和累加进自己的前缀，继续向前；
- **已有完整 Inclusive Prefix**：直接累加这个前缀并停止回看。

这样可以跳过一段逐块传播的依赖，代价是额外状态访问、轮询和冗余累加。它要求正确的跨 CTA 内存顺序和可见性，也必须避免等待 CTA 占满资源、阻止尚未运行的生产者 CTA 获得调度。

## 5. 为什么排序也需要 Scan？

Radix Sort 不直接比较两个数，而是每轮提取整数的一组二进制位（digit），按 digit 分桶，再把元素散射（scatter）到目标位置。

以最低位为例，偶数的最低位为 0，奇数为 1。稳定地把 0 放在前面、1 放在后面，需要知道每个元素的目标位置。这个位置由三部分组成：


$$
position = global\_bin\_offset
+ preceding\_same\_bin\_count.
$$


- global_bin_offset：所有更小 digit 的元素总数；
- preceding_same_bin_count：当前元素之前、与它属于同一 bin 的元素数量。

这两部分都可由前缀和得到。稳定性意味着同一个 bin 内元素的相对先后顺序保持不变，这样低位轮次建立的顺序才不会在高位轮次被破坏。

### 从 1-bit 到 k-bit

每轮处理 k 个 bit 时，有 $2^k$ 个 bin。对 32-bit 整数，理论上需要约 $\lceil32/k\rceil$ 轮。增大 k 可以减少轮数，但 Histogram 和每轮 Prefix/Scatter 的工作量及临时存储会增加，因此 k 需要权衡。

OneSweep Radix Sort 的关键思路是尽早准备各轮可复用的全局 Histogram / Bin Offset，并在每轮中并行计算 bin 内偏移，减少重复的全局工作和数据搬运。它仍然依赖稳定的 bin 内位置计算。

## 6. 与 FlashMLA 调度的联系

若三条请求分别被拆成 [2, 1, 3] 个 Split，其起始编号为：


$$
[0,2,3],
$$


边界数组再附上总数 6：


$$
[0,2,3,6].
$$


按半开区间解释，第三条请求占用 [3,6)，即 Split 编号 3、4、5。

FlashMLA 的调度源码中可以看到 num_splits_shared[0] 初始化为零，并在处理完请求时更新累计 Split 数。这个过程使用了前缀和的数学关系，但该实现是在调度循环中直接累加，不是调用一个独立的通用 Scan Kernel。

## 7. 本篇的关键认识

Reduce 只需要总结果；Scan 要为每个位置提供前面累计了多少；Radix Sort 利用 Scan 计算每个元素的目标位置。它们共同依赖局部计算、前缀信息和跨块结果组织。

## 来源与延伸阅读

- 陈飞宇（北京智源人工智能研究院），《Reduce、Scan 和 Sort 算子的 Triton 实现 & Block 间通信》，2025-08-17：Reduce 第 7–10 页，Scan 第 13–25 页，Radix Sort 第 29–35 页。
- [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)
- [Onesweep: A Faster Least Significant Digit Radix Sort for GPUs](https://research.nvidia.com/publication/2022-06_onesweep-faster-least-significant-digit-radix-sort-gpus)
- [FlashMLA 调度源码](https://github.com/deepseek-ai/FlashMLA/blob/main/csrc/cuda_kernels/smxx/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu)
