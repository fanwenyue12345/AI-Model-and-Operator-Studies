# GEMM（通用矩阵乘法）

## 1. 解决什么问题

GEMM 是 General Matrix-Matrix Multiplication，指矩阵乘法及常见缩放、累加形式。

## 2. 数学原理

常见形式 C=αAB+βC。A 为 m×k，B 为 k×n，输出 C 为 m×n。

## 3. 小型计算例子

A=[[1,2],[3,4]]，B=[[5,6],[7,8]]，AB=[[19,22],[43,50]]。若 α=2、β=0，输出为 [[38,44],[86,100]]。

## 4. 在 AI 与算子中的用途

全连接层、MLP、QKᵀ、Attention 投影。GPU 常用 Tiling、数据复用和 Tensor Core 加速。
