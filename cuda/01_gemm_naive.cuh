#pragma once
#include <cuda_runtime.h>

// ============================================================
// GEMM · 第 01 档（基线）| 文件名序号 = 阶梯打开顺序
// ------------------------------------------------------------
// 本档：一个线程算 C 的一个元素。
// 讲法：A 沿行读（连续），B 沿列读（每次跳 N，完全不合并）；
// 且 C 每个元素都重读 A 一行、B 一列——零复用，全局读次数爆炸。
// 4090 实测：0.7% of cuBLAS。
// ============================================================
__global__ void gemm_naive(int M, int N, int K, float alpha, const float *A,
                           const float *B, float beta, float *C) {
  const uint x = blockIdx.x * blockDim.x + threadIdx.x;
  const uint y = blockIdx.y * blockDim.y + threadIdx.y;
  // 边界判断：矩阵不是 tile 整数倍时必须有
  if (x < M && y < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) tmp += A[x * K + i] * B[i * N + y];
    // C = alpha * (A@B) + beta * C
    C[x * N + y] = alpha * tmp + beta * C[x * N + y];
  }
}
