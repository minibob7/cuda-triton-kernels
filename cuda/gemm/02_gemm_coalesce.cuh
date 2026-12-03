#pragma once
#include <cuda_runtime.h>
// 只改线程映射：1D 线程块让同 warp 32 线程落在 C 的同一行、
// 32 个连续列上。B 的列读合并成 128B 事务，A 行读变 warp 广播。
template <const int BLOCKSIZE>
__global__ void gemm_coalesce(int M, int N, int K, float alpha, const float *A,
                              const float *B, float beta, float *C) {
  const int cRow = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE);
  const int cCol = blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE);
  if (cRow < M && cCol < N) {
    float tmp = 0.0;
    for (int i = 0; i < K; ++i) tmp += A[cRow * K + i] * B[i * N + cCol];
    C[cRow * N + cCol] = alpha * tmp + beta * C[cRow * N + cCol];
  }
}
