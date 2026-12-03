#pragma once
#include <cuda_runtime.h>

// ============================================================
// GEMM · 第 03 档：SMEM 分块
// ------------------------------------------------------------
// 本档：一个块负责 C 的 BLOCKSIZE×BLOCKSIZE tile，每 BK 轮把
// A、B 的对应块协作搬进共享内存，块内线程改从 SMEM 取数。
// 讲法：每元素的全局读从 K 次降到 K/BLOCKSIZE——分块的直接收益。
// 第二个 __syncthreads 不能省：防止快线程覆盖慢线程还没算完的块。
// ============================================================
template <const int BLOCKSIZE>
__global__ void gemm_smem(int M, int N, int K, float alpha, const float *A,
                          const float *B, float beta, float *C) {
  const uint cRow = blockIdx.x;
  const uint cCol = blockIdx.y;
  __shared__ float As[BLOCKSIZE * BLOCKSIZE];
  __shared__ float Bs[BLOCKSIZE * BLOCKSIZE];
  const uint threadRow = threadIdx.x / BLOCKSIZE;
  const uint threadCol = threadIdx.x % BLOCKSIZE;
  // 推到本块负责的 A 行起点 / B 列起点
  A += cRow * BLOCKSIZE * K;
  B += cCol * BLOCKSIZE;
  C += cRow * BLOCKSIZE * N + cCol * BLOCKSIZE;
  float tmp = 0.0;
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BLOCKSIZE) {
    As[threadRow * BLOCKSIZE + threadCol] = A[threadRow * K + threadCol];
    Bs[threadRow * BLOCKSIZE + threadCol] = B[threadRow * N + threadCol];
    __syncthreads();
    A += BLOCKSIZE;
    B += BLOCKSIZE * N;
    for (int dotIdx = 0; dotIdx < BLOCKSIZE; ++dotIdx)
      tmp += As[threadRow * BLOCKSIZE + dotIdx] * Bs[dotIdx * BLOCKSIZE + threadCol];
    __syncthreads();
  }
  C[threadRow * N + threadCol] = alpha * tmp + beta * C[threadRow * N + threadCol];
}
