#pragma once
#include <cuda_runtime.h>
#include <cassert>
// 一维寄存器分块：每线程沿列算 TM=8 个结果，中间值留寄存器，
// 算术强度 ×8。grid 沿 N 排队让相邻 block 共享 A 行，L2 命中 +30% 左右。
template <const int BM, const int BN, const int BK, const int TM>
__global__ void gemm_block1d(int M, int N, int K, float alpha, const float *A,
                             const float *B, float beta, float *C) {
  const uint cRow = blockIdx.y;
  const uint cCol = blockIdx.x;
  const uint threadCol = threadIdx.x % BN;
  const uint threadRow = threadIdx.x / BN;
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  A += cRow * BM * K;
  B += cCol * BN;
  C += cRow * BM * N + cCol * BN;
  // 协作加载：BM*BK == blockDim.x，一线程一元素（v6 会换成 float4）
  assert(BM * BK == blockDim.x);
  assert(BN * BK == blockDim.x);
  const uint innerRowA = threadIdx.x / BK;
  const uint innerColA = threadIdx.x % BK;
  const uint innerRowB = threadIdx.x / BN;
  const uint innerColB = threadIdx.x % BN;
  float threadResults[TM] = {0.0};
  for (uint bkIdx = 0; bkIdx < K; bkIdx += BK) {
    As[innerRowA * BK + innerColA] = A[innerRowA * K + innerColA];
    Bs[innerRowB * BN + innerColB] = B[innerRowB * N + innerColB];
    __syncthreads();
    A += BK;
    B += BK * N;
    // dotIdx 放外层：Bs[dotIdx][threadCol] 与 resIdx 无关，可以提到内层循环外
    // 缓存在寄存器里，8 次乘法共用一次 SMEM 读
    for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
      float tmpB = Bs[dotIdx * BN + threadCol];
      for (uint resIdx = 0; resIdx < TM; ++resIdx)
        threadResults[resIdx] += As[(threadRow * TM + resIdx) * BK + dotIdx] * tmpB;
    }
    __syncthreads();
  }
  for (uint resIdx = 0; resIdx < TM; ++resIdx)
    C[(threadRow * TM + resIdx) * N + threadCol] =
        alpha * threadResults[resIdx] +
        beta * C[(threadRow * TM + resIdx) * N + threadCol];
}
