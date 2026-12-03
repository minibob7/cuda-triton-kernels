#pragma once
#include <cuda_runtime.h>

// ============================================================
// reduce · 第 01 档：块内树形归约（朴素）
// ------------------------------------------------------------
// 本档：块内 stride 加倍、活跃线程逐轮减半，最后一块写一个部分和。
// 讲法：问题在分支——活跃/闲置线程按 tid 交错，同一 warp 里
// 一半线程空转（warp divergence），SM 没吃满。
// 4090 实测（1GB 输入，DRAM 口径）：407.8 GB/s。
// ============================================================
#define REDUCE_BLOCK 256
__global__ void reduce_naive(const float *in, float *partial, int n) {
  __shared__ float sm[REDUCE_BLOCK];
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  sm[threadIdx.x] = (g < n) ? in[g] : 0.0f;
  __syncthreads();
  for (int s = 1; s < blockDim.x; s *= 2) {
    if (threadIdx.x % (2 * s) == 0) sm[threadIdx.x] += sm[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = sm[0];
}
