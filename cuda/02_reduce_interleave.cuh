#pragma once
#include <cuda_runtime.h>

// ============================================================
// reduce · 第 02 档：交错寻址
// ------------------------------------------------------------
// 本档：只改归约索引——活跃线程始终保持连续前缀。
// 讲法：整 warp 同进同退（要么全活跃要么全闲置），warp divergence
// 消失。块数与第 01 档相同，纯分支优化，收益已经可观。
// 4090 实测：555.0 GB/s。
// ============================================================
#define REDUCE_BLOCK 256
__global__ void reduce_interleave(const float *in, float *partial, int n) {
  __shared__ float sm[REDUCE_BLOCK];
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  sm[threadIdx.x] = (g < n) ? in[g] : 0.0f;
  __syncthreads();
  for (int s = 1; s < blockDim.x; s *= 2) {
    int idx = 2 * s * threadIdx.x;
    if (idx + s < blockDim.x) sm[idx] += sm[idx + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = sm[0];
}
