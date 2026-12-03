#pragma once
#include <cuda_runtime.h>

// ============================================================
// reduce · 第 03 档：线程粗化（先串行累加再归约）
// ------------------------------------------------------------
// 本档：每个线程先跨步累加一段元素，再做块内归约。
// 讲法：三个收益——块数少一个数量级（收尾便宜）、跨步连续读天然
// 合并、访存延迟被更多独立读掩盖。
// 4090 实测：944.6 GB/s。
// ============================================================
#define REDUCE_BLOCK 256
__global__ void reduce_coarsen(const float *in, float *partial, int n) {
  __shared__ float sm[REDUCE_BLOCK];
  float s = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    s += in[i];
  sm[threadIdx.x] = s;
  __syncthreads();
  // 块内沿用 v2 的交错归约
  for (int st = 1; st < blockDim.x; st *= 2) {
    int idx = 2 * st * threadIdx.x;
    if (idx + st < blockDim.x) sm[idx] += sm[idx + st];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = sm[0];
}
