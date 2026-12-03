#pragma once
#include <cuda_runtime.h>
// 树形归约：stride 加倍、活跃线程逐轮减半。
// 问题在分支：活跃/闲置线程按 tid 交错，warp divergence，SM 吃不满。
// 实测 407.8 GB/s（1GB 输入，DRAM 口径）。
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
