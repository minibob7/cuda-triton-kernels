#pragma once
#include <cuda_runtime.h>

// ============================================================
// reduce · 第 04 档：warp shuffle 收尾
// ------------------------------------------------------------
// 本档：最后 32 个部分和用 __shfl_down_sync 在寄存器间蝶形归约，
// 绕开 SMEM 往返和 __syncthreads。
// 讲法：warp 级原语最典型的应用。实测 944.7 GB/s（94% 峰值）。
// 注意第 03→04 档增量很小——瓶颈已回到全局读，正好引出
// “每一档都要打当前瓶颈”的方法论。
// ============================================================
#define REDUCE_BLOCK 256
__global__ void reduce_warp(const float *in, float *partial, int n) {
  float s = 0.0f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    s += in[i];
  // warp 内 32 路蝶形归约（全 mask：本 warp 全体线程都参与）
  for (int off = WARPSIZE / 2; off > 0; off >>= 1)
    s += __shfl_down_sync(0xffffffff, s, off);
  // 每 warp 的首线程把结果放进 smem，再由第一个 warp 归约 8 份
  __shared__ float warpSums[REDUCE_BLOCK / WARPSIZE];
  if (threadIdx.x % WARPSIZE == 0) warpSums[threadIdx.x / WARPSIZE] = s;
  __syncthreads();
  if (threadIdx.x < WARPSIZE) {
    float v = (threadIdx.x < REDUCE_BLOCK / WARPSIZE) ? warpSums[threadIdx.x] : 0.0f;
    for (int off = WARPSIZE / 2; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffff, v, off);
    if (threadIdx.x == 0) partial[blockIdx.x] = v;
  }
}
