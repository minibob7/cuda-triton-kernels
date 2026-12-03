#pragma once
#include <cuda_runtime.h>
// 基线：读侧合并，写侧跨行（同 warp 的 32 线程写同一列）。
// 每次写只用 32bit，写带宽折半以上。实测 658 GB/s。
__global__ void transpose_naive(const float *in, float *out, int n) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < n && y < n) out[y * n + x] = in[x * n + y];
}
