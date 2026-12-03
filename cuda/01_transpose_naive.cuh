#pragma once
#include <cuda_runtime.h>

// ============================================================
// transpose · 第 01 档（基线）
// ------------------------------------------------------------
// 本档：out[y*n+x] = in[x*n+y]，直翻。
// 讲法：读侧连续（合并），但写侧同一 warp 的 32 线程写同一列的
// 32 个不同行，每次只用到 32bit → 全局写带宽掉一半以上。
// 4090 实测：658 GB/s。
// ============================================================
__global__ void transpose_naive(const float *in, float *out, int n) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < n && y < n) out[y * n + x] = in[x * n + y];
}
