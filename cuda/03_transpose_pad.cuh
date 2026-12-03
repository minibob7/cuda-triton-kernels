#pragma once
#include <cuda_runtime.h>

// ============================================================
// transpose · 第 03 档：+1 padding 消 bank conflict
// ------------------------------------------------------------
// 本档：SMEM tile 宽度 32 → 33。
// 讲法：同一列相邻元素的地址差从 32（同 bank）变 33（顺延一个
// bank），32 路 conflict → 1 路；代价仅每块多 32 个 float。
// 4090 实测：809 GB/s（80% 峰值）。
// ============================================================
__global__ void transpose_pad(const float *in, float *out, int n) {
  __shared__ float tile[32][32 + 1];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
  __syncthreads();
  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
  if (x < n && y < n) out[y * n + x] = tile[threadIdx.x][threadIdx.y];
}
