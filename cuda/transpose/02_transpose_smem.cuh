#pragma once
#include <cuda_runtime.h>
// SMEM 中转：先整块读进 SMEM 再换坐标写出，读写两侧都合并。
// 实测 716 GB/s。读回时按列访问 SMEM（步长 32），32 路 bank conflict。
__global__ void transpose_smem(const float *in, float *out, int n) {
  __shared__ float tile[32][32];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
  __syncthreads();
  // 块间行列对调：原来第 (by, bx) 块写到第 (bx, by) 块的位置
  x = blockIdx.y * 32 + threadIdx.x;
  y = blockIdx.x * 32 + threadIdx.y;
  if (x < n && y < n) out[y * n + x] = tile[threadIdx.x][threadIdx.y];
}
