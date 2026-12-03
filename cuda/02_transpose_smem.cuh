#pragma once
#include <cuda_runtime.h>

// ============================================================
// transpose · 第 02 档：共享内存分块
// ------------------------------------------------------------
// 本档：块内先把 tile 整块读进 SMEM（读合并），换坐标再写出（写合并）。
// 讲法：读写两侧都合并了，实测 716 GB/s。但引入新问题——
// 读回 tile[threadIdx.y][threadIdx.x] 时 32 线程沿列访问、
// 步长 32 全撞同一 bank（32 路 bank conflict）→ 第 03 档的伏笔。
// ============================================================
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
