#pragma once
#include <cuda_runtime.h>
#include <cassert>

// ============================================================
// vecadd · 第 02 档：float4 向量加载（128bit）
// ------------------------------------------------------------
// 讲法：第 01 档合并访存已达标，本档省的是访存指令数（÷4）与
// 线程调度开销。实测 923 GB/s ≈ 92%，与基线基本持平——
// “增量 ≈ 0”本身就是 memory-bound 已饱和的验证（roofline 讲法）。
// ============================================================
__global__ void vecadd_float4(const float4 *a, const float4 *b, float4 *c, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 va = a[i];
    float4 vb = b[i];
    c[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
  }
}
