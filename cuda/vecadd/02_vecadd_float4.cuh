#pragma once
#include <cuda_runtime.h>
#include <cassert>

// float4 向量化：访存指令数 /4。
// 实测 923 GB/s，与基线基本持平——合并访存已吃满带宽，
// 剩下的只有调度开销的小收益。
__global__ void vecadd_float4(const float4 *a, const float4 *b, float4 *c, int n4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 va = a[i];
    float4 vb = b[i];
    c[i] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
  }
}
