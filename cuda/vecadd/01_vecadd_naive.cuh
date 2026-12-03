#pragma once
#include <cuda_runtime.h>
// 基线：一线程一元素。读写都天然合并访存，
// 4090 实测 927 GB/s（92% 峰值），naive 已经接近带宽饱和。
__global__ void vecadd_naive(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
