#pragma once
// ============================================================
// common.cuh —— 四个算子阶梯共用的工具：宏 / 计时 / 校验 / 收尾归约
// ============================================================
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

#define CEIL_DIV(M, N) (((M) + (N)-1) / (N))

// NV GPU 上 warpSize 恒为 32；warpSize 变量本身不是 constexpr，只能自己定常量
constexpr int WARPSIZE = 32;

// CUDA API 出错立即退出。错误不检查的话会被“吞”到后面某一行才爆，极难排查
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(err__),   \
              __FILE__, __LINE__);                                             \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

// 计时器：cudaEvent，取多次的中位数（均值会被偶发调度尖峰污染）
class GpuTimer {
  cudaEvent_t beg_, end_;

public:
  GpuTimer() { CUDA_CHECK(cudaEventCreate(&beg_)); CUDA_CHECK(cudaEventCreate(&end_)); }
  ~GpuTimer() { CUDA_CHECK(cudaEventDestroy(beg_)); CUDA_CHECK(cudaEventDestroy(end_)); }
  void start() { CUDA_CHECK(cudaEventRecord(beg_)); }
  void stop() { CUDA_CHECK(cudaEventRecord(end_)); CUDA_CHECK(cudaEventSynchronize(end_)); }
  float ms() { float t; CUDA_CHECK(cudaEventElapsedTime(&t, beg_, end_)); return t; }
};

// 每版先 warmup 让 L2/指令缓存热起来，再测 reps 次取中位数
template <class F> float bench_ms(F &&fn, int warmup = 3, int reps = 20) {
  GpuTimer t;
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ts;
  ts.reserve(reps);
  for (int i = 0; i < reps; ++i) { t.start(); fn(); t.stop(); ts.push_back(t.ms()); }
  std::sort(ts.begin(), ts.end());
  return ts[ts.size() / 2];
}

// 对账：device 结果 vs 参考，看最大误差的量级（浮点累加顺序不同必然有微小误差）
inline void verify(const char *name, const float *got, const float *ref, size_t n,
                   double tol) {
  double max_err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double e = fabs((double)got[i] - (double)ref[i]);
    if (e > max_err) max_err = e;
  }
  printf("  [%-18s] max_err=%.4g  %s\n", name, max_err, max_err < tol ? "OK" : "FAIL");
}

// ============================================================
// reduce 阶梯共用的收尾 kernel：把 grid 份部分和归约成 1 个数。
// 各版本比的是“块内怎么归约”，收尾逻辑对每个版本都相同，保证计时公平。
// 单块 1024 线程：线程跨步累加 -> warp shuffle 蝶形归约 -> warp 间再归约
// ============================================================
__global__ void reduce_finalize(const float *partial, float *out, int m) {
  __shared__ float warpSums[WARPSIZE];
  float s = 0.0f;
  for (int i = threadIdx.x; i < m; i += blockDim.x) s += partial[i];
  for (int off = WARPSIZE / 2; off > 0; off >>= 1)
    s += __shfl_down_sync(0xffffffff, s, off);
  if (threadIdx.x % WARPSIZE == 0) warpSums[threadIdx.x / WARPSIZE] = s;
  __syncthreads();
  if (threadIdx.x < WARPSIZE) {
    float v = warpSums[threadIdx.x];
    for (int off = WARPSIZE / 2; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffff, v, off);
    if (threadIdx.x == 0) out[0] = v;
  }
}
