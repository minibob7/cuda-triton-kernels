// ============================================================
// main.cu —— 四条算子阶梯的统一入口：编译 / 计时 / 对拍
//
// 编译：nvcc -O3 -std=c++17 -arch=sm_89 main.cu -o ladder -lcublas
// 运行：./ladder [vecadd | transpose | reduce | gemm | all]
//
// 文件名序号（01/02/03…）就是每条阶梯的打开顺序。
// GEMM 公开 01-06 六级（终点 43.0 TFLOPS = cuBLAS 的 81%），
// 之后的路线（warp tiling / cp.async 双缓冲 / swizzle）见 README。
//
// 尺寸约束：GEMM 的 M/N/K 取 128 的倍数，N、K 需 4 的倍数
// （float4 对齐）；transpose 尺寸是 32 的倍数。
// 边界 tile 的掩码处理未做——已知待改进项，先保证阶梯主线清晰。
// ============================================================
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common.cuh"
// vecadd 阶梯
#include "01_vecadd_naive.cuh"
#include "02_vecadd_float4.cuh"
// transpose 阶梯
#include "01_transpose_naive.cuh"
#include "02_transpose_smem.cuh"
#include "03_transpose_pad.cuh"
// reduce 阶梯
#include "01_reduce_naive.cuh"
#include "02_reduce_interleave.cuh"
#include "03_reduce_coarsen.cuh"
#include "04_reduce_warp.cuh"
// GEMM 阶梯（01-06 公开六级，终点 81% cuBLAS）
#include "01_gemm_naive.cuh"
#include "02_gemm_coalesce.cuh"
#include "03_gemm_smem.cuh"
#include "04_gemm_block1d.cuh"
#include "05_gemm_block2d.cuh"
#include "06_gemm_float4.cuh"

float *rand_f(size_t n, float lo = -1.0f, float hi = 1.0f) {
  float *h = (float *)malloc(n * sizeof(float));
  for (size_t i = 0; i < n; ++i)
    h[i] = lo + (hi - lo) * (rand() / (float)RAND_MAX);
  return h;
}

// ---------------- vecadd：2 级阶梯 ----------------
void run_vecadd() {
  const int n = 1 << 24;
  printf("== vecadd  (n = %d, 带宽上限约 300 GB/s) ==\n", n);
  float *h_a = rand_f(n), *h_b = rand_f(n), *h_ref = (float *)malloc(n * 4);
  for (int i = 0; i < n; ++i) h_ref[i] = h_a[i] + h_b[i];
  float *d_a, *d_b, *d_c;
  CUDA_CHECK(cudaMalloc(&d_a, n * 4));
  CUDA_CHECK(cudaMalloc(&d_b, n * 4));
  CUDA_CHECK(cudaMalloc(&d_c, n * 4));
  CUDA_CHECK(cudaMemcpy(d_a, h_a, n * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b, n * 4, cudaMemcpyHostToDevice));
  const double bytes = 3.0 * n * 4;
  float ms0 = bench_ms([&] {
    vecadd_naive<<<CEIL_DIV(n, 256), 256>>>(d_a, d_b, d_c, n);
  });
  float ms1 = bench_ms([&] {
    vecadd_float4<<<CEIL_DIV(n / 4, 256), 256>>>(
        reinterpret_cast<const float4 *>(d_a), reinterpret_cast<const float4 *>(d_b),
        reinterpret_cast<float4 *>(d_c), n / 4);
  });
  // 对拍：各版本各跑一遍，拷回 CPU 和参考比
  float *h_chk = (float *)malloc(n * 4);
  vecadd_naive<<<CEIL_DIV(n, 256), 256>>>(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_chk, d_c, n * 4, cudaMemcpyDeviceToHost));
  verify("v1 naive", h_chk, h_ref, n, 1e-6);
  vecadd_float4<<<CEIL_DIV(n / 4, 256), 256>>>(
      reinterpret_cast<const float4 *>(d_a), reinterpret_cast<const float4 *>(d_b),
      reinterpret_cast<float4 *>(d_c), n / 4);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_chk, d_c, n * 4, cudaMemcpyDeviceToHost));
  verify("v2 float4", h_chk, h_ref, n, 1e-6);
  printf("  v1 naive   %8.3f ms  %7.1f GB/s\n", ms0, bytes / ms0 / 1e6);
  printf("  v2 float4  %8.3f ms  %7.1f GB/s  (vs v1: %.2fx)\n", ms1, bytes / ms1 / 1e6,
         ms0 / ms1);
  free(h_a); free(h_b); free(h_ref); free(h_chk);
  CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(d_c));
}

// ---------------- transpose：3 级阶梯 ----------------
void run_transpose() {
  const int n = 4096;
  printf("== transpose  (n = %d, 读+写带宽上限约 300 GB/s) ==\n", n);
  float *h_in = rand_f(n * n), *h_ref = (float *)malloc(n * n * 4);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) h_ref[(size_t)j * n + i] = h_in[(size_t)i * n + j];
  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, (size_t)n * n * 4));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)n * n * 4));
  CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)n * n * 4, cudaMemcpyHostToDevice));
  const double bytes = 2.0 * n * n * 4;
  dim3 grid(n / 32, n / 32), block(32, 32);
  float ms[3];
  const char *names[3] = {"v1 naive", "v2 smem", "v3 smem+pad"};
  ms[0] = bench_ms([&] { transpose_naive<<<grid, block>>>(d_in, d_out, n); });
  ms[1] = bench_ms([&] { transpose_smem<<<grid, block>>>(d_in, d_out, n); });
  ms[2] = bench_ms([&] { transpose_pad<<<grid, block>>>(d_in, d_out, n); });
  float *h_chk = (float *)malloc((size_t)n * n * 4);
  transpose_naive<<<grid, block>>>(d_in, d_out, n);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_chk, d_out, (size_t)n * n * 4, cudaMemcpyDeviceToHost));
  verify(names[0], h_chk, h_ref, (size_t)n * n, 1e-6);
  transpose_pad<<<grid, block>>>(d_in, d_out, n);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_chk, d_out, (size_t)n * n * 4, cudaMemcpyDeviceToHost));
  verify(names[2], h_chk, h_ref, (size_t)n * n, 1e-6);
  for (int i = 0; i < 3; ++i)
    printf("  %-12s %8.3f ms  %7.1f GB/s%s\n", names[i], ms[i], bytes / ms[i] / 1e6,
           i ? "" : "  (基线)");
  free(h_in); free(h_ref); free(h_chk);
  CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_out));
}

// ---------------- reduce：4 级阶梯 ----------------
void run_reduce() {
  // 1GB 输入：4090 的 L2 有 72MB，64MB 输入整块进 L2 会测出"L2 带宽"假带宽
  // （2.6~3 TB/s，物理不可能超过 DRAM 峰值）；1GB 强制走 DRAM，口径才是真的
  const int n = 1 << 28;
  printf("== reduce  (n = %d, 1GB 输入避开 L2) ==\n", n);
  float *h_in = rand_f(n);
  double ref = 0;
  for (int i = 0; i < n; ++i) ref += h_in[i];
  float h_ref_f = (float)ref;
  float *d_in, *d_part, *d_out, h_out = 0;
  int g12 = CEIL_DIV(n, REDUCE_BLOCK);          // v1/v2 的块数（一线程一元素）
  int g34 = CEIL_DIV(n, REDUCE_BLOCK) < 4096 ? CEIL_DIV(n, REDUCE_BLOCK) : 4096;
  CUDA_CHECK(cudaMalloc(&d_in, (size_t)n * 4));
  CUDA_CHECK(cudaMalloc(&d_part, (size_t)g12 * 4));
  CUDA_CHECK(cudaMalloc(&d_out, 4));
  CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)n * 4, cudaMemcpyHostToDevice));
  const double bytes = (double)n * 4;
  float ms[4];
  const char *names[4] = {"v1 tree", "v2 interleave", "v3 coarsen", "v4 warp shuffle"};
  ms[0] = bench_ms([&] {
    reduce_naive<<<g12, REDUCE_BLOCK>>>(d_in, d_part, n);
    reduce_finalize<<<1, 1024>>>(d_part, d_out, g12);
  });
  ms[1] = bench_ms([&] {
    reduce_interleave<<<g12, REDUCE_BLOCK>>>(d_in, d_part, n);
    reduce_finalize<<<1, 1024>>>(d_part, d_out, g12);
  });
  ms[2] = bench_ms([&] {
    reduce_coarsen<<<g34, REDUCE_BLOCK>>>(d_in, d_part, n);
    reduce_finalize<<<1, 1024>>>(d_part, d_out, g34);
  });
  ms[3] = bench_ms([&] {
    reduce_warp<<<g34, REDUCE_BLOCK>>>(d_in, d_part, n);
    reduce_finalize<<<1, 1024>>>(d_part, d_out, g34);
  });
  reduce_warp<<<g34, REDUCE_BLOCK>>>(d_in, d_part, n);
  reduce_finalize<<<1, 1024>>>(d_part, d_out, g34);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&h_out, d_out, 4, cudaMemcpyDeviceToHost));
  printf("  [v4 warp shuffle] gpu=%.3f  cpu=%.3f\n", h_out, h_ref_f);
  for (int i = 0; i < 4; ++i)
    printf("  %-15s %8.3f ms  %7.1f GB/s%s\n", names[i], ms[i], bytes / ms[i] / 1e6,
           i ? "" : "  (基线)");
  free(h_in);
  CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_out));
}

// ---------------- GEMM：六级阶梯 ----------------
static float *g_hBuf = nullptr;
static float *g_hRef = nullptr;
static size_t g_nC = 0;
static float g_cublas_ms = 0;

template <class Launch>
void gemm_case(const char *name, Launch &&launch, float *dC) {
  CUDA_CHECK(cudaMemset(dC, 0, g_nC * 4));  // beta=0，初值随意；memset 让对拍更严
  launch();
  CUDA_CHECK(cudaGetLastError());           // 配置错误立刻抓出来
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(g_hBuf, dC, g_nC * 4, cudaMemcpyDeviceToHost));
  verify(name, g_hBuf, g_hRef, g_nC, 5e-2);
  float ms = bench_ms(launch);
  double gflops = 2.0 * 2048.0 * 2048.0 * 2048.0 / ms / 1e6;
  printf("  %-16s %8.3f ms  %8.1f GFLOPS  (%5.1f%% of cublas)\n", name, ms, gflops,
         100.0 * g_cublas_ms / ms);
}

void run_gemm() {
  const int M = 2048, N = 2048, K = 2048;
  const float alpha = 1.0f, beta = 0.0f;
  printf("== gemm  (%dx%d, 峰值约 8.1 TFLOPS, cuBLAS 是标尺) ==\n", M, N);
  size_t sz = (size_t)M * K, szB = (size_t)K * N;
  g_nC = (size_t)M * N;
  float *hA = rand_f(sz), *hB = rand_f(szB);
  g_hBuf = (float *)malloc(g_nC * 4);
  g_hRef = (float *)malloc(g_nC * 4);
  float *dA, *dB, *dC, *dRef;
  CUDA_CHECK(cudaMalloc(&dA, sz * 4));
  CUDA_CHECK(cudaMalloc(&dB, szB * 4));
  CUDA_CHECK(cudaMalloc(&dC, g_nC * 4));
  CUDA_CHECK(cudaMalloc(&dRef, g_nC * 4));
  CUDA_CHECK(cudaMemcpy(dA, hA, sz * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dB, hB, szB * 4, cudaMemcpyHostToDevice));
  // cuBLAS 参考与标尺：行主序 C=A@B 等价于列主序 C'=B·A（列主序视角的转置技巧）
  cublasHandle_t handle;
  cublasCreate(&handle);
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta,
              dRef, N);
  CUDA_CHECK(cudaMemcpy(g_hRef, dRef, g_nC * 4, cudaMemcpyDeviceToHost));
  g_cublas_ms = bench_ms([&] {
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, N, dA, K, &beta,
                dC, N);
  });
  printf("  %-16s %8.3f ms  %8.1f GFLOPS  (标尺)\n", "cublas", g_cublas_ms,
         2.0 * M * N * K / g_cublas_ms / 1e6);
  dim3 g32(CEIL_DIV(M, 32), CEIL_DIV(N, 32));
  dim3 b32(32, 32);
  dim3 g64(CEIL_DIV(N, 64), CEIL_DIV(M, 64));
  dim3 g128(CEIL_DIV(N, 128), CEIL_DIV(M, 128));
  gemm_case("v1 naive", [&] {
    gemm_naive<<<g32, b32>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  gemm_case("v2 coalesce", [&] {
    gemm_coalesce<32><<<g32, 1024>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  gemm_case("v3 smem", [&] {
    gemm_smem<32><<<g32, 1024>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  gemm_case("v4 block1d", [&] {
    gemm_block1d<64, 64, 8, 8><<<g64, 512>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  gemm_case("v5 block2d", [&] {
    gemm_block2d<128, 128, 8, 8, 8><<<g128, 256>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  gemm_case("v6 float4", [&] {
    gemm_float4<128, 128, 8, 8, 8><<<g128, 256>>>(M, N, K, alpha, dA, dB, beta, dC);
  }, dC);
  cublasDestroy(handle);
  free(hA); free(hB); free(g_hBuf); free(g_hRef);
  CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB));
  CUDA_CHECK(cudaFree(dC)); CUDA_CHECK(cudaFree(dRef));
}

int main(int argc, char **argv) {
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("设备: %s\n", prop.name);
  std::string which = argc > 1 ? argv[1] : "all";
  if (which == "vecadd" || which == "all") run_vecadd();
  if (which == "transpose" || which == "all") run_transpose();
  if (which == "reduce" || which == "all") run_reduce();
  if (which == "gemm" || which == "all") run_gemm();
  return 0;
}
