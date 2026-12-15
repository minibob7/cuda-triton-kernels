# CUDA 算子优化阶梯

Pure CUDA 算子优化阶梯（vecadd / transpose / reduction / GEMM 01→06），每级只改一个瓶颈。计时用 CUDA event（3 次 warmup + 20 次取中位数），每级与 cuBLAS / CPU 参考对拍校验，RTX 4090 实测。

| 算子 | 版本 | 实测 |
|---|---|---|
| vecadd | naive → float4 | 927 → 923 GB/s（92% 峰值，合并访存已打满带宽）|
| transpose | naive → smem → +1 padding | 658 → 716 → 809 GB/s（80% 峰值，+1 padding 消 32 路 bank conflict）|
| reduction | 树形 → 交错寻址 → 粗化 → warp shuffle | 407.8 → 555.0 → 944.6 → 944.7 GB/s（94% 峰值）|
| GEMM 2048³ fp32 | naive → 合并访存 → SMEM 分块 → 一维分块 → 二维分块 → float4 | 0.7% → 43.0 TFLOPS = cuBLAS 的 81%（标尺 52.9）|

注：reduction 初测 64MB 输入整块命中 RTX 4090 的 72MB L2 缓存出现假带宽，上表已改用 1GB 输入校准为真实 DRAM 口径。

## 目录

```
cuda/
  main.cu        # 编译入口：计时 / 对拍 / cuBLAS 标尺
  common.cuh     # 计时、校验、收尾归约
  vecadd/        # 2 个版本
  transpose/     # 3 个版本
  reduce/        # 4 个版本
  gemm/          # 6 个版本
```

## 复现

```bash
cd cuda && nvcc -O3 -std=c++17 -arch=sm_89 main.cu -o ladder -lcublas
./ladder            # 或 ./ladder gemm 单跑一条阶梯
```

## License

MIT
