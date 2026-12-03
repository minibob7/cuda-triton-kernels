# GPU 算子优化阶梯（CUDA + Triton）

自学项目：从朴素实现出发，把 vecadd / transpose / reduction / GEMM 每个算子按「一次只改一个瓶颈」做成版本阶梯，配套自建 benchmark（CUDA event 计时 + 中位数）与逐级对拍校验；再用 Triton 复写 Softmax / FlashAttention / GEMM，对照 PyTorch 官方实现验证数值与性能。

代码按算子分目录，每个版本文件名的 `01/02/03…` 序号即阶梯打开顺序——照着序号读，每一档只差一个优化点。

## 环境

| 项 | 值 |
|---|---|
| GPU | RTX 4090（峰值带宽 1008 GB/s）；早期数据在 Kaggle T4 |
| 工具链 | CUDA 12.8 / nvcc，PyTorch 2.8.0，Triton 3.4.0 |
| 计时 | CUDA event，3 次 warmup + 20 次取中位数 |
| 校验 | 每一级与 cuBLAS / PyTorch 官方实现逐级对拍（allclose） |

## CUDA 阶梯实测

| 算子 | 阶梯（文件序号 01→…） | 实测（4090，1GB 输入 DRAM 口径） |
|---|---|---|
| vecadd | 01 naive → 02 float4 | 927 → 923 GB/s（92% 峰值）|
| transpose | 01 naive → 02 smem → 03 +1 padding | 658 → 716 → **809 GB/s**（80% 峰值）|
| reduction | 01 树形 → 02 交错寻址 → 03 粗化 → 04 warp shuffle | 407.8 → 555.0 → 944.6 → **944.7 GB/s**（94% 峰值）|
| GEMM 2048³ fp32 | 01 naive → 02 合并访存 → 03 SMEM 分块 → 04 一维寄存器分块 → 05 二维分块 → 06 float4+转置 | 0.7% → **43.0 TFLOPS = cuBLAS 的 81%**（标尺 cuBLAS 52.9）|

### 两个口径故事（方法论的证据）

- **L2 假带宽**：reduction 早期用 64MB 输入测出 2.6~3 TB/s——64MB 整块命中 4090 的 72MB L2，测的是缓存带宽不是 DRAM。改 1GB 输入后才是真实口径（上表数字）。
- **对拍拦下过错误版本**：逐级对拍曾拦下一个边界处理有数值错误的 GEMM 版本，弃用——这就是坚持每一级对拍的原因。
- **vecadd 的「无增量」结论**：float4 相比 naive 基本持平（927 vs 923），说明合并访存基线已让 memory-bound 饱和——无增量本身就是 roofline 的验证。

### GEMM 之后的路线（未在本仓展开）

公开阶梯到 06 为止。继续往上的方向：warp 级分块（寄存器复用更细、warp 间不等待）、cp.async 双缓冲（访存与计算重叠）、swizzle（SMEM 访问相位错开）、autotune 搜索块形/num_warps/num_stages。fp32 路径的天花板受 FMA 限制，换 fp16 走 tensor core 才到另一个量级（见下面 Triton 部分）。

## Triton（同机同卡）

| 算子 | 结果 |
|---|---|
| fused softmax | 与 torch softmax 同量级（memory-bound，双双接近带宽峰值）|
| GEMM fp16（tl.dot + autotune） | autotune 后 138 TFLOPS ≈ cuBLAS 同口径的 98% |
| FlashAttention V2 前向 | causal 63.4 TFLOPS ≈ PyTorch SDPA 同口径的 1.22 倍；对 fp32 精确基准误差 9.8e-4（与 SDPA 同精度量级）|

说明：Triton 的性能主要来自 autotune 搜到的调度参数（块形 / num_warps / num_stages）与 `tl.dot` 映射的 tensor core 指令，不是逐级手调的结果；causal FA 略快于 SDPA 的原因（内循环按因果边界截断、跳过上三角块的访存与计算）在 `triton/` 代码注释里有展开。

## FlashAttention 排障记录（一次完整的 bug 定位）

FA kernel 对拍误差 0.39（causal）。排查过程：

1. 三向对拍（kernel vs SDPA vs fp32 基准）确认是 kernel 的问题，排除参考实现与 fp16 精度因素；
2. 分层二分（`fa_bisect.py`）：loads 层逐位一致 → 静态 attention 正确 → 在线循环层出错，且误差随行块号递增、恰有一次迭代的行块精确；
3. 定位到内循环把已是绝对偏移的循环变量又乘了一次 BLOCK_N，第 2 块起访存越界、被 mask 填 0——分母被污染、后续块对分子零贡献；
4. 修复一行后 fp64 仿真与实机双双通过（`fa_diag.py` 输出：causal 9.8e-4、非 causal 3.0e-5）。

排查工具与当时的分层证据都保留在 `triton/` 下。

## 目录

```
week1-cuda-labs/          # 早期入门实验（Kaggle T4）：vector add / transpose / reduction / histogram / stencil 独立练习
cuda/
  main.cu                  # 编译入口：计时 / 对拍 / cuBLAS 标尺
  common.cuh               # 计时、校验宏、收尾归约
  01_vecadd_naive.cuh … 02_vecadd_float4.cuh
  01_transpose_naive.cuh … 03_transpose_pad.cuh
  01_reduce_naive.cuh … 04_reduce_warp.cuh
  01_gemm_naive.cuh … 06_gemm_float4.cuh
triton/
  triton_softmax_attention.py  # softmax / online softmax / FA V2 / GEMM 四部分
  fa_diag.py                   # FA 数值三向诊断 + 性能对照
  fa_bisect.py                 # FA 分层二分排障工具
```

## 复现

```bash
# CUDA 侧
cd cuda && nvcc -O3 -std=c++17 -arch=sm_89 main.cu -o ladder -lcublas
./ladder            # 或 ./ladder gemm 单跑一条阶梯

# Triton 侧（需要 torch + triton）
cd triton && python triton_softmax_attention.py   # 四部分逐个对拍 + 比性能
python fa_diag.py                                   # FA 数值与性能定案
```

尺寸约束：GEMM 的 M/N/K 取 128 的倍数、N/K 是 4 的倍数（float4 对齐）；transpose 取 32 的倍数。边界 tile 的掩码处理未做，是已知待改进项。

## 参考

- PMPP（Programming Massively Parallel Processors）——阶梯主线
- NVIDIA CUDA C++ Programming Guide / Best Practices
- AIInfraGuide《CUDA 编程与算子优化》（Reduce / GEMM / Softmax / FlashAttention 各章）
- Si Boehm: How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance——本仓 GEMM 阶梯的叙事参照
- FlashAttention-2: Faster Attention with Better Parallelism and Work Sharing
- Triton 官方 tutorial（fused attention / matmul）

## License

MIT
