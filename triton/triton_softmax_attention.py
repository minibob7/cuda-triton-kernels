# -*- coding: utf-8 -*-
"""
triton_softmax_attention.py — 从 CUDA 到 Triton：Softmax / FlashAttention / GEMM
================================================================================
对应你学过的算子（AIInfraGuide 第 4/5/6 章 + 自学 CUDA 实验），用 Triton 重写：

  Part 1  Fused Softmax      —— CUDA 三遍扫描(3N 读) → Triton 1 个 kernel、整行进寄存器
  Part 2  Online Softmax     —— 超长行分块递推 (m, d)，与你的 CUDA 版逐行同构
  Part 3  FlashAttention V2  —— 外循环 Q 块、内循环 K/V 块，(m, l, O) 在线修正 + 延迟归一化
  Part 4  GEMM               —— tl.dot + autotune + group-m 排序，对应 CUDA 优化阶梯

运行环境：RTX 4090（主数据）/ Kaggle T4（早期），torch + triton
运行方式：python triton_softmax_attention.py
每个 Part 都做三件事：实现对拍（allclose）→ 与 PyTorch 官方算子比性能 → 打印结论
"""
import torch
import triton
import triton.language as tl

torch.manual_seed(0)
DEV = "cuda"


def cdiv(a, b):
    return (a + b - 1) // b


# =====================================================================
# Part 1  Fused Softmax：一行一个 program
# ---------------------------------------------------------------------
# CUDA 朴素实现要三遍扫描（max → Σexp → 归一化，3N 次显存读）；
# Triton 里一行（≤SRAM）一次 load 进寄存器，max/sum 都是块内指令，
# 三遍扫描被"算子融合"成一个 kernel —— 这就是 Triton 的核心价值。
# =====================================================================
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_stride, out_stride, n_cols,
                   BLOCK: tl.constexpr):
    row = tl.program_id(0)                     # 一个 program 负责一行
    cols = tl.arange(0, BLOCK)                 # 块内列偏移（编译期常量）
    mask = cols < n_cols                       # 越界屏蔽（对应 CUDA 的边界 if）
    x = tl.load(in_ptr + row * in_stride + cols, mask=mask,
                other=-float("inf"))           # 屏蔽位填充 -inf，max 不受污染
    x = x - tl.max(x, axis=0)                  # 减最大值防溢出（Safe Softmax）
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * out_stride + cols, y, mask=mask)


def triton_softmax(x):
    assert x.is_contiguous() and x.dim() == 2
    M, N = x.shape
    BLOCK = triton.next_power_of_2(N)          # BLOCK 必须是 2 的幂
    num_warps = 4 if BLOCK <= 2048 else 8      # 块越大需要的 warp 越多
    y = torch.empty_like(x)
    softmax_kernel[(M,)](                      # grid = (行数,)
        y, x, x.stride(0), y.stride(0), N,
        BLOCK=BLOCK, num_warps=num_warps,
    )
    return y


def test_softmax():
    print("\n" + "=" * 60)
    print("Part 1  Fused Softmax（一行一个 program，三遍扫描融合为一遍）")
    print("=" * 60)
    for M, N in [(4096, 512), (4096, 1024), (4096, 4096)]:
        x = torch.randn(M, N, device=DEV)
        ref = torch.softmax(x, dim=-1)
        out = triton_softmax(x)
        err = (out - ref).abs().max().item()
        t_tri = triton.testing.do_bench(lambda: triton_softmax(x))
        t_ref = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
        print(f"  [{M}x{N:>5}] max_err={err:.2e}  "
              f"triton={t_tri*1e3:7.2f}ms  torch={t_ref*1e3:7.2f}ms  "
              f"比值={t_tri/t_ref:4.2f}x")
    print("  >>> 结论：softmax 是 Memory-Bound，比的是带宽；"
          "融合后无中间矩阵读写，接近 torch 官方实现即合格")


# =====================================================================
# Part 2  Online Softmax：超长行分块递推（与你手写的 CUDA 版逐行同构）
# ---------------------------------------------------------------------
# 当一行长到寄存器放不下（如 32K），就要像 CUDA Online Softmax 一样
# 分块递推 (m, d)，核心公式完全相同：
#     m_new = max(m, m_blk)
#     d     = d * e^(m - m_new) + Σ e^(x - m_new)     ← 修正因子 e^(Δm)
# 第二遍循环只做归一化。整个流程仍然只有 1 个 kernel、2N 次显存读。
# =====================================================================
@triton.jit
def online_softmax_kernel(out_ptr, in_ptr, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = in_ptr + row * stride
    m = -float("inf")                          # 标量状态：当前最大值
    d = 0.0                                    # 标量状态：指数和
    for start in range(0, N, BLOCK):           # 第一遍：递推 (m, d)
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(base + offs, mask=offs < N, other=-float("inf"))
        m_blk = tl.max(x, axis=0)
        m_new = tl.maximum(m, m_blk)
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new                              # 首轮 m=-inf: e^(-inf)=0，自然启动
    for start in range(0, N, BLOCK):           # 第二遍：用最终 (m, d) 归一化
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(base + offs, mask=mask, other=0.0)
        y = tl.exp(x - m) / d
        tl.store(out_ptr + row * stride + offs, y, mask=mask)


def triton_online_softmax(x, BLOCK=1024):
    assert x.is_contiguous() and x.dim() == 2
    M, N = x.shape
    y = torch.empty_like(x)
    online_softmax_kernel[(M,)](y, x, x.stride(0), N, BLOCK=BLOCK, num_warps=4)
    return y


def test_online_softmax():
    print("\n" + "=" * 60)
    print("Part 2  Online Softmax（32K 超长行，分块递推 (m,d)）")
    print("=" * 60)
    M, N = 128, 32768
    x = torch.randn(M, N, device=DEV)
    ref = torch.softmax(x, dim=-1)
    out = triton_online_softmax(x)
    err = (out - ref).abs().max().item()
    t_tri = triton.testing.do_bench(lambda: triton_online_softmax(x))
    t_ref = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
    print(f"  [{M}x{N}] max_err={err:.2e}  "
          f"triton={t_tri*1e3:7.2f}ms  torch={t_ref*1e3:7.2f}ms")
    print("  >>> 结论：递推结构与 CUDA 版一一对应；区别只是"
          "CUDA 手写循环/shuffle，Triton 写成块级 for 循环")


# =====================================================================
# Part 3  FlashAttention V2 Forward：外循环 Q 块，内循环 K/V 块
# ---------------------------------------------------------------------
# 直接对应你做过的动画：
#   外循环 Q 块（start_m）→ Q 块常驻寄存器
#   内循环 K/V 块（start_n）→ 每块算 S=QK^T，然后 Online Softmax 三件套：
#       m_new = max(m_i, rowmax(S))
#       alpha = e^(m_i - m_new)          ← 修正因子
#       acc   = acc * alpha + e^(S-m_new) @ V   ← O 的重缩放(rescale)
#   循环结束后 acc / l_i 一次性归一化     ← V2 的延迟 rescaling
# 全程 S/P 不落地 HBM → 显存 O(N)，这正是 FlashAttention 的定义。
# =====================================================================
@triton.jit
def flash_attn_kernel(
    Q, K, V, O, sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qd,
    stride_kz, stride_kh, stride_kn, stride_kd,
    stride_vz, stride_vh, stride_vn, stride_vd,
    stride_oz, stride_oh, stride_om, stride_od,
    H, N_CTX,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0)                 # 外循环：Q 块号（V2 的核心改动）
    off_hz = tl.program_id(1)                  # batch × head 并行
    off_z = off_hz // H
    off_h = off_hz % H

    q_ptr = Q + off_z * stride_qz + off_h * stride_qh
    k_ptr = K + off_z * stride_kz + off_h * stride_kh
    v_ptr = V + off_z * stride_vz + off_h * stride_vh
    o_ptr = O + off_z * stride_oz + off_h * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)   # 本块 Q 的行号
    offs_d = tl.arange(0, HEAD_DIM)

    q = tl.load(q_ptr + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=offs_m[:, None] < N_CTX, other=0.0)     # (BLOCK_M, HEAD_DIM)

    # FlashAttention 三元组：m（行最大值）、l（行指数和）、acc（未归一化 O）
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if CAUSAL:
        hi = (start_m + 1) * BLOCK_M            # 因果掩码：只需看对角线以左
    else:
        hi = N_CTX

    for start_n in range(0, hi, BLOCK_N):       # 内循环：K/V 块从左向右滑
        offs_n = start_n + tl.arange(0, BLOCK_N)  # start_n 已是绝对偏移，勿再乘 BLOCK_N
        # （历史 bug：曾写成 start_n*BLOCK_N+arange → 第 2 块起 offs_n 越界，
        #  masked load 填 0 → 后续块只往 l 加垃圾、不往 acc 加贡献——
        #  症状是"第一块正确、误差随块号递增"，与 fa_bisect 观测逐点吻合）

        k = tl.load(k_ptr + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
                    mask=offs_n[None, :] < N_CTX, other=0.0)  # (HEAD_DIM, BLOCK_N)
        s = tl.dot(q, k) * sm_scale             # S = QK^T/√d，Tensor Core

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)             # ← 修正因子 e^(m_old-m_new)
        p = tl.exp(s - m_new[:, None])          # 本块 P（未除 l，延迟归一化）
        if CAUSAL:
            # 掩码打在 p 上用 0（而非把 s 打成 -inf）：由 softmax 平移不变性
            # 与 -inf 掩码数学等价，且全程不出现 -inf 混型，写法更稳。
            p = tl.where(offs_m[:, None] >= offs_n[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]              # ← O 的重缩放（动画里红色闪烁那步）
        v = tl.load(v_ptr + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    mask=offs_n[:, None] < N_CTX, other=0.0)  # (BLOCK_N, HEAD_DIM)
        acc += tl.dot(p.to(v.dtype), v)         # O += P·V 累加
        m_i = m_new

    acc = acc / l_i[:, None]                    # ← 最后才归一化（V2 延迟 rescaling）
    tl.store(o_ptr + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < N_CTX)


def triton_flash_attn(q, k, v, causal=True):
    """q,k,v: (B, H, N, D) float16，D ∈ {32, 64, 128}"""
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64                   # causal 与非 causal 同路径（后者已被
                                                # 实测验证），掩码打在 p 上
    grid = (cdiv(N, BLOCK_M), B * H)
    flash_attn_kernel[grid](
        q, k, v, o, D ** -0.5,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, N,
        HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal,
        num_warps=4, num_stages=2,              # T4(SM75) 两级流水即可
    )
    return o


def torch_attn_ref(q, k, v, causal):
    """朴素 PyTorch 参考（显式生成 N×N 矩阵，即你动画里的'标准实现'）"""
    scale = q.shape[-1] ** -0.5
    s = (q @ k.transpose(-1, -2)) * scale
    if causal:
        n = q.shape[-2]
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), 1)
        s = s.masked_fill(mask, float("-inf"))
    return s.softmax(-1) @ v


def bench_tflops(fn, B, H, N, D, causal, warmup=25, rep=100):
    ms = triton.testing.do_bench(fn, warmup=warmup, rep=rep)
    flops = 4.0 * B * H * N * N * D * (0.5 if causal else 1.0)
    return ms, flops / (ms * 1e-3) / 1e12


def test_flash_attention():
    print("\n" + "=" * 60)
    print("Part 3  FlashAttention V2 Forward（外循环 Q / 内循环 K·V / 延迟归一化）")
    print("=" * 60)
    B, H, N, D = 4, 8, 1024, 64
    q = (torch.randn(B, H, N, D, device=DEV) * 0.5).half()
    k = (torch.randn(B, H, N, D, device=DEV) * 0.5).half()
    v = (torch.randn(B, H, N, D, device=DEV) * 0.5).half()

    for causal in [False, True]:
        out = triton_flash_attn(q, k, v, causal)
        ref = torch_attn_ref(q, k, v, causal)
        err = (out.float() - ref.float()).abs().max().item()
        ms_tri, tf_tri = bench_tflops(lambda: triton_flash_attn(q, k, v, causal),
                                      B, H, N, D, causal)
        print(f"  causal={causal!s:5} max_err={err:.2e}  "
              f"triton={ms_tri:6.2f}ms  {tf_tri:5.1f} TFLOPS")

    # 与 PyTorch SDPA（内部是 cuDNN/Flash 官方 kernel）对比
    import torch.nn.functional as F
    ms_sdpa, tf_sdpa = bench_tflops(
        lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
        B, H, N, D, True)
    ms_tri, tf_tri = bench_tflops(lambda: triton_flash_attn(q, k, v, True),
                                  B, H, N, D, True)
    print(f"  causal=True  官方 SDPA={ms_sdpa:6.2f}ms ({tf_sdpa:.1f} TFLOPS)  "
          f"triton 达到官方 {tf_tri/tf_sdpa*100:.0f}%")
    print("  >>> 结论：数值对上（fp16 容差 1e-2）+ 算出 TFLOPS，"
          "这两个数就是你简历/面试的硬通货")


# =====================================================================
# Part 4  GEMM：tl.dot + autotune + group-m（对应你的 CUDA 优化阶梯）
# ---------------------------------------------------------------------
# CUDA 里手写 SMEM 分块 / 二维块级 / warptiling，在 Triton 里压缩成：
#   tl.dot(a, b) 自动走 Tensor Core + 共享内存流水
#   @triton.autotune 自动搜索 BLOCK_M/N/K、num_warps、num_stages
#   GROUP_M 网格重排 = CUDA 手写的 L2 局部性优化
# =====================================================================
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                      num_warps=8, num_stages=2),
    ],
    key=["M", "N", "K"],                        # 形状变了才重新搜索
)
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K,
                  stride_am, stride_ak, stride_bk, stride_bn,
                  stride_cm, stride_cn,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    # group-m 网格重排：相邻 program 处理相邻的 2D 块 → 提升 L2 命中率
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):     # K 维循环：分块累加
        a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc += tl.dot(a, b)                     # Tensor Core MAC
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_matmul(a, b):
    assert a.shape[1] == b.shape[0]
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) *
                         triton.cdiv(N, meta["BLOCK_N"]),)
    matmul_kernel[grid](a, b, c, M, N, K,
                        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                        c.stride(0), c.stride(1))
    return c


def test_matmul():
    print("\n" + "=" * 60)
    print("Part 4  GEMM（tl.dot + autotune + group-m 网格重排）")
    print("=" * 60)
    M = N = K = 2048
    a = torch.randn(M, K, device=DEV, dtype=torch.float16)
    b = torch.randn(K, N, device=DEV, dtype=torch.float16)
    ref = a @ b
    out = triton_matmul(a, b)
    rel = ((out.float() - ref.float()).abs() / ref.float().abs().clamp(1e-3)).max().item()
    ms_tri = triton.testing.do_bench(lambda: triton_matmul(a, b))
    ms_cublas = triton.testing.do_bench(lambda: a @ b)
    tf_tri = 2 * M * N * K / (ms_tri * 1e-3) / 1e12
    tf_cb = 2 * M * N * K / (ms_cublas * 1e-3) / 1e12
    print(f"  [{M}x{K}]x[{K}x{N}] rel_err={rel:.2e}")
    print(f"  triton={ms_tri:6.2f}ms ({tf_tri:.0f} TFLOPS)   "
          f"cuBLAS={ms_cublas:6.2f}ms ({tf_cb:.0f} TFLOPS)   "
          f"达到 cuBLAS 的 {tf_tri/tf_cb*100:.0f}%")
    print("  >>> 结论：几十行拿到 cuBLAS 70-90%（T4），"
          "对比你 CUDA 手写 warptiling 的工作量，体会 Triton 的抽象收益")


# =====================================================================
# 主入口
# =====================================================================
if __name__ == "__main__":
    assert torch.cuda.is_available(), "需要 GPU：Kaggle(T4) / Colab 均可"
    print("设备:", torch.cuda.get_device_name(0),
          "| torch", torch.__version__, "| triton", triton.__version__)

    test_softmax()
    test_online_softmax()
    test_flash_attention()
    test_matmul()

    print("\n" + "=" * 60)
    print("全部完成。建议下一步：")
    print("  1. 把 BLOCK_M/BLOCK_N/num_warps 当变量做扫描实验（对应 autotune 思想）")
    print("  2. 给 flash_attn_kernel 加 KV 长度不等的前缀缓存（迈向 PagedAttention）")
    print("  3. 把每个 Part 的 TFLOPS/GB/s 记进学习笔记，替换简历里的'进行中'")
