#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FlashAttention 数值三向诊断 + 性能（约 1 分钟）：
   Triton kernel vs PyTorch SDPA vs fp32 精确基准，causal 两态分别验证。
前置：与 triton_softmax_attention.py 同目录。
用法：python fa_diag.py
"""
import os, sys, torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from triton_softmax_attention import triton_flash_attn

torch.manual_seed(0)
B, H, N, D = 4, 8, 1024, 64
q = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()
k = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()
v = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()

# fp32 精确基准（causal / 非 causal 各一份，双精度口径）
def fp32_ref(causal):
    qf, kf, vf = q.float(), k.float(), v.float()
    s = (qf @ kf.transpose(-1, -2)) * (D ** -0.5)
    if causal:
        mask = torch.triu(torch.ones(N, N, dtype=torch.bool, device="cuda"), 1)
        s = s.masked_fill(mask, float("-inf"))
    return s.softmax(-1) @ vf

def err(a, b):
    return (a.float() - b.float()).abs().max().item()

print(f"GPU: {torch.cuda.get_device_name(0)}  (B,H,N,D)=({B},{H},{N},{D})")
ok = True
for causal in (False, True):
    out_tri = triton_flash_attn(q, k, v, causal)
    out_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    ref = fp32_ref(causal)
    e_tri, e_sdpa = err(out_tri, ref), err(out_sdpa, ref)
    line_ok = e_tri <= 2e-2 or e_tri <= 3 * max(e_sdpa, 1e-3)
    ok = ok and line_ok
    print(f"causal={causal!s:5}  triton vs fp32: {e_tri:.3e} | SDPA vs fp32: {e_sdpa:.3e}"
          f" | triton vs SDPA: {err(out_tri, out_sdpa):.3e}  {'OK' if line_ok else 'FAIL'}")

# 性能（causal=True 口径与之前一致）
from triton_softmax_attention import bench_tflops
ms_tri, tf_tri = bench_tflops(lambda: triton_flash_attn(q, k, v, True), B, H, N, D, True)
ms_sdpa, tf_sdpa = bench_tflops(
    lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True), B, H, N, D, True)
print(f"\n性能 causal=True: triton {tf_tri:.1f} TFLOPS ({ms_tri:.2f}ms)"
      f" | SDPA {tf_sdpa:.1f} TFLOPS ({ms_sdpa:.2f}ms)"
      f" | triton/SDPA = {tf_tri/tf_sdpa*100:.0f}%")
print(">>> " + ("数值全部通过，性能数字可上简历" if ok else
                "仍有数值问题，把本输出发我"))
