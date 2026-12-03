#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FlashAttention bug 二分定位（约 1~2 分钟，N=256 快速口径）。
从底往上逐层验证：loads → 静态 attention（dot+exp+norm）→ 在线 softmax 循环，
再扫 num_warps/num_stages/块尺寸配置，最后输出误差的位置分布。
哪一层第一次 FAIL，bug 就在哪一层。用法：python fa_bisect.py
"""
import os, sys, torch
import triton
import triton.language as tl

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from triton_softmax_attention import flash_attn_kernel

torch.manual_seed(0)
B, H, N, D = 1, 1, 256, 64
q = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()
k = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()
v = (torch.randn(B, H, N, D, device="cuda") * 0.5).half()
SCALE = D ** -0.5


def fp32_ref(qt, kt, vt, causal):
    qf, kf, vf = qt.float(), kt.float(), vt.float()
    n = qt.shape[-2]
    s = (qf @ kf.transpose(-1, -2)) * SCALE
    if causal:
        m = torch.triu(torch.ones(n, n, dtype=torch.bool, device="cuda"), 1)
        s = s.masked_fill(m, float("-inf"))
    return s.softmax(-1) @ vf


def err(a, b):
    return (a.float() - b.float()).abs().max().item()


def show(tag, e, bar=2e-2):
    print(f"  {tag:36s} err={e:.3e}  {'FAIL' if e > bar else 'PASS'}")


# ---------------- 层 1：loads / 指针算术 ----------------
@triton.jit
def copy_kernel(Q, O, stride_qm, stride_qd, stride_om, stride_od,
                BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    x = tl.load(Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    tl.store(O + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od, x)


print("层 1：loads（拷贝 q，应逐位一致）")
q2, k2, v2 = q[0, 0], k[0, 0], v[0, 0]
o1 = torch.empty_like(q2)
copy_kernel[(4,)](q2, o1, q2.stride(0), q2.stride(1), o1.stride(0), o1.stride(1),
                  BLOCK_M=64, HEAD_DIM=D)
show("L1 loads", (o1 - q2).abs().max().item(), bar=1e-3)

# ---------------- 层 2：静态 attention（无在线循环）----------------
@triton.jit
def static_attn_kernel(Q, K, V, O, sm_scale,
                       stride_qm, stride_qd, stride_kn, stride_kd,
                       stride_vn, stride_vd, stride_om, stride_od,
                       BLOCK_M: tl.constexpr, N_CTX: tl.constexpr,
                       HEAD_DIM: tl.constexpr, CAST16: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N_CTX)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd)
    kT = tl.load(K + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd)
    s = tl.dot(q, kT) * sm_scale
    m = tl.max(s, 1)
    p = tl.exp(s - m[:, None])
    l = tl.sum(p, 1)
    vv = tl.load(V + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd)
    if CAST16:
        acc = tl.dot(p.to(vv.dtype), vv)
    else:
        acc = tl.dot(p.to(tl.float32), vv.to(tl.float32))
    o = acc / l[:, None]
    tl.store(O + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
             o.to(O.dtype.element_ty))


print("\n层 2：静态 attention（单次 dot+exp+norm，无在线循环）")
ref_nc = fp32_ref(q, k, v, False)
for cast16, tag in ((True, "dot=fp16"), (False, "dot=fp32")):
    o2 = torch.empty_like(q)
    static_attn_kernel[(4,)](q2, k2, v2, o2[0, 0], SCALE,
                             q2.stride(0), q2.stride(1), k2.stride(0), k2.stride(1),
                             v2.stride(0), v2.stride(1),
                             o2[0, 0].stride(0), o2[0, 0].stride(1),
                             BLOCK_M=64, N_CTX=N, HEAD_DIM=D, CAST16=cast16,
                             num_warps=8)
    show(f"L2 static attn ({tag})", err(o2, ref_nc))

# ---------------- 层 3：在线 flash（模块原 kernel）扫配置 ----------------
def run_flash(qt, kt, vt, causal, num_warps=4, num_stages=2,
              BLOCK_M=64, BLOCK_N=64):
    n = qt.shape[-2]
    o = torch.empty_like(qt)
    grid = ((n + BLOCK_M - 1) // BLOCK_M, qt.shape[0] * qt.shape[1])
    flash_attn_kernel[grid](
        qt, kt, vt, o, SCALE,
        qt.stride(0), qt.stride(1), qt.stride(2), qt.stride(3),
        kt.stride(0), kt.stride(1), kt.stride(2), kt.stride(3),
        vt.stride(0), vt.stride(1), vt.stride(2), vt.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        qt.shape[1], n, HEAD_DIM=D,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages)
    return o


print("\n层 3：在线 flash（模块原 kernel），非 causal 扫配置")
for tag, kw in [("ws=4 st=2（现行）", dict(num_warps=4, num_stages=2)),
                ("ws=4 st=1（关流水线）", dict(num_warps=4, num_stages=1)),
                ("ws=8 st=2", dict(num_warps=8, num_stages=2)),
                ("ws=8 st=3", dict(num_warps=8, num_stages=3))]:
    show("L3 flash " + tag, err(run_flash(q, k, v, False, **kw), ref_nc))
for bm, bn in [(32, 32), (128, 64), (64, 32)]:
    show(f"L3 flash BM={bm} BN={bn}",
         err(run_flash(q, k, v, False, BLOCK_M=bm, BLOCK_N=bn), ref_nc))

# 迭代次数探针：N=128（2 次内循环）vs N=256（4 次）——误差是否随迭代数变化
qs, ks, vs = q[..., :128, :], k[..., :128, :], v[..., :128, :]
ref128 = fp32_ref(qs, ks, vs, False)
show("L3 flash N=128（2 次迭代）", err(run_flash(qs, ks, vs, False), ref128))
show("L3 flash N=128 causal", err(run_flash(qs, ks, vs, True), fp32_ref(qs, ks, vs, True)))

# ---------------- 层 4：误差位置定位 ----------------
print("\n层 4：误差位置分布（ws=4 st=2）")
for causal in (False, True):
    out = run_flash(q, k, v, causal)
    ref = fp32_ref(q, k, v, causal)
    diff = (out - ref).abs()
    print(f"  causal={causal!s:5}  按行块分解：")
    for blk in range(4):
        rows = diff[0, 0, blk * 64:(blk + 1) * 64]
        print(f"    行块[{blk * 64:3d},{(blk + 1) * 64:3d})  "
              f"max={rows.max().item():.3e}  mean={rows.mean().item():.3e}")
    am = int(diff.argmax())
    row, col = divmod(am, D)
    print(f"    最大误差 @ 行{row} 列{col} = {diff.flatten()[am].item():.3e}")
    print(f"    kernel[0,0,:2,:3]={out[0, 0, :2, :3].float().tolist()}")
    print(f"    ref   [0,0,:2,:3]={ref[0, 0, :2, :3].tolist()}")

print("\n>>> 把以上全部输出发回，即可定位到出错层。")
