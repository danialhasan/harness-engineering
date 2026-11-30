import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel(
    Q, K, V, O,
    sqb, sqh, sqm, sqd,
    skb, skh, skn, skd,
    svb, svh, svn, svd,
    sob, soh, som, sod,
    H, N, GROUP,
    window, sm_scale, softcap,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    kvh = h // GROUP

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_D)
    offs_nb = tl.arange(0, BLOCK_N)

    q_ptrs = Q + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_d[None, :] * sqd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < N, other=0.0)

    k_base = K + b * skb + kvh * skh
    v_base = V + b * svb + kvh * svh

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)

    lo = start_m - window + 1
    lo = tl.maximum(lo, 0)
    lo = (lo // BLOCK_N) * BLOCK_N
    hi = tl.minimum(start_m + BLOCK_M, N)

    inv_cap = 1.0 / softcap

    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + offs_nb
        n_ok = offs_n < N
        k_ptrs = k_base + offs_n[:, None] * skn + offs_d[None, :] * skd
        v_ptrs = v_base + offs_n[:, None] * svn + offs_d[None, :] * svd
        k = tl.load(k_ptrs, mask=n_ok[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_ok[:, None], other=0.0)

        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        # softcap * tanh(s / softcap), numerically stable tanh
        x = s * inv_cap
        ax = tl.abs(x)
        e = tl.exp(-2.0 * ax)
        t = (1.0 - e) / (1.0 + e)
        t = tl.where(x < 0, -t, t)
        s = softcap * t

        valid = (offs_n[None, :] <= offs_m[:, None]) \
            & (offs_n[None, :] > offs_m[:, None] - window) \
            & n_ok[None, :]
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.float16), v)
        m_i = m_new

    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    o_ptrs = O + b * sob + h * soh + offs_m[:, None] * som + offs_d[None, :] * sod
    tl.store(o_ptrs, out.to(tl.float16), mask=offs_m[:, None] < N)


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    assert q.is_cuda and k.is_cuda and v.is_cuda
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, H, N, D = q.shape
    Hkv = k.shape[1]
    group = H // Hkv
    o = torch.empty((B, H, N, D), device=q.device, dtype=torch.float16)

    BLOCK_M = 64
    BLOCK_N = 64
    grid = (triton.cdiv(N, BLOCK_M), B * H)
    _fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, N, group,
        int(window_size), 1.0 / math.sqrt(D), float(softcap),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_D=D,
        num_warps=4, num_stages=2,
    )
    return o
