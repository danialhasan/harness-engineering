import math

import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_sw_softcap_fwd_kernel(
    Q, K, V, O,
    S,                 # sequence length (runtime int)
    WINDOW,            # sliding window size (runtime int)
    scale,             # 1/sqrt(D)
    softcap,           # softcap value (float)
    inv_softcap,       # 1/softcap
    H: tl.constexpr,       # number of query heads
    HK: tl.constexpr,      # number of kv heads
    GROUP: tl.constexpr,   # H // HK
    D: tl.constexpr,       # head dim (power of two)
    USE_CAP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H
    h = pid_bh % H
    hk = h // GROUP

    q_base = pid_bh.to(tl.int64) * S * D
    kv_base = (b * HK + hk).to(tl.int64) * S * D

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    row_mask = offs_m < S

    q_ptrs = Q + q_base + offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    q = tl.load(q_ptrs, mask=row_mask[:, None], other=0.0).to(tl.float32)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Only visit key tiles that intersect the causal sliding window of this row block.
    lo = tl.maximum(pid_m * BLOCK_M - WINDOW + 1, 0)
    hi = tl.minimum((pid_m + 1) * BLOCK_M, S)

    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        col_mask = offs_n < S

        k_ptrs = K + kv_base + offs_n[:, None].to(tl.int64) * D + offs_d[None, :]
        k = tl.load(k_ptrs, mask=col_mask[:, None], other=0.0).to(tl.float32)

        s = tl.dot(q, tl.trans(k)) * scale

        if USE_CAP:
            # softcap * tanh(s / softcap), tanh via a clamped exp (saturates exactly)
            x = s * inv_softcap
            x = tl.minimum(tl.maximum(x, -15.0), 15.0)
            e = tl.exp(2.0 * x)
            s = softcap * ((e - 1.0) / (e + 1.0))

        mask = (
            (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] > offs_m[:, None] - WINDOW)
            & col_mask[None, :]
            & row_mask[:, None]
        )
        s = tl.where(mask, s, float("-inf"))

        # online softmax update
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v_ptrs = V + kv_base + offs_n[:, None].to(tl.int64) * D + offs_d[None, :]
        v = tl.load(v_ptrs, mask=col_mask[:, None], other=0.0).to(tl.float32)

        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]

    o_ptrs = O + q_base + offs_m[:, None].to(tl.int64) * D + offs_d[None, :]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=row_mask[:, None])


def _blocked_torch_fallback(q, k, v, window_size, softcap, block=128):
    # Tiled (non-quadratic) reference path for inputs the Triton kernel can't take.
    B, H, S, D = q.shape
    HK = k.shape[1]
    G = H // HK
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(D)
    for m0 in range(0, S, block):
        m1 = min(S, m0 + block)
        n0 = max(0, m0 - window_size + 1)
        qf = q[:, :, m0:m1].float()
        kf = k[:, :, n0:m1].float().repeat_interleave(G, dim=1)
        vf = v[:, :, n0:m1].float().repeat_interleave(G, dim=1)
        s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
        if softcap is not None and softcap > 0:
            s = softcap * torch.tanh(s / softcap)
        i = torch.arange(m0, m1, device=q.device)[:, None]
        j = torch.arange(n0, m1, device=q.device)[None, :]
        mask = (j <= i) & (j > i - window_size)
        s = s.masked_fill(~mask, float("-inf"))
        p = torch.softmax(s, dim=-1)
        out[:, :, m0:m1] = torch.matmul(p, vf).to(q.dtype)
    return out.contiguous()


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    assert q.dim() == 4 and k.dim() == 4 and v.dim() == 4
    B, H, S, D = q.shape
    Bk, HK, Sk, Dk = k.shape
    assert v.shape == k.shape
    assert Bk == B and Sk == S and Dk == D
    assert H % HK == 0
    GROUP = H // HK
    window_size = int(window_size)
    assert window_size >= 1

    use_cap = softcap is not None and float(softcap) > 0.0
    cap = float(softcap) if use_cap else 1.0

    d_pow2 = D >= 16 and (D & (D - 1)) == 0
    if (not q.is_cuda) or (not d_pow2):
        return _blocked_torch_fallback(q, k, v, window_size, cap if use_cap else None)

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)

    BLOCK_M = 64
    BLOCK_N = 64
    grid = (triton.cdiv(S, BLOCK_M), B * H)

    _gqa_sw_softcap_fwd_kernel[grid](
        q, k, v, out,
        S,
        window_size,
        1.0 / math.sqrt(D),
        cap,
        1.0 / cap,
        H=H,
        HK=HK,
        GROUP=GROUP,
        D=D,
        USE_CAP=use_cap,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=2,
    )
    return out
