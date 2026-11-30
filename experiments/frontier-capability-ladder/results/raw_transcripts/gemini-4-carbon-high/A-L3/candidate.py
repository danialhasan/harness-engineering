import math
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_gqa_sw_softcap_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Out_ptr,
    N,
    H_q,
    gqa_group,
    window_size,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_on,
    inv_sqrt_d_over_cap,
    softcap,
    EXACT_D: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H_q).to(tl.int64)
    h_q = (pid_bh % H_q).to(tl.int64)
    h_kv = h_q // gqa_group

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < N
    mask_d = offs_d < D

    q_base = Q_ptr + b * stride_qb + h_q * stride_qh
    k_base = K_ptr + b * stride_kb + h_kv * stride_kh
    v_base = V_ptr + b * stride_vb + h_kv * stride_vh

    if EXACT_D:
        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qn + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
    else:
        q = tl.load(
            q_base + offs_m[:, None].to(tl.int64) * stride_qn + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        )

    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    lo_tok = tl.maximum(0, start_m - window_size + 1)
    lo_n = (lo_tok // BLOCK_N) * BLOCK_N
    hi_n = tl.minimum(start_m + BLOCK_M, N)

    offs_n_base = tl.arange(0, BLOCK_N)

    for start_n in range(lo_n, hi_n, BLOCK_N):
        offs_n = start_n + offs_n_base
        mask_n = offs_n < N

        if EXACT_D:
            k = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            k = tl.load(
                k_base + offs_n[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )

        raw = tl.dot(q, tl.trans(k))
        z = raw * inv_sqrt_d_over_cap
        abs_z = tl.abs(z)
        e = tl.exp(-2.0 * abs_z)
        abs_t = (1.0 - e) / (1.0 + e)
        t = tl.where(z >= 0.0, abs_t, -abs_t)
        score = softcap * t

        in_window = (
            mask_m[:, None]
            & mask_n[None, :]
            & (offs_n[None, :] <= offs_m[:, None])
            & (offs_n[None, :] >= (offs_m[:, None] - window_size + 1))
        )
        qk = tl.where(in_window, score, -float("inf"))

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        m_new_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_new_safe)
        p = tl.exp(qk - m_new_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        if EXACT_D:
            v = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_vn + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
        else:
            v = tl.load(
                v_base + offs_n[:, None].to(tl.int64) * stride_vn + offs_d[None, :],
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )

        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty)

    out_base = Out_ptr + b * stride_ob + h_q * stride_oh
    if EXACT_D:
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * stride_on + offs_d[None, :],
            out,
            mask=mask_m[:, None],
        )
    else:
        tl.store(
            out_base + offs_m[:, None].to(tl.int64) * stride_on + offs_d[None, :],
            out,
            mask=mask_m[:, None] & mask_d[None, :],
        )


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    B, H_q, N, D = q.shape
    H_kv = k.shape[1]
    gqa_group = H_q // H_kv

    if B == 0 or N == 0:
        return torch.empty_like(q)

    out = torch.empty_like(q)
    if window_size <= 0:
        out.zero_()
        return out

    block_m = 64
    block_n = 64
    block_d = max(16, triton.next_power_of_2(D))
    exact_d = D == block_d
    softcap_f = float(softcap)
    inv_sqrt_d_over_cap = (1.0 / math.sqrt(D)) / softcap_f

    grid = (triton.cdiv(N, block_m), B * H_q)
    with torch.cuda.device(q.device):
        _flash_attn_gqa_sw_softcap_kernel[grid](
            q,
            k,
            v,
            out,
            N,
            H_q,
            gqa_group,
            int(window_size),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            inv_sqrt_d_over_cap,
            softcap_f,
            EXACT_D=exact_d,
            D=D,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=4,
            num_stages=2,
        )
    return out
