import math
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    ],
    key=["S", "HEAD_DIM"],
)
@triton.jit
def _flash_attn_gqa_sw_softcap_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    S,
    H_Q,
    G,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_os,
    stride_od,
    sm_scale,
    window_size,
    softcap,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H_Q
    hq = pid_bh % H_Q
    hkv = hq // G

    b64 = b.to(tl.int64)
    hq64 = hq.to(tl.int64)
    hkv64 = hkv.to(tl.int64)

    start_m = pid_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    m_mask = offs_m < S
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM

    q_ptrs = (
        q_ptr
        + b64 * stride_qb
        + hq64 * stride_qh
        + offs_m[:, None].to(tl.int64) * stride_qs
        + offs_d[None, :].to(tl.int64) * stride_qd
    )
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

    k_base = k_ptr + b64 * stride_kb + hkv64 * stride_kh + offs_d[None, :].to(tl.int64) * stride_kd
    v_base = v_ptr + b64 * stride_vb + hkv64 * stride_vh + offs_d[None, :].to(tl.int64) * stride_vd

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    raw_min_k = start_m - window_size + 1
    min_k = tl.where(raw_min_k > 0, raw_min_k, 0)
    lo_n = (min_k // BLOCK_N) * BLOCK_N
    hi_n = tl.where(start_m + BLOCK_M < S, start_m + BLOCK_M, S)

    offs_n_base = tl.arange(0, BLOCK_N)
    inv_softcap = 1.0 / softcap
    pre_scale = sm_scale * inv_softcap
    log2e = 1.4426950408889634

    for start_n in range(lo_n, hi_n, BLOCK_N):
        offs_n = start_n + offs_n_base
        n_mask = offs_n < S
        kv_mask = n_mask[:, None] & d_mask[None, :]

        k = tl.load(k_base + offs_n[:, None].to(tl.int64) * stride_ks, mask=kv_mask, other=0.0)
        qk = tl.dot(q, tl.trans(k))

        # Apply softcap * tanh(qk * sm_scale / softcap) before masking.
        # tanh(z) = 2 * sigmoid(2 * z) - 1 is exact and finite for extreme z.
        z = qk * pre_scale
        qk = softcap * (2.0 * tl.sigmoid(2.0 * z) - 1.0)

        win_lo = offs_m[:, None] - window_size + 1
        valid_mask = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= win_lo) & n_mask[None, :]
        qk = tl.where(valid_mask, qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2((qk - m_safe[:, None]) * log2e)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2((m_i - m_safe) * log2e))

        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_base + offs_n[:, None].to(tl.int64) * stride_vs, mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    out = (acc / l_i[:, None]).to(tl.float16)
    o_ptrs = (
        out_ptr
        + b64 * stride_ob
        + hq64 * stride_oh
        + offs_m[:, None].to(tl.int64) * stride_os
        + offs_d[None, :].to(tl.int64) * stride_od
    )
    tl.store(o_ptrs, out, mask=m_mask[:, None] & d_mask[None, :])


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.dtype == torch.float16 and k.dtype == torch.float16 and v.dtype == torch.float16
    assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
    B, H_q, S, D = q.shape
    _, H_kv, S_k, D_k = k.shape
    assert S == S_k and D == D_k and H_q % H_kv == 0
    assert window_size >= 1 and softcap > 0.0

    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()
    if not v.is_contiguous():
        v = v.contiguous()

    out = torch.empty((B, H_q, S, D), device=q.device, dtype=torch.float16)
    if B == 0 or S == 0:
        return out

    G = H_q // H_kv
    sm_scale = 1.0 / math.sqrt(D)
    block_d = max(16, triton.next_power_of_2(D))
    grid = lambda meta: (triton.cdiv(S, meta["BLOCK_M"]), B * H_q)

    _flash_attn_gqa_sw_softcap_kernel[grid](
        q,
        k,
        v,
        out,
        S,
        H_q,
        G,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        sm_scale,
        int(window_size),
        float(softcap),
        HEAD_DIM=D,
        BLOCK_D=block_d,
    )
    return out
