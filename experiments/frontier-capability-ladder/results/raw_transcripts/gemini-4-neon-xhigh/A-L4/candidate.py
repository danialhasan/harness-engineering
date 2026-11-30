import math
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_V": 16}, num_warps=2, num_stages=1),
        triton.Config({"BLOCK_V": 16}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 32}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 64}, num_warps=4, num_stages=1),
    ],
    key=["T", "H", "D"],
)
@triton.jit
def _deltanet_spec_verify_kernel(
    s0_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    acc_len_ptr,
    outs_ptr,
    s_final_ptr,
    T,
    H,
    D,
    stride_s0b,
    stride_s0h,
    stride_s0k,
    stride_s0v,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_qd,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_gb,
    stride_gt,
    stride_gh,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_ob,
    stride_ot,
    stride_oh,
    stride_od,
    stride_sfb,
    stride_sfh,
    stride_sfk,
    stride_sfv,
    inv_sqrt_d,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)

    offs_k = tl.arange(0, BLOCK_K)
    k_mask = offs_k < D
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < D

    s0_ptrs = (
        s0_ptr
        + b64 * stride_s0b
        + h64 * stride_s0h
        + offs_k[:, None].to(tl.int64) * stride_s0k
        + offs_v[None, :].to(tl.int64) * stride_s0v
    )
    S = tl.load(s0_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)

    acc_len = tl.load(acc_len_ptr + b64).to(tl.int32)
    acc_len = tl.where(acc_len < 0, 0, tl.where(acc_len > T, T, acc_len))

    q_base = q_ptr + b64 * stride_qb + h64 * stride_qh + offs_k.to(tl.int64) * stride_qd
    k_base = k_ptr + b64 * stride_kb + h64 * stride_kh + offs_k.to(tl.int64) * stride_kd
    v_base = v_ptr + b64 * stride_vb + h64 * stride_vh + offs_v.to(tl.int64) * stride_vd
    g_base = g_ptr + b64 * stride_gb + h64 * stride_gh
    beta_base = beta_ptr + b64 * stride_bb + h64 * stride_bh
    o_base = outs_ptr + b64 * stride_ob + h64 * stride_oh + offs_v.to(tl.int64) * stride_od

    for t in range(0, acc_len):
        t64 = t.to(tl.int64)
        q_t = tl.load(q_base + t64 * stride_qt, mask=k_mask, other=0.0).to(tl.float32)
        k_t = tl.load(k_base + t64 * stride_kt, mask=k_mask, other=0.0).to(tl.float32)
        v_t = tl.load(v_base + t64 * stride_vt, mask=v_mask, other=0.0).to(tl.float32)
        g_t = tl.load(g_base + t64 * stride_gt).to(tl.float32)
        beta_t = tl.load(beta_base + t64 * stride_bt).to(tl.float32)

        q_norm = tl.maximum(tl.sqrt(tl.sum(q_t * q_t, axis=0)), 1e-12)
        q_t = q_t / q_norm
        k_norm = tl.maximum(tl.sqrt(tl.sum(k_t * k_t, axis=0)), 1e-12)
        k_t = k_t / k_norm

        decay = tl.exp(g_t)
        P = S * decay
        pred_v = tl.sum(P * k_t[:, None], axis=0)
        delta_v = beta_t * (v_t - pred_v)
        S = P + k_t[:, None] * delta_v[None, :]

        o_t = tl.sum(S * q_t[:, None], axis=0) * inv_sqrt_d
        tl.store(o_base + t64 * stride_ot, o_t, mask=v_mask)

    zeros_v = tl.zeros([BLOCK_V], dtype=tl.float32)
    for t in range(acc_len, T):
        t64 = t.to(tl.int64)
        tl.store(o_base + t64 * stride_ot, zeros_v, mask=v_mask)

    sf_ptrs = (
        s_final_ptr
        + b64 * stride_sfb
        + h64 * stride_sfh
        + offs_k[:, None].to(tl.int64) * stride_sfk
        + offs_v[None, :].to(tl.int64) * stride_sfv
    )
    tl.store(sf_ptrs, S, mask=k_mask[:, None] & v_mask[None, :])


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    assert S0.is_cuda and q.is_cuda and k.is_cuda and v.is_cuda and g.is_cuda and beta.is_cuda and accepted_len.is_cuda
    assert S0.dtype == torch.float32 and q.dtype == torch.float32 and k.dtype == torch.float32
    assert v.dtype == torch.float32 and g.dtype == torch.float32 and beta.dtype == torch.float32

    B, T, H, D = q.shape
    outs = torch.empty((B, T, H, D), device=q.device, dtype=torch.float32)
    S_final = torch.empty((B, H, D, D), device=S0.device, dtype=torch.float32)
    if B == 0:
        return outs, S_final

    block_k = triton.next_power_of_2(D)
    inv_sqrt_d = 1.0 / math.sqrt(D)
    grid = lambda meta: (B * H, triton.cdiv(D, meta["BLOCK_V"]))

    _deltanet_spec_verify_kernel[grid](
        S0,
        q,
        k,
        v,
        g,
        beta,
        accepted_len,
        outs,
        S_final,
        T,
        H,
        D,
        S0.stride(0),
        S0.stride(1),
        S0.stride(2),
        S0.stride(3),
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
        g.stride(0),
        g.stride(1),
        g.stride(2),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        outs.stride(0),
        outs.stride(1),
        outs.stride(2),
        outs.stride(3),
        S_final.stride(0),
        S_final.stride(1),
        S_final.stride(2),
        S_final.stride(3),
        inv_sqrt_d,
        BLOCK_K=block_k,
    )
    return outs, S_final
