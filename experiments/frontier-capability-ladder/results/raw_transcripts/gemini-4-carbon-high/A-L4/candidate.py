import math
import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_spec_verify_kernel(
    S0_ptr,
    Q_ptr,
    K_ptr,
    V_ptr,
    G_ptr,
    Beta_ptr,
    AccLen_ptr,
    Outs_ptr,
    SFinal_ptr,
    T_steps,
    H,
    D,
    stride_sb,
    stride_sh,
    stride_sk,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_gb,
    stride_gt,
    stride_ob,
    stride_ot,
    stride_oh,
    inv_sqrt_d,
    EXACT_KV: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_k = offs_k < D
    mask_v = offs_v < D

    s_offset = b * stride_sb + h * stride_sh + offs_k[:, None] * stride_sk + offs_v[None, :]
    if EXACT_KV:
        S = tl.load(S0_ptr + s_offset).to(tl.float32)
    else:
        S = tl.load(S0_ptr + s_offset, mask=mask_k[:, None] & mask_v[None, :], other=0.0).to(tl.float32)

    raw_acc = tl.load(AccLen_ptr + b)
    acc_len = tl.minimum(tl.maximum(raw_acc, 0), T_steps)

    q_bh_base = Q_ptr + b * stride_qb + h * stride_qh
    k_bh_base = K_ptr + b * stride_qb + h * stride_qh
    v_bh_base = V_ptr + b * stride_qb + h * stride_qh
    g_bh_base = G_ptr + b * stride_gb + h
    beta_bh_base = Beta_ptr + b * stride_gb + h
    out_bh_base = Outs_ptr + b * stride_ob + h * stride_oh

    for t in range(0, acc_len):
        t_i64 = t.to(tl.int64)
        if EXACT_KV:
            q_raw = tl.load(q_bh_base + t_i64 * stride_qt + offs_k).to(tl.float32)
            k_raw = tl.load(k_bh_base + t_i64 * stride_qt + offs_k).to(tl.float32)
            v_t = tl.load(v_bh_base + t_i64 * stride_qt + offs_v).to(tl.float32)
        else:
            q_raw = tl.load(q_bh_base + t_i64 * stride_qt + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            k_raw = tl.load(k_bh_base + t_i64 * stride_qt + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            v_t = tl.load(v_bh_base + t_i64 * stride_qt + offs_v, mask=mask_v, other=0.0).to(tl.float32)

        q_norm = tl.maximum(tl.sqrt(tl.sum(q_raw * q_raw, axis=0)), 1.0e-12)
        k_norm = tl.maximum(tl.sqrt(tl.sum(k_raw * k_raw, axis=0)), 1.0e-12)
        q_t = q_raw / q_norm
        k_t = k_raw / k_norm

        g_t = tl.load(g_bh_base + t_i64 * stride_gt).to(tl.float32)
        beta_t = tl.load(beta_bh_base + t_i64 * stride_gt).to(tl.float32)

        decay = tl.exp(g_t)
        P = S * decay
        pk = tl.sum(P * k_t[:, None], axis=0)
        u_t = beta_t * (v_t - pk)
        S = P + k_t[:, None] * u_t[None, :]
        o_t = tl.sum(S * q_t[:, None], axis=0) * inv_sqrt_d

        if EXACT_KV:
            tl.store(out_bh_base + t_i64 * stride_ot + offs_v, o_t)
        else:
            tl.store(out_bh_base + t_i64 * stride_ot + offs_v, o_t, mask=mask_v)

    zero_out = tl.zeros((BLOCK_V,), dtype=tl.float32)
    for t in range(acc_len, T_steps):
        t_i64 = t.to(tl.int64)
        if EXACT_KV:
            tl.store(out_bh_base + t_i64 * stride_ot + offs_v, zero_out)
        else:
            tl.store(out_bh_base + t_i64 * stride_ot + offs_v, zero_out, mask=mask_v)

    if EXACT_KV:
        tl.store(SFinal_ptr + s_offset, S)
    else:
        tl.store(SFinal_ptr + s_offset, S, mask=mask_k[:, None] & mask_v[None, :])


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    B, T_steps, H, D = q.shape
    if B == 0:
        return torch.empty_like(q), S0.clone()

    outs = torch.empty_like(q)
    S_final = torch.empty_like(S0)

    block_k = max(16, triton.next_power_of_2(D))
    block_v = min(16, block_k)
    exact_kv = (D == block_k) and (D % block_v == 0)
    inv_sqrt_d = 1.0 / math.sqrt(D)

    grid = (B * H, triton.cdiv(D, block_v))
    with torch.cuda.device(S0.device):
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
            T_steps,
            H,
            D,
            S0.stride(0),
            S0.stride(1),
            S0.stride(2),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            g.stride(0),
            g.stride(1),
            outs.stride(0),
            outs.stride(1),
            outs.stride(2),
            inv_sqrt_d,
            EXACT_KV=exact_kv,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            num_warps=4,
        )

    return outs, S_final
