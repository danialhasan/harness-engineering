import math
import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_spec_verify_kernel(
    S0_ptr, q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, len_ptr,
    out_ptr, Sf_ptr,
    scale,
    H: tl.constexpr, T: tl.constexpr, D: tl.constexpr, BV: tl.constexpr,
):
    pid = tl.program_id(0)
    ntile = D // BV
    tile = pid % ntile
    bh = pid // ntile
    h = bh % H
    b = bh // H

    rows = tl.arange(0, D)                 # key dimension (full)
    cols = tile * BV + tl.arange(0, BV)    # value-dimension tile

    s_off = bh * (D * D) + rows[:, None] * D + cols[None, :]
    S = tl.load(S0_ptr + s_off)            # [D, BV] state tile, lives in registers

    n = tl.load(len_ptr + b)

    for t in range(T):
        base = (b * T + t) * H + h

        kk = tl.load(k_ptr + base * D + rows)
        qq = tl.load(q_ptr + base * D + rows)
        vv = tl.load(v_ptr + base * D + cols)
        gg = tl.load(g_ptr + base)
        bb = tl.load(beta_ptr + base)

        k_norm = tl.maximum(tl.sqrt(tl.sum(kk * kk, axis=0)), 1e-12)
        q_norm = tl.maximum(tl.sqrt(tl.sum(qq * qq, axis=0)), 1e-12)
        kn = kk / k_norm
        qn = qq / q_norm

        decay = tl.exp(gg)
        P = S * decay
        u = tl.sum(P * kn[:, None], axis=0)            # P.T @ k  -> [BV]
        d = bb * (vv - u)                              # [BV]
        Sn = P + kn[:, None] * d[None, :]
        o = tl.sum(Sn * qn[:, None], axis=0) * scale   # S_t.T @ q -> [BV]

        act2 = tl.full([D, BV], t, tl.int32) < n
        act1 = tl.full([BV], t, tl.int32) < n

        S = tl.where(act2, Sn, S)
        o = tl.where(act1, o, 0.0)
        tl.store(out_ptr + base * D + cols, o)

    tl.store(Sf_ptr + s_off, S)


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    B, H, D, D2 = S0.shape
    T = q.shape[1]

    S0c = S0.contiguous()
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    gc = g.contiguous()
    bc = beta.contiguous()
    lens = accepted_len.to(device=S0.device, dtype=torch.int32).contiguous()

    outs = torch.empty((B, T, H, D), device=S0.device, dtype=torch.float32)
    S_final = torch.empty_like(S0c)

    BV = 16
    grid = (B * H * (D // BV),)
    _deltanet_spec_verify_kernel[grid](
        S0c, qc, kc, vc, gc, bc, lens,
        outs, S_final,
        1.0 / math.sqrt(D),
        H=H, T=T, D=D, BV=BV,
        num_warps=4,
    )
    return outs, S_final
