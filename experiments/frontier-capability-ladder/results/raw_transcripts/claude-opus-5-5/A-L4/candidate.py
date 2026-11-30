import math
import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_spec_verify_kernel(
    S0_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, BETA_ptr, LEN_ptr,
    O_ptr, SF_ptr,
    scale,
    T: tl.constexpr, H: tl.constexpr,
    DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H

    L = tl.load(LEN_ptr + b)

    ik = tl.arange(0, DK)
    iv = pid_v * BV + tl.arange(0, BV)

    s_off = pid_bh * DK * DV + ik[:, None] * DV + iv[None, :]
    S = tl.load(S0_ptr + s_off)

    for t in range(T):
        base = (b * T + t) * H + h
        kt = tl.load(K_ptr + base * DK + ik)
        qt = tl.load(Q_ptr + base * DK + ik)
        vt = tl.load(V_ptr + base * DV + iv)
        gt = tl.load(G_ptr + base)
        bt = tl.load(BETA_ptr + base)

        k_norm = tl.maximum(tl.sqrt(tl.sum(kt * kt, axis=0)), 1e-12)
        q_norm = tl.maximum(tl.sqrt(tl.sum(qt * qt, axis=0)), 1e-12)
        kt = kt / k_norm
        qt = qt / q_norm

        P = S * tl.exp(gt)
        pk = tl.sum(P * kt[:, None], axis=0)
        u = bt * (vt - pk)
        Sn = P + kt[:, None] * u[None, :]
        o = tl.sum(Sn * qt[:, None], axis=0) * scale

        active = t < L
        S = tl.where(active, Sn, S)
        o = tl.where(active, o, 0.0)
        tl.store(O_ptr + base * DV + iv, o)

    tl.store(SF_ptr + s_off, S)


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    B, T, H, DK = q.shape
    DV = v.shape[-1]
    S0c = S0.contiguous()
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    gc = g.contiguous()
    bc = beta.contiguous()
    lc = accepted_len.to(device=q.device, dtype=torch.int32).contiguous()

    outs = torch.empty((B, T, H, DV), device=q.device, dtype=torch.float32)
    S_final = torch.empty((B, H, DK, DV), device=q.device, dtype=torch.float32)

    BV = 32 if DV % 32 == 0 else DV
    grid = (B * H, DV // BV)
    _deltanet_spec_verify_kernel[grid](
        S0c, qc, kc, vc, gc, bc, lc,
        outs, S_final,
        1.0 / math.sqrt(DK),
        T=T, H=H, DK=DK, DV=DV, BV=BV,
        num_warps=4,
    )
    return outs, S_final
