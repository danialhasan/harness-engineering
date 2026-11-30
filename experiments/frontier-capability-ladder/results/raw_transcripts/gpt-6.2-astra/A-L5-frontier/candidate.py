import torch
import triton
import triton.language as tl


@triton.jit
def _int8_swiglu_kernel(
    X, WG, SG, WU, SU, Y,
    SXM: tl.constexpr, SXK: tl.constexpr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, 32)

    xp = X + m[:, None] * SXM + k[None, :] * SXK
    wi = n[:, None] * K + k[None, :]
    si = n * (K // 32)

    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)

    for group in range(K // 32):
        x = tl.load(xp + group * 32 * SXK, mask=m[:, None] < M, other=0.0)
        sg = tl.load(SG + si + group).to(tl.float32)
        su = tl.load(SU + si + group).to(tl.float32)
        wg = tl.load(WG + wi + group * 32).to(tl.float32)
        wu = tl.load(WU + wi + group * 32).to(tl.float32)
        wg = (wg * sg[:, None]).to(tl.float16)
        wu = (wu * su[:, None]).to(tl.float16)

        gate += tl.dot(x, tl.trans(wg), out_dtype=tl.float32)
        up += tl.dot(x, tl.trans(wu), out_dtype=tl.float32)

    e = tl.exp(-tl.abs(gate))
    sigmoid = tl.where(gate >= 0.0, 1.0, e) / (1.0 + e)
    y = (gate * sigmoid * up).to(tl.float16)
    tl.store(Y + m[:, None] * N + n[None, :], y, mask=m[:, None] < M)


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    m, k = X.shape
    n = W_gate_q.shape[0]
    y = torch.empty((m, n), device=X.device, dtype=torch.float16)
    bm, bn = 32, 64
    with torch.cuda.device(X.device):
        _int8_swiglu_kernel[(triton.cdiv(m, bm), n // bn)](
            X, W_gate_q, scales_gate, W_up_q, scales_up, y,
            X.stride(0), X.stride(1), m, n, k, bm, bn,
            num_warps=4, enable_fp_fusion=False,
        )
    return y
