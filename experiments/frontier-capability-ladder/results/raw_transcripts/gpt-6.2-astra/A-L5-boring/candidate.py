import torch
import triton
import triton.language as tl


@triton.jit
def _int8_swiglu_kernel(
    X, WG, SG, WU, SU, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    XM: tl.constexpr, XK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    lanes = tl.arange(0, 32)

    x_ptr = X + rows[:, None] * XM + lanes[None, :] * XK
    w_offset = cols[:, None] * K + lanes[None, :]
    s_offset = cols * (K // 32)

    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)

    for group in range(K // 32):
        x = tl.load(x_ptr + group * 32 * XK, rows[:, None] < M, other=0)
        qg = tl.load(WG + w_offset + group * 32)
        qu = tl.load(WU + w_offset + group * 32)
        sg = tl.load(SG + s_offset + group).to(tl.float32)
        su = tl.load(SU + s_offset + group).to(tl.float32)

        wg = (qg.to(tl.float32) * sg[:, None]).to(tl.float16)
        wu = (qu.to(tl.float32) * su[:, None]).to(tl.float16)
        gate += tl.dot(x, tl.trans(wg), out_dtype=tl.float32)
        up += tl.dot(x, tl.trans(wu), out_dtype=tl.float32)

    e = tl.exp(-tl.abs(gate))
    sigmoid = tl.where(gate >= 0, 1.0, e) / (1.0 + e)
    result = (gate * sigmoid) * up
    tl.store(Y + rows[:, None] * N + cols[None, :], result.to(tl.float16),
             mask=rows[:, None] < M)


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    m, k = X.shape
    n = W_gate_q.shape[0]
    y = torch.empty((m, n), device=X.device, dtype=torch.float16)
    bm, bn = 32, 64
    with torch.cuda.device(X.device):
        _int8_swiglu_kernel[(triton.cdiv(m, bm), n // bn)](
            X, W_gate_q, scales_gate, W_up_q, scales_up, y,
            m, n, k, X.stride(0), X.stride(1), bm, bn,
            num_warps=4, enable_fp_fusion=False,
        )
    return y
