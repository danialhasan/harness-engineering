import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int8_swiglu_kernel(
    X,
    W_GATE,
    S_GATE,
    W_UP,
    S_UP,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    group_k = tl.arange(0, 32)

    x_offsets = rows[:, None] * K + group_k[None, :]
    w_offsets = cols[:, None] * K + group_k[None, :]
    scale_offsets = cols * (K // 32)

    gate = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    up = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)

    for group in range(K // 32):
        x = tl.load(X + x_offsets + group * 32, rows[:, None] < M, 0)

        gate_q = tl.load(W_GATE + w_offsets + group * 32)
        gate_scale = tl.load(S_GATE + scale_offsets + group).to(tl.float32)
        gate_w = (gate_q.to(tl.float32) * gate_scale[:, None]).to(tl.float16)
        gate = tl.dot(x, tl.trans(gate_w), gate)

        up_q = tl.load(W_UP + w_offsets + group * 32)
        up_scale = tl.load(S_UP + scale_offsets + group).to(tl.float32)
        up_w = (up_q.to(tl.float32) * up_scale[:, None]).to(tl.float16)
        up = tl.dot(x, tl.trans(up_w), up)

    exp_term = tl.exp(-tl.abs(gate))
    sigmoid = tl.where(gate < 0.0, exp_term, 1.0) / (1.0 + exp_term)
    result = (gate * sigmoid) * up

    y_offsets = rows[:, None] * N + cols[None, :]
    tl.store(Y + y_offsets, result.to(tl.float16), rows[:, None] < M)


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    m, k = X.shape
    n = W_gate_q.shape[0]
    output = torch.empty((m, n), device=X.device, dtype=torch.float16)

    with torch.cuda.device(X.device):
        _fused_int8_swiglu_kernel[(triton.cdiv(m, 32), n // 64)](
            X,
            W_gate_q,
            scales_gate,
            W_up_q,
            scales_up,
            output,
            m,
            n,
            k,
            BLOCK_M=32,
            BLOCK_N=64,
            num_warps=4,
            num_stages=3,
        )

    return output
