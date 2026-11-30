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
    X_STRIDE_M: tl.constexpr,
    X_STRIDE_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    GROUP_K: tl.constexpr = 32
    NUM_GROUPS: tl.constexpr = K // GROUP_K

    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, GROUP_K)

    x_offsets = rows[:, None] * X_STRIDE_M + lanes[None, :] * X_STRIDE_K
    w_offsets = cols[None, :] * K + lanes[:, None]
    s_offsets = cols * NUM_GROUPS

    gate = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    up = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)

    for group in range(NUM_GROUPS):
        x = tl.load(
            X + x_offsets + group * GROUP_K * X_STRIDE_K,
            mask=rows[:, None] < M,
            other=0,
        )
        weight_offset = w_offsets + group * GROUP_K
        gate_q = tl.load(W_GATE + weight_offset).to(tl.float32)
        up_q = tl.load(W_UP + weight_offset).to(tl.float32)
        gate_scale = tl.load(S_GATE + s_offsets + group).to(tl.float32)
        up_scale = tl.load(S_UP + s_offsets + group).to(tl.float32)

        gate_w = (gate_q * gate_scale[None, :]).to(tl.float16)
        up_w = (up_q * up_scale[None, :]).to(tl.float16)
        gate = tl.dot(x, gate_w, acc=gate)
        up = tl.dot(x, up_w, acc=up)

    silu = tl.div_rn(gate, 1.0 + tl.exp(-gate))
    result = (silu * up).to(tl.float16)
    tl.store(Y + rows[:, None] * N + cols[None, :], result, rows[:, None] < M)


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    m, k = X.shape
    n = W_gate_q.shape[0]
    output = torch.empty((m, n), device=X.device, dtype=torch.float16)
    block_m = 32
    block_n = 32
    with torch.cuda.device(X.device):
        _fused_int8_swiglu_kernel[(triton.cdiv(m, block_m), n // block_n)](
            X,
            W_gate_q,
            scales_gate,
            W_up_q,
            scales_up,
            output,
            m,
            n,
            k,
            X.stride(0),
            X.stride(1),
            block_m,
            block_n,
            num_warps=4,
            num_stages=3,
        )
    return output
