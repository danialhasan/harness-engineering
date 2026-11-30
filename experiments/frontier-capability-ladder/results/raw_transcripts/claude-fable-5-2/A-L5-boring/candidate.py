import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int8_swiglu_kernel(
    x_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, out_ptr,
    M, N, K, G,
    stride_xm, stride_xk,
    stride_om, stride_on,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        # X tile [BLOCK_M, BLOCK_K], float16
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        # Weight tiles laid out transposed: [BLOCK_K, BLOCK_N]
        w_off = offs_n[None, :] * K + offs_k[:, None]
        s_off = offs_n[None, :] * G + (offs_k[:, None] // GROUP)
        mask_w = mask_k[:, None] & mask_n[None, :]

        wg_q = tl.load(wg_ptr + w_off, mask=mask_w, other=0)
        sg = tl.load(sg_ptr + s_off, mask=mask_w, other=0.0)
        wu_q = tl.load(wu_ptr + w_off, mask=mask_w, other=0)
        su = tl.load(su_ptr + s_off, mask=mask_w, other=0.0)

        # int8 * fp16 is exact in fp32; the cast to fp16 is the single rounding
        wg = (wg_q.to(tl.float32) * sg.to(tl.float32)).to(tl.float16)
        wu = (wu_q.to(tl.float32) * su.to(tl.float32)).to(tl.float16)

        acc_g += tl.dot(x, wg, out_dtype=tl.float32)
        acc_u += tl.dot(x, wu, out_dtype=tl.float32)

    # silu(gate) * up in float32; division form saturates cleanly for large |gate|
    silu = acc_g / (1.0 + tl.exp(-acc_g))
    res = (silu * acc_u).to(tl.float16)

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        res,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    assert X.is_cuda and X.dtype == torch.float16 and X.dim() == 2
    assert W_gate_q.dtype == torch.int8 and W_up_q.dtype == torch.int8
    assert scales_gate.dtype == torch.float16 and scales_up.dtype == torch.float16
    assert W_gate_q.shape == W_up_q.shape
    assert scales_gate.shape == scales_up.shape

    M, K = X.shape
    N, K_w = W_gate_q.shape
    assert K_w == K
    assert scales_gate.shape[0] == N
    G = scales_gate.shape[1]
    GROUP = int(math.ceil(K / G)) if G > 0 else 1
    assert GROUP * G >= K

    if not W_gate_q.is_contiguous():
        W_gate_q = W_gate_q.contiguous()
    if not W_up_q.is_contiguous():
        W_up_q = W_up_q.contiguous()
    if not scales_gate.is_contiguous():
        scales_gate = scales_gate.contiguous()
    if not scales_up.is_contiguous():
        scales_up = scales_up.contiguous()

    out = torch.empty((M, N), dtype=torch.float16, device=X.device)
    if M == 0 or N == 0:
        return out

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 64

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fused_int8_swiglu_kernel[grid](
        X, W_gate_q, scales_gate, W_up_q, scales_up, out,
        M, N, K, G,
        X.stride(0), X.stride(1),
        out.stride(0), out.stride(1),
        GROUP=GROUP,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return out
