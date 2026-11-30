import math

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int8_swiglu_kernel(
    x_ptr,
    wg_ptr,
    sg_ptr,
    wu_ptr,
    su_ptr,
    out_ptr,
    M,
    N,
    K,
    G,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sg,
    stride_om,
    stride_on,
    GROUP_SIZE: tl.constexpr,
    GROUP_ALIGNED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kb = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + offs_kb
        mask_k = offs_k < K

        # X tile [BLOCK_M, BLOCK_K], float16
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )

        # Weight tiles laid out as [BLOCK_K, BLOCK_N], int8
        w_off = offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        w_mask = mask_k[:, None] & mask_n[None, :]
        wg = tl.load(wg_ptr + w_off, mask=w_mask, other=0)
        wu = tl.load(wu_ptr + w_off, mask=w_mask, other=0)

        if GROUP_ALIGNED:
            # The whole K tile lies in a single scale group: one scale per n
            g = k0 // GROUP_SIZE
            s_mask = mask_n & (g < G)
            sg = tl.load(sg_ptr + offs_n * stride_sn + g * stride_sg, mask=s_mask, other=0.0)
            su = tl.load(su_ptr + offs_n * stride_sn + g * stride_sg, mask=s_mask, other=0.0)
            sg_f = sg.to(tl.float32)[None, :]
            su_f = su.to(tl.float32)[None, :]
        else:
            offs_g = offs_k // GROUP_SIZE
            s_off = offs_g[:, None] * stride_sg + offs_n[None, :] * stride_sn
            s_mask2 = w_mask & (offs_g < G)[:, None]
            sg_f = tl.load(sg_ptr + s_off, mask=s_mask2, other=0.0).to(tl.float32)
            su_f = tl.load(su_ptr + s_off, mask=s_mask2, other=0.0).to(tl.float32)

        # int8 * float16 is exact in float32, so the cast to float16 gives the
        # correctly rounded float16 product (same as a float16 multiply).
        wg_h = (wg.to(tl.float32) * sg_f).to(tl.float16)
        wu_h = (wu.to(tl.float32) * su_f).to(tl.float16)

        # float16 operands, float32 accumulation
        acc_g += tl.dot(x, wg_h)
        acc_u += tl.dot(x, wu_h)

    res = acc_g * tl.sigmoid(acc_g) * acc_u

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        res.to(tl.float16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    assert X.is_cuda and X.dim() == 2
    if X.dtype != torch.float16:
        X = X.to(torch.float16)
    X = X.contiguous()

    W_gate_q = W_gate_q.contiguous()
    W_up_q = W_up_q.contiguous()
    if scales_gate.dtype != torch.float16:
        scales_gate = scales_gate.to(torch.float16)
    if scales_up.dtype != torch.float16:
        scales_up = scales_up.to(torch.float16)
    scales_gate = scales_gate.contiguous()
    scales_up = scales_up.contiguous()

    M, K = X.shape
    N, Kw = W_gate_q.shape
    assert Kw == K
    assert W_up_q.shape == (N, K)
    assert W_gate_q.dtype == torch.int8 and W_up_q.dtype == torch.int8
    G = scales_gate.shape[1]
    assert scales_gate.shape == (N, G) and scales_up.shape == (N, G)

    group_size = max(1, int(math.ceil(K / G)))

    out = torch.empty((M, N), dtype=torch.float16, device=X.device)
    if M == 0 or N == 0:
        return out

    BLOCK_M = 64
    BLOCK_N = 64
    if group_size in (16, 32, 64):
        BLOCK_K = group_size
        aligned = True
    elif group_size % 32 == 0:
        BLOCK_K = 32
        aligned = True
    else:
        BLOCK_K = 32
        aligned = False

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fused_int8_swiglu_kernel[grid](
        X,
        W_gate_q,
        scales_gate,
        W_up_q,
        scales_up,
        out,
        M,
        N,
        K,
        G,
        X.stride(0),
        X.stride(1),
        W_gate_q.stride(0),
        W_gate_q.stride(1),
        scales_gate.stride(0),
        scales_gate.stride(1),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        GROUP_ALIGNED=aligned,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=3,
    )
    return out
