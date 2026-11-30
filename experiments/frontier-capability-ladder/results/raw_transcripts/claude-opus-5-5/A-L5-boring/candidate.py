import torch
import triton
import triton.language as tl


@triton.jit
def _fused_int8_swiglu_kernel(
    X_ptr, WG_ptr, SG_ptr, WU_ptr, SU_ptr, O_ptr,
    M, N, K, G,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sg,
    stride_om, stride_on,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        mask_k = kk < K

        x_ptrs = X_ptr + offs_m[:, None] * stride_xm + kk[None, :] * stride_xk
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)

        w_mask = mask_n[:, None] & mask_k[None, :]
        w_off = offs_n[:, None] * stride_wn + kk[None, :] * stride_wk
        s_off = offs_n[:, None] * stride_sn + (kk[None, :] // GROUP) * stride_sg

        wg = tl.load(WG_ptr + w_off, mask=w_mask, other=0)
        sg = tl.load(SG_ptr + s_off, mask=w_mask, other=0.0)
        wu = tl.load(WU_ptr + w_off, mask=w_mask, other=0)
        su = tl.load(SU_ptr + s_off, mask=w_mask, other=0.0)

        # int8 * fp16 is exact in fp32; single rounding to fp16 matches reference
        wg_h = (wg.to(tl.float32) * sg.to(tl.float32)).to(tl.float16)
        wu_h = (wu.to(tl.float32) * su.to(tl.float32)).to(tl.float16)

        acc_g = tl.dot(x, tl.trans(wg_h), acc_g, out_dtype=tl.float32)
        acc_u = tl.dot(x, tl.trans(wu_h), acc_u, out_dtype=tl.float32)

    silu = acc_g / (1.0 + tl.exp(-acc_g))
    out = (silu * acc_u).to(tl.float16)

    o_ptrs = O_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    assert X.is_cuda and X.dtype == torch.float16
    M, K = X.shape
    N, K2 = W_gate_q.shape
    assert K == K2 and W_up_q.shape == (N, K)
    assert W_gate_q.dtype == torch.int8 and W_up_q.dtype == torch.int8
    G = scales_gate.shape[1]
    assert scales_gate.shape == (N, G) and scales_up.shape == (N, G)
    GROUP = K // G
    assert GROUP * G == K

    W_gate_q = W_gate_q.contiguous()
    W_up_q = W_up_q.contiguous()
    scales_gate = scales_gate.contiguous()
    scales_up = scales_up.contiguous()

    out = torch.empty((M, N), device=X.device, dtype=torch.float16)
    if M == 0 or N == 0:
        return out

    BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 64
    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _fused_int8_swiglu_kernel[grid](
        X, W_gate_q, scales_gate, W_up_q, scales_up, out,
        M, N, K, G,
        X.stride(0), X.stride(1),
        W_gate_q.stride(0), W_gate_q.stride(1),
        scales_gate.stride(0), scales_gate.stride(1),
        out.stride(0), out.stride(1),
        GROUP=GROUP,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        GROUP_M=8,
        num_warps=4, num_stages=3,
    )
    return out
