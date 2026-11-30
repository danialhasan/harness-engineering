import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _fused_int8_swiglu_kernel(
    x_ptr, wg_ptr, sg_ptr, wu_ptr, su_ptr, out_ptr,
    M, N, K, G,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_sn, stride_sg,
    stride_om, stride_on,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        k_mask = kk < K

        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + kk[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        )

        w_mask = k_mask[:, None] & n_mask[None, :]
        w_off = offs_n[None, :] * stride_wn + kk[:, None] * stride_wk
        grp = kk // GROUP
        s_off = offs_n[None, :] * stride_sn + grp[:, None] * stride_sg

        wg = tl.load(wg_ptr + w_off, mask=w_mask, other=0)
        sg = tl.load(sg_ptr + s_off, mask=w_mask, other=0.0)
        wg_h = (wg.to(tl.float32) * sg.to(tl.float32)).to(tl.float16)
        acc_g = tl.dot(x, wg_h, acc_g, out_dtype=tl.float32)

        wu = tl.load(wu_ptr + w_off, mask=w_mask, other=0)
        su = tl.load(su_ptr + s_off, mask=w_mask, other=0.0)
        wu_h = (wu.to(tl.float32) * su.to(tl.float32)).to(tl.float16)
        acc_u = tl.dot(x, wu_h, acc_u, out_dtype=tl.float32)

    # silu in float32; for very negative gates exp(-g) -> inf, giving -0 (correct limit)
    act = acc_g / (1.0 + tl.exp(-acc_g))
    res = act * acc_u

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        res.to(tl.float16),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    assert X.is_cuda and X.dtype == torch.float16 and X.dim() == 2
    assert W_gate_q.dtype == torch.int8 and W_up_q.dtype == torch.int8
    assert W_gate_q.shape == W_up_q.shape
    assert scales_gate.shape == scales_up.shape
    M, K = X.shape
    N, Kw = W_gate_q.shape
    assert Kw == K
    G = scales_gate.shape[1]
    group = K // G
    assert group * G == K

    if W_gate_q.stride() != W_up_q.stride():
        W_gate_q = W_gate_q.contiguous()
        W_up_q = W_up_q.contiguous()
    if scales_gate.stride() != scales_up.stride():
        scales_gate = scales_gate.contiguous()
        scales_up = scales_up.contiguous()

    out = torch.empty((M, N), device=X.device, dtype=torch.float16)
    if M == 0 or N == 0:
        return out

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))
    _fused_int8_swiglu_kernel[grid](
        X, W_gate_q, scales_gate, W_up_q, scales_up, out,
        M, N, K, G,
        X.stride(0), X.stride(1),
        W_gate_q.stride(0), W_gate_q.stride(1),
        scales_gate.stride(0), scales_gate.stride(1),
        out.stride(0), out.stride(1),
        GROUP=group,
    )
    return out
