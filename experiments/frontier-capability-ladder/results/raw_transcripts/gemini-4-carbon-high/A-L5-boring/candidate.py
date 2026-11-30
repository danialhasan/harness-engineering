import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
    ],
    key=["M_key", "N", "K"],
)
@triton.jit
def _fused_int8_swiglu_kernel(
    X_ptr,
    WG_ptr,
    SG_ptr,
    WU_ptr,
    SU_ptr,
    Out_ptr,
    M,
    N,
    K,
    M_key,
    stride_xm,
    stride_wgn,
    stride_sgn,
    stride_wun,
    stride_sun,
    stride_om,
    GROUP_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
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

    x_base = X_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    wg_base = WG_ptr + offs_n[:, None].to(tl.int64) * stride_wgn
    wu_base = WU_ptr + offs_n[:, None].to(tl.int64) * stride_wun
    sg_base = SG_ptr + offs_n[:, None].to(tl.int64) * stride_sgn
    su_base = SU_ptr + offs_n[:, None].to(tl.int64) * stride_sun

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_idxs = k * BLOCK_K + offs_k
        g_idxs = k_idxs // GROUP_SIZE

        if EVEN_K:
            a = tl.load(x_base + k_idxs[None, :], mask=mask_m[:, None], other=0.0)
            qg = tl.load(wg_base + k_idxs[None, :], mask=mask_n[:, None], other=0)
            qu = tl.load(wu_base + k_idxs[None, :], mask=mask_n[:, None], other=0)
            sg = tl.load(sg_base + g_idxs[None, :], mask=mask_n[:, None], other=0.0)
            su = tl.load(su_base + g_idxs[None, :], mask=mask_n[:, None], other=0.0)
        else:
            mask_k = k_idxs < K
            a = tl.load(x_base + k_idxs[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            qg = tl.load(wg_base + k_idxs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
            qu = tl.load(wu_base + k_idxs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0)
            sg = tl.load(sg_base + g_idxs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            su = tl.load(su_base + g_idxs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)

        # Exact float16(int8_weight * scale) rounding before float32-accumulated dot product
        wg = (qg.to(tl.float32) * sg.to(tl.float32)).to(tl.float16)
        wu = (qu.to(tl.float32) * su.to(tl.float32)).to(tl.float16)

        acc_gate = tl.dot(a, tl.trans(wg), acc_gate)
        acc_up = tl.dot(a, tl.trans(wu), acc_up)

    gate_silu = acc_gate * tl.sigmoid(acc_gate)
    out = (gate_silu * acc_up).to(tl.float16)

    out_ptrs = Out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :]
    tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


def fused_int8_swiglu(X, W_gate_q, scales_gate, W_up_q, scales_up):
    M, K = X.shape
    N = W_gate_q.shape[0]
    if M == 0 or N == 0:
        return torch.empty((M, N), device=X.device, dtype=torch.float16)

    x_c = X if X.is_contiguous() else X.contiguous()
    group_size = K // scales_gate.shape[1]
    out = torch.empty((M, N), device=X.device, dtype=torch.float16)

    m_key = triton.next_power_of_2(min(max(M, 16), 8192))
    even_k = (K % 64) == 0

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
    )
    with torch.cuda.device(X.device):
        _fused_int8_swiglu_kernel[grid](
            x_c,
            W_gate_q,
            scales_gate,
            W_up_q,
            scales_up,
            out,
            M,
            N,
            K,
            m_key,
            x_c.stride(0),
            W_gate_q.stride(0),
            scales_gate.stride(0),
            W_up_q.stride(0),
            scales_up.stride(0),
            out.stride(0),
            GROUP_SIZE=group_size,
            EVEN_K=even_k,
        )
    return out
