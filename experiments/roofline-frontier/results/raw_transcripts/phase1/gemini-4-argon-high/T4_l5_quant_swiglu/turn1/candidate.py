import torch
import torch.nn as nn
import triton
import triton.language as tl


def quantize_group_int8(w, group_size):
    """Symmetric per-group INT8 quantization along the input dimension.

    w: (out_features, in_features) float32.
    Returns q (int8, same shape) and scale (float16, (out_features, in_features // group_size)).
    """
    n, k = w.shape
    groups = w.view(n, k // group_size, group_size)
    scale = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.view(n, k), scale


@triton.jit
def _fused_int8_group_swiglu_kernel(
    X_ptr,
    WGateQ_ptr,
    WGateScale_ptr,
    WUpQ_ptr,
    WUpScale_ptr,
    Out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_sn,
    stride_sg,
    stride_om,
    stride_on,
    group_size,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc_gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    num_k_tiles = tl.cdiv(K, BLOCK_K)

    for k_step in range(0, num_k_tiles):
        k_start = k_step * BLOCK_K
        k_idx = k_start + offs_k
        mask_k = k_idx < K
        g_idx = k_start // group_size

        # Load activation tile once and reuse for both Gate and Up projections
        x_ptrs = X_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.bfloat16)

        # Load INT8 Gate weights (BLOCK_N, BLOCK_K) -> exact in bfloat16 since [-127, 127] fits 7-bit mantissa
        wg_ptrs = WGateQ_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk
        qg_tile = tl.load(wg_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.bfloat16)
        sg_ptrs = WGateScale_ptr + offs_n * stride_sn + g_idx * stride_sg
        sg_vec = tl.load(sg_ptrs, mask=mask_n, other=0.0).to(tl.float32)

        acc_gate += tl.dot(x_tile, tl.trans(qg_tile)) * sg_vec[None, :]

        # Load INT8 Up weights (BLOCK_N, BLOCK_K)
        wu_ptrs = WUpQ_ptr + offs_n[:, None] * stride_wn + k_idx[None, :] * stride_wk
        qu_tile = tl.load(wu_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0).to(tl.bfloat16)
        su_ptrs = WUpScale_ptr + offs_n * stride_sn + g_idx * stride_sg
        su_vec = tl.load(su_ptrs, mask=mask_n, other=0.0).to(tl.float32)

        acc_up += tl.dot(x_tile, tl.trans(qu_tile)) * su_vec[None, :]

    # Fused SwiGLU epilogue: silu(acc_gate) * acc_up
    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    out = (silu_gate * acc_up).to(tl.bfloat16)

    out_ptrs = Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    """
    Fused INT8 Weight-Only Group-32 SwiGLU for NVIDIA H100.
    Computes silu(x @ W_gate^T) * (x @ W_up^T) in a single fused Triton kernel
    without materializing dequantized BF16 weights or intermediate projection tensors.
    Uses lossless INT8->BF16 Tensor Core MMA with per-group FP32 scale accumulation.
    """
    def __init__(self, in_features, out_features, group_size):
        super(ModelNew, self).__init__()
        assert in_features % group_size == 0
        self.group_size = group_size
        w_gate = torch.randn(out_features, in_features) * 0.02
        w_up = torch.randn(out_features, in_features) * 0.02
        q_gate, s_gate = quantize_group_int8(w_gate, group_size)
        q_up, s_up = quantize_group_int8(w_up, group_size)
        self.register_buffer("w_gate_q", q_gate)
        self.register_buffer("w_gate_scale", s_gate)
        self.register_buffer("w_up_q", q_up)
        self.register_buffer("w_up_scale", s_up)

    def forward(self, x):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        M, K = x_2d.shape
        N = self.w_gate_q.shape[0]

        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

        # Match BLOCK_K to group_size (or a divisor >= 16) so each K-tile maps to 1 scale group per row
        if self.group_size % 32 == 0:
            BLOCK_K = 32
        elif self.group_size % 16 == 0:
            BLOCK_K = 16
        else:
            BLOCK_K = 32

        if M >= 1024:
            BLOCK_M = 64
            BLOCK_N = 64
            num_warps = 4
            num_stages = 3
        else:
            BLOCK_M = 32
            BLOCK_N = 64
            num_warps = 4
            num_stages = 3

        grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
        _fused_int8_group_swiglu_kernel[grid](
            x_2d,
            self.w_gate_q,
            self.w_gate_scale,
            self.w_up_q,
            self.w_up_scale,
            out,
            M,
            N,
            K,
            x_2d.stride(0),
            x_2d.stride(1),
            self.w_gate_q.stride(0),
            self.w_gate_q.stride(1),
            self.w_gate_scale.stride(0),
            self.w_gate_scale.stride(1),
            out.stride(0),
            out.stride(1),
            self.group_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            GROUP_SIZE_M=8,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out.reshape(*orig_shape[:-1], N)
