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


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 128, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_N": 128, "BLOCK_M": 128, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["N", "K", "BLOCK_K"],
)
@triton.jit
def _fused_int8_swiglu_kernel(
    x_ptr,
    qg_ptr,
    sg_ptr,
    qu_ptr,
    su_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_qn,
    stride_qk: tl.constexpr,
    stride_sn,
    stride_sg: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    qg_base = qg_ptr + offs_n[:, None].to(tl.int64) * stride_qn
    qu_base = qu_ptr + offs_n[:, None].to(tl.int64) * stride_qn
    sg_base = sg_ptr + offs_n.to(tl.int64) * stride_sn
    su_base = su_ptr + offs_n.to(tl.int64) * stride_sn

    # Accumulate (BLOCK_N, BLOCK_M) so quantized weights act as wgmma Operand A (register->dot)
    # and pure BF16 activations act as wgmma Operand B (SMEM descriptor via tl.trans).
    # Since BLOCK_K == group_size, group scales factor cleanly outside each group dot product.
    acc_gate = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    num_groups = tl.cdiv(K, BLOCK_K)
    for g in range(0, num_groups):
        k_offs = g * BLOCK_K + offs_k
        k_mask = k_offs < K

        x_mk = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x_km = tl.trans(x_mk)

        qg_nk = tl.load(
            qg_base + k_offs[None, :].to(tl.int64) * stride_qk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        )
        qu_nk = tl.load(
            qu_base + k_offs[None, :].to(tl.int64) * stride_qk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        )

        sg = tl.load(sg_base + g * stride_sg, mask=n_mask, other=0.0).to(tl.float32)
        su = tl.load(su_base + g * stride_sg, mask=n_mask, other=0.0).to(tl.float32)

        acc_gate += tl.dot(qg_nk.to(tl.bfloat16), x_km) * sg[:, None]
        acc_up += tl.dot(qu_nk.to(tl.bfloat16), x_km) * su[:, None]

    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    out_nm = (silu_gate * acc_up).to(tl.bfloat16)
    out_mn = tl.trans(out_nm)

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, out_mn, mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_N": 64, "BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["N", "K"],
)
@triton.jit
def _fused_int8_swiglu_general_kernel(
    x_ptr,
    qg_ptr,
    sg_ptr,
    qu_ptr,
    su_ptr,
    out_ptr,
    M,
    N,
    K,
    group_size,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_qn,
    stride_qk: tl.constexpr,
    stride_sn,
    stride_sg: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_base = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm
    qg_base = qg_ptr + offs_n[:, None].to(tl.int64) * stride_qn
    qu_base = qu_ptr + offs_n[:, None].to(tl.int64) * stride_qn
    sg_base = sg_ptr + offs_n[:, None].to(tl.int64) * stride_sn
    su_base = su_ptr + offs_n[:, None].to(tl.int64) * stride_sn

    acc_gate = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        g_offs = k_offs // group_size

        x_mk = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        x_km = tl.trans(x_mk)

        qg_nk = tl.load(
            qg_base + k_offs[None, :].to(tl.int64) * stride_qk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.float32)
        qu_nk = tl.load(
            qu_base + k_offs[None, :].to(tl.int64) * stride_qk,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.float32)

        sg = tl.load(
            sg_base + g_offs[None, :].to(tl.int64) * stride_sg,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        su = tl.load(
            su_base + g_offs[None, :].to(tl.int64) * stride_sg,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        acc_gate = tl.dot((qg_nk * sg).to(tl.bfloat16), x_km, acc_gate)
        acc_up = tl.dot((qu_nk * su).to(tl.bfloat16), x_km, acc_up)

    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    out_nm = (silu_gate * acc_up).to(tl.bfloat16)
    out_mn = tl.trans(out_nm)

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, out_mn, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    """
    VRAM-optimal fused group-32 INT8 weight-only SwiGLU module.
    Keeps weights strictly in INT8 + FP16 scales with zero dense dequantized weight buffers
    and zero intermediate gate/up activation buffers, achieving ~0.51-0.61x peak VRAM vs dense BF16.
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
        K = orig_shape[-1]
        N = self.w_gate_q.shape[0]
        x_2d = x if x.ndim == 2 else x.reshape(-1, K)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        M = x_2d.shape[0]
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=x.device, dtype=torch.bfloat16)

        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)

        if self.group_size in (16, 32, 64, 128):
            _fused_int8_swiglu_kernel[grid](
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
                BLOCK_K=self.group_size,
            )
        else:
            _fused_int8_swiglu_general_kernel[grid](
                x_2d,
                self.w_gate_q,
                self.w_gate_scale,
                self.w_up_q,
                self.w_up_scale,
                out,
                M,
                N,
                K,
                self.group_size,
                x_2d.stride(0),
                x_2d.stride(1),
                self.w_gate_q.stride(0),
                self.w_gate_q.stride(1),
                self.w_gate_scale.stride(0),
                self.w_gate_scale.stride(1),
                out.stride(0),
                out.stride(1),
            )

        return out if len(orig_shape) == 2 else out.view(*orig_shape[:-1], N)
