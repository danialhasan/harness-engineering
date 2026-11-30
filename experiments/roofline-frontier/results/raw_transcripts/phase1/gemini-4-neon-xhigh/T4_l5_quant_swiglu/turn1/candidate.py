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
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 128, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=5),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K", "GROUP_SIZE"],
)
@triton.jit
def _fused_int8_dual_gemm_swiglu_kernel(
    x_ptr,
    qg_ptr,
    sg_ptr,
    qu_ptr,
    su_ptr,
    out_ptr,
    M,
    N,
    K,
    num_groups,
    stride_xm,
    stride_xk,
    stride_qgn,
    stride_qgk,
    stride_sgn,
    stride_sgg,
    stride_qun,
    stride_quk,
    stride_sun,
    stride_sug,
    stride_om,
    stride_on,
    EVEN_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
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
    m_mask = offs_m < M
    n_mask = offs_n < N

    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    offs_k64 = offs_k.to(tl.int64)

    a_ptrs = x_ptr + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk
    qg_ptrs = qg_ptr + offs_k64[:, None] * stride_qgk + offs_n64[None, :] * stride_qgn
    qu_ptrs = qu_ptr + offs_k64[:, None] * stride_quk + offs_n64[None, :] * stride_qun

    sg_base = sg_ptr + offs_n64 * stride_sgn
    su_base = su_ptr + offs_n64 * stride_sun

    if BLOCK_K == 2 * GROUP_SIZE:
        k_in_g0 = offs_k < GROUP_SIZE
    elif BLOCK_K == 4 * GROUP_SIZE:
        k_lt_1g = offs_k < GROUP_SIZE
        k_lt_2g = offs_k < (2 * GROUP_SIZE)
        k_lt_3g = offs_k < (3 * GROUP_SIZE)

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
            qg = tl.load(qg_ptrs, mask=n_mask[None, :], other=0)
        else:
            k_mask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
            qg = tl.load(qg_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)

        if BLOCK_K == GROUP_SIZE:
            g0 = k
            gm0 = n_mask & (g0 < num_groups)
            sg = tl.load(sg_base + g0 * stride_sgg, mask=gm0, other=0.0).to(tl.float32)[None, :]
            su = tl.load(su_base + g0 * stride_sug, mask=gm0, other=0.0).to(tl.float32)[None, :]
        elif BLOCK_K == 2 * GROUP_SIZE:
            g0 = k * 2
            g1 = g0 + 1
            gm0 = n_mask & (g0 < num_groups)
            gm1 = n_mask & (g1 < num_groups)
            sg0 = tl.load(sg_base + g0 * stride_sgg, mask=gm0, other=0.0).to(tl.float32)
            sg1 = tl.load(sg_base + g1 * stride_sgg, mask=gm1, other=0.0).to(tl.float32)
            sg = tl.where(k_in_g0[:, None], sg0[None, :], sg1[None, :])
            su0 = tl.load(su_base + g0 * stride_sug, mask=gm0, other=0.0).to(tl.float32)
            su1 = tl.load(su_base + g1 * stride_sug, mask=gm1, other=0.0).to(tl.float32)
            su = tl.where(k_in_g0[:, None], su0[None, :], su1[None, :])
        elif BLOCK_K == 4 * GROUP_SIZE:
            g0 = k * 4
            gm0 = n_mask & ((g0 + 0) < num_groups)
            gm1 = n_mask & ((g0 + 1) < num_groups)
            gm2 = n_mask & ((g0 + 2) < num_groups)
            gm3 = n_mask & ((g0 + 3) < num_groups)
            sg0 = tl.load(sg_base + (g0 + 0) * stride_sgg, mask=gm0, other=0.0).to(tl.float32)
            sg1 = tl.load(sg_base + (g0 + 1) * stride_sgg, mask=gm1, other=0.0).to(tl.float32)
            sg2 = tl.load(sg_base + (g0 + 2) * stride_sgg, mask=gm2, other=0.0).to(tl.float32)
            sg3 = tl.load(sg_base + (g0 + 3) * stride_sgg, mask=gm3, other=0.0).to(tl.float32)
            sg01 = tl.where(k_lt_1g[:, None], sg0[None, :], sg1[None, :])
            sg23 = tl.where(k_lt_3g[:, None], sg2[None, :], sg3[None, :])
            sg = tl.where(k_lt_2g[:, None], sg01, sg23)

            su0 = tl.load(su_base + (g0 + 0) * stride_sug, mask=gm0, other=0.0).to(tl.float32)
            su1 = tl.load(su_base + (g0 + 1) * stride_sug, mask=gm1, other=0.0).to(tl.float32)
            su2 = tl.load(su_base + (g0 + 2) * stride_sug, mask=gm2, other=0.0).to(tl.float32)
            su3 = tl.load(su_base + (g0 + 3) * stride_sug, mask=gm3, other=0.0).to(tl.float32)
            su01 = tl.where(k_lt_1g[:, None], su0[None, :], su1[None, :])
            su23 = tl.where(k_lt_3g[:, None], su2[None, :], su3[None, :])
            su = tl.where(k_lt_2g[:, None], su01, su23)
        else:
            offs_g = (k * BLOCK_K + offs_k) // GROUP_SIZE
            g_mask = (offs_g < num_groups)[:, None] & n_mask[None, :]
            sg = tl.load(
                sg_ptr + offs_n64[None, :] * stride_sgn + offs_g[:, None].to(tl.int64) * stride_sgg,
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)
            su = tl.load(
                su_ptr + offs_n64[None, :] * stride_sun + offs_g[:, None].to(tl.int64) * stride_sug,
                mask=g_mask,
                other=0.0,
            ).to(tl.float32)

        wg = (qg.to(tl.float32) * sg).to(tl.bfloat16)
        acc_gate = tl.dot(a, wg, acc_gate)

        if EVEN_K:
            qu = tl.load(qu_ptrs, mask=n_mask[None, :], other=0)
        else:
            qu = tl.load(qu_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)

        wu = (qu.to(tl.float32) * su).to(tl.bfloat16)
        acc_up = tl.dot(a, wu, acc_up)

        a_ptrs += BLOCK_K * stride_xk
        qg_ptrs += BLOCK_K * stride_qgk
        qu_ptrs += BLOCK_K * stride_quk

    out = (acc_gate * tl.sigmoid(acc_gate) * acc_up).to(tl.bfloat16)
    o_ptrs = out_ptr + offs_m64[:, None] * stride_om + offs_n64[None, :] * stride_on
    tl.store(o_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    """
    Single-kernel fused INT8 group-wise weight-only Dual-GEMM + SwiGLU.
    Dequantizes w_gate and w_up tiles on the fly in registers while reusing each
    activation tile across both projections, eliminating all dense BF16 weight
    and intermediate gate/up tensors to stay well under the 0.65x peak VRAM cap.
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
        M, K = x.shape
        N = self.w_gate_q.shape[0]
        if M == 0:
            return torch.empty((0, N), device=x.device, dtype=x.dtype)

        if not x.is_contiguous():
            x = x.contiguous()

        num_groups = K // self.group_size
        out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
        _fused_int8_dual_gemm_swiglu_kernel[grid](
            x,
            self.w_gate_q,
            self.w_gate_scale,
            self.w_up_q,
            self.w_up_scale,
            out,
            M,
            N,
            K,
            num_groups,
            x.stride(0),
            x.stride(1),
            self.w_gate_q.stride(0),
            self.w_gate_q.stride(1),
            self.w_gate_scale.stride(0),
            self.w_gate_scale.stride(1),
            self.w_up_q.stride(0),
            self.w_up_q.stride(1),
            self.w_up_scale.stride(0),
            self.w_up_scale.stride(1),
            out.stride(0),
            out.stride(1),
            EVEN_K=(K % 128) == 0,
            GROUP_SIZE=self.group_size,
        )
        return out
