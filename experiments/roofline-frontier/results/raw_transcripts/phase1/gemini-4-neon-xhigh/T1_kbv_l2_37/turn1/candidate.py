import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 2, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 2, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 2, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 2, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 1, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "GROUPS_PER_TILE": 1, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "GROUPS_PER_TILE": 2, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "GROUPS_PER_TILE": 2, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K", "GROUP_SIZE"],
)
@triton.jit
def _fused_gemm_swish_bias_gn_kernel(
    x_ptr,
    w_ptr,
    lin_bias_ptr,
    add_bias_ptr,
    gn_w_ptr,
    gn_b_ptr,
    out_ptr,
    M,
    N,
    K,
    num_groups,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_ab,
    eps,
    HAS_LIN_BIAS: tl.constexpr,
    HAS_GN_AFFINE: tl.constexpr,
    EVEN_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUPS_PER_TILE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(num_groups, GROUPS_PER_TILE)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_k = tl.arange(0, BLOCK_K)

    g0 = pid_n * GROUPS_PER_TILE
    offs_n0 = g0 * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    n0_mask = offs_n0 < N

    a_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    b0_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wk + offs_n0[None, :].to(tl.int64) * stride_wn
    acc0 = tl.zeros((BLOCK_M, GROUP_SIZE), dtype=tl.float32)

    if GROUPS_PER_TILE == 2:
        g1 = g0 + 1
        offs_n1 = g1 * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        n1_mask = offs_n1 < N
        b1_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wk + offs_n1[None, :].to(tl.int64) * stride_wn
        acc1 = tl.zeros((BLOCK_M, GROUP_SIZE), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b0 = tl.load(b0_ptrs, mask=n0_mask[None, :], other=0.0)
        else:
            k_mask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b0 = tl.load(b0_ptrs, mask=k_mask[:, None] & n0_mask[None, :], other=0.0)
        acc0 = tl.dot(a, b0, acc0)
        if GROUPS_PER_TILE == 2:
            if EVEN_K:
                b1 = tl.load(b1_ptrs, mask=n1_mask[None, :], other=0.0)
            else:
                b1 = tl.load(b1_ptrs, mask=k_mask[:, None] & n1_mask[None, :], other=0.0)
            acc1 = tl.dot(a, b1, acc1)
            b1_ptrs += BLOCK_K * stride_wk
        a_ptrs += BLOCK_K * stride_xk
        b0_ptrs += BLOCK_K * stride_wk

    inv_g = 1.0 / GROUP_SIZE

    if HAS_LIN_BIAS:
        lb0 = tl.load(lin_bias_ptr + offs_n0, mask=n0_mask, other=0.0)
        acc0 = acc0 + lb0[None, :]
    acc0 = acc0 * tl.sigmoid(acc0)
    ab0 = tl.load(add_bias_ptr + offs_n0 * stride_ab, mask=n0_mask, other=0.0)
    acc0 = acc0 + ab0[None, :]
    mean0 = tl.sum(acc0, axis=1) * inv_g
    diff0 = acc0 - mean0[:, None]
    var0 = tl.sum(diff0 * diff0, axis=1) * inv_g
    rstd0 = tl.rsqrt(var0 + eps)
    out0 = diff0 * rstd0[:, None]
    if HAS_GN_AFFINE:
        gw0 = tl.load(gn_w_ptr + offs_n0, mask=n0_mask, other=1.0)
        gb0 = tl.load(gn_b_ptr + offs_n0, mask=n0_mask, other=0.0)
        out0 = out0 * gw0[None, :] + gb0[None, :]
    o0_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n0[None, :].to(tl.int64) * stride_on
    tl.store(o0_ptrs, out0, mask=m_mask[:, None] & n0_mask[None, :])

    if GROUPS_PER_TILE == 2:
        if HAS_LIN_BIAS:
            lb1 = tl.load(lin_bias_ptr + offs_n1, mask=n1_mask, other=0.0)
            acc1 = acc1 + lb1[None, :]
        acc1 = acc1 * tl.sigmoid(acc1)
        ab1 = tl.load(add_bias_ptr + offs_n1 * stride_ab, mask=n1_mask, other=0.0)
        acc1 = acc1 + ab1[None, :]
        mean1 = tl.sum(acc1, axis=1) * inv_g
        diff1 = acc1 - mean1[:, None]
        var1 = tl.sum(diff1 * diff1, axis=1) * inv_g
        rstd1 = tl.rsqrt(var1 + eps)
        out1 = diff1 * rstd1[:, None]
        if HAS_GN_AFFINE:
            gw1 = tl.load(gn_w_ptr + offs_n1, mask=n1_mask, other=1.0)
            gb1 = tl.load(gn_b_ptr + offs_n1, mask=n1_mask, other=0.0)
            out1 = out1 * gw1[None, :] + gb1[None, :]
        o1_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n1[None, :].to(tl.int64) * stride_on
        tl.store(o1_ptrs, out1, mask=m_mask[:, None] & n1_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
    ],
    key=["M", "N", "K", "GROUP_SIZE"],
)
@triton.jit
def _fused_gemm_swish_bias_gn_wide_kernel(
    x_ptr,
    w_ptr,
    lin_bias_ptr,
    add_bias_ptr,
    gn_w_ptr,
    gn_b_ptr,
    out_ptr,
    M,
    N,
    K,
    num_groups,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    stride_ab,
    eps,
    HAS_LIN_BIAS: tl.constexpr,
    HAS_GN_AFFINE: tl.constexpr,
    EVEN_K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = num_groups
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
    n_mask = offs_n < N

    a_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk
    b_ptrs = w_ptr + offs_k[:, None].to(tl.int64) * stride_wk + offs_n[None, :].to(tl.int64) * stride_wn
    acc = tl.zeros((BLOCK_M, GROUP_SIZE), dtype=tl.float32)

    num_k = tl.cdiv(K, BLOCK_K)
    for k in range(0, num_k):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
            b = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        else:
            k_mask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_xk
        b_ptrs += BLOCK_K * stride_wk

    inv_g = 1.0 / GROUP_SIZE
    if HAS_LIN_BIAS:
        lb = tl.load(lin_bias_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc + lb[None, :]
    acc = acc * tl.sigmoid(acc)
    ab = tl.load(add_bias_ptr + offs_n * stride_ab, mask=n_mask, other=0.0)
    acc = acc + ab[None, :]
    mean = tl.sum(acc, axis=1) * inv_g
    diff = acc - mean[:, None]
    var = tl.sum(diff * diff, axis=1) * inv_g
    rstd = tl.rsqrt(var + eps)
    out = diff * rstd[:, None]
    if HAS_GN_AFFINE:
        gw = tl.load(gn_w_ptr + offs_n, mask=n_mask, other=1.0)
        gb = tl.load(gn_b_ptr + offs_n, mask=n_mask, other=0.0)
        out = out * gw[None, :] + gb[None, :]
    o_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(o_ptrs, out, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _fused_swish_bias_gn_fallback_kernel(
    x_ptr,
    add_bias_ptr,
    gn_w_ptr,
    gn_b_ptr,
    out_ptr,
    M,
    N,
    group_size,
    stride_xm,
    stride_om,
    stride_ab,
    eps,
    HAS_GN_AFFINE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    m = tl.program_id(0)
    g = tl.program_id(1)
    offs_g = tl.arange(0, BLOCK_G)
    g_mask = offs_g < group_size
    offs_n = g * group_size + offs_g
    n_mask = g_mask & (offs_n < N)

    x_ptrs = x_ptr + m.to(tl.int64) * stride_xm + offs_n
    val = tl.load(x_ptrs, mask=n_mask, other=0.0).to(tl.float32)
    val = val * tl.sigmoid(val)
    ab = tl.load(add_bias_ptr + offs_n * stride_ab, mask=n_mask, other=0.0).to(tl.float32)
    val = tl.where(n_mask, val + ab, 0.0)

    mean = tl.sum(val, axis=0) / group_size
    diff = tl.where(n_mask, val - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    out = diff * rstd

    if HAS_GN_AFFINE:
        gw = tl.load(gn_w_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        gb = tl.load(gn_b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        out = out * gw + gb

    o_ptrs = out_ptr + m.to(tl.int64) * stride_om + offs_n
    tl.store(o_ptrs, out, mask=n_mask)


class ModelNew(nn.Module):
    """
    Fused Matmul + Swish + Bias + GroupNorm model targeting H100 TF32 roofline.
    Computes GroupNorm directly in the GEMM register epilogue to eliminate
    all intermediate 537MB global memory roundtrips.
    """

    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        if x.ndim != 2 or not x.is_cuda or x.dtype != torch.float32:
            y = self.matmul(x)
            y = torch.sigmoid(y) * y
            y = y + self.bias
            return self.group_norm(y)

        M, K = x.shape
        N = self.matmul.out_features
        if M == 0:
            return torch.empty((0, N), device=x.device, dtype=x.dtype)

        if not x.is_contiguous():
            x = x.contiguous()

        num_groups = self.group_norm.num_groups
        group_size = N // num_groups
        eps = self.group_norm.eps

        has_lin_bias = self.matmul.bias is not None
        lin_bias = self.matmul.bias.contiguous() if has_lin_bias else x

        has_gn_affine = (self.group_norm.weight is not None) and (self.group_norm.bias is not None)
        gn_w = self.group_norm.weight.contiguous() if has_gn_affine else x
        gn_b = self.group_norm.bias.contiguous() if has_gn_affine else x

        bias_ok = self.bias.numel() in (1, N)
        if bias_ok:
            if self.bias.numel() == N:
                add_bias = self.bias.reshape(N).contiguous()
                stride_ab = 1
            else:
                add_bias = self.bias.reshape(1).contiguous()
                stride_ab = 0

        w = self.matmul.weight
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        if bias_ok and (N % num_groups == 0) and group_size in (16, 32, 64):
            even_k = (K % 64) == 0
            grid = lambda meta: (
                triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(num_groups, meta["GROUPS_PER_TILE"]),
            )
            _fused_gemm_swish_bias_gn_kernel[grid](
                x,
                w,
                lin_bias,
                add_bias,
                gn_w,
                gn_b,
                out,
                M,
                N,
                K,
                num_groups,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                out.stride(0),
                out.stride(1),
                stride_ab,
                eps,
                HAS_LIN_BIAS=has_lin_bias,
                HAS_GN_AFFINE=has_gn_affine,
                EVEN_K=even_k,
                GROUP_SIZE=group_size,
            )
            return out

        if bias_ok and (N % num_groups == 0) and group_size in (128, 256):
            even_k = (K % 64) == 0
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * num_groups,)
            _fused_gemm_swish_bias_gn_wide_kernel[grid](
                x,
                w,
                lin_bias,
                add_bias,
                gn_w,
                gn_b,
                out,
                M,
                N,
                K,
                num_groups,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                out.stride(0),
                out.stride(1),
                stride_ab,
                eps,
                HAS_LIN_BIAS=has_lin_bias,
                HAS_GN_AFFINE=has_gn_affine,
                EVEN_K=even_k,
                GROUP_SIZE=group_size,
            )
            return out

        y = F.linear(x, w, self.matmul.bias)
        if bias_ok and (N % num_groups == 0) and group_size <= 4096:
            block_g = triton.next_power_of_2(group_size)
            _fused_swish_bias_gn_fallback_kernel[(M, num_groups)](
                y,
                add_bias,
                gn_w,
                gn_b,
                out,
                M,
                N,
                group_size,
                y.stride(0),
                out.stride(0),
                stride_ab,
                eps,
                HAS_GN_AFFINE=has_gn_affine,
                BLOCK_G=block_g,
                num_warps=4 if block_g >= 256 else 2,
            )
            return out

        y = torch.sigmoid(y) * y + self.bias
        return self.group_norm(y)
