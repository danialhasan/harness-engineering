import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 256, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=4),
    ],
    key=["N", "K", "BLOCK_N"],
)
@triton.jit
def _fused_linear_swish_bias_gn_kernel(
    x_ptr,
    w_ptr,
    lin_bias_ptr,
    extra_bias_ptr,
    gn_w_ptr,
    gn_b_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_wn,
    stride_wk: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    eps,
    HAS_LIN_BIAS: tl.constexpr,
    HAS_EXTRA_BIAS: tl.constexpr,
    EXTRA_BIAS_SCALAR: tl.constexpr,
    HAS_GN_W: tl.constexpr,
    HAS_GN_B: tl.constexpr,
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
    w_base = w_ptr + offs_n[None, :].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        a = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + k_offs[:, None].to(tl.int64) * stride_wk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    if HAS_LIN_BIAS:
        lin_b = tl.load(lin_bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + lin_b[None, :]

    acc = acc * tl.sigmoid(acc)

    if HAS_EXTRA_BIAS:
        if EXTRA_BIAS_SCALAR:
            eb = tl.load(extra_bias_ptr).to(tl.float32)
            acc = acc + eb
        else:
            eb = tl.load(extra_bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + eb[None, :]

    # GroupNorm across BLOCK_N == group_channels (N is divisible by BLOCK_N)
    mean = tl.sum(acc, axis=1) * (1.0 / BLOCK_N)
    diff = acc - mean[:, None]
    var = tl.sum(diff * diff, axis=1) * (1.0 / BLOCK_N)
    rstd = 1.0 / tl.sqrt(var + eps)
    normed = diff * rstd[:, None]

    if HAS_GN_W:
        gn_w = tl.load(gn_w_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        normed = normed * gn_w[None, :]
    if HAS_GN_B:
        gn_b = tl.load(gn_b_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        normed = normed + gn_b[None, :]

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, normed, mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=8),
    ],
    key=["N", "K"],
)
@triton.jit
def _fused_linear_swish_bias_kernel(
    x_ptr,
    w_ptr,
    lin_bias_ptr,
    extra_bias_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk: tl.constexpr,
    stride_wn,
    stride_wk: tl.constexpr,
    stride_om,
    stride_on: tl.constexpr,
    HAS_LIN_BIAS: tl.constexpr,
    HAS_EXTRA_BIAS: tl.constexpr,
    EXTRA_BIAS_SCALAR: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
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
    w_base = w_ptr + offs_n[None, :].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        k_mask = k_offs < K
        a = tl.load(
            x_base + k_offs[None, :].to(tl.int64) * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_base + k_offs[:, None].to(tl.int64) * stride_wk,
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)

    if HAS_LIN_BIAS:
        lin_b = tl.load(lin_bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        acc = acc + lin_b[None, :]

    acc = acc * tl.sigmoid(acc)

    if HAS_EXTRA_BIAS:
        if EXTRA_BIAS_SCALAR:
            eb = tl.load(extra_bias_ptr).to(tl.float32)
            acc = acc + eb
        else:
            eb = tl.load(extra_bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + eb[None, :]

    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :].to(tl.int64) * stride_on
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _group_norm_2d_kernel(
    x_ptr,
    gn_w_ptr,
    gn_b_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    C_g,
    eps,
    HAS_GN_W: tl.constexpr,
    HAS_GN_B: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    m = tl.program_id(0)
    g = tl.program_id(1)
    offs_c = tl.arange(0, BLOCK_G)
    mask = offs_c < C_g
    col_offs = g.to(tl.int64) * C_g + offs_c

    x = tl.load(x_ptr + m.to(tl.int64) * stride_xm + col_offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C_g
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / C_g
    rstd = 1.0 / tl.sqrt(var + eps)
    normed = diff * rstd

    if HAS_GN_W:
        w = tl.load(gn_w_ptr + col_offs, mask=mask, other=1.0).to(tl.float32)
        normed = normed * w
    if HAS_GN_B:
        b = tl.load(gn_b_ptr + col_offs, mask=mask, other=0.0).to(tl.float32)
        normed = normed + b

    tl.store(out_ptr + m.to(tl.int64) * stride_om + col_offs, normed, mask=mask)


class ModelNew(nn.Module):
    """
    Fused Matmul + Swish + Bias + GroupNorm module using a single-pass Triton kernel
    whenever GroupNorm group size fits in a tile (e.g., 64), eliminating intermediate
    HBM round-trips for the (M, N) activation tensor.
    """

    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.float()
        M, K = x.shape
        N = self.matmul.out_features
        if M == 0:
            return torch.empty((0, N), device=x.device, dtype=torch.float32)

        num_groups = self.group_norm.num_groups
        c_g = N // num_groups
        eps = float(self.group_norm.eps)

        w = self.matmul.weight
        lin_bias = self.matmul.bias
        has_lin_bias = lin_bias is not None
        lin_bias_ptr = lin_bias if has_lin_bias else x

        gn_w = self.group_norm.weight
        gn_b = self.group_norm.bias
        has_gn_w = gn_w is not None
        has_gn_b = gn_b is not None
        gn_w_ptr = gn_w if has_gn_w else x
        gn_b_ptr = gn_b if has_gn_b else x

        bias_numel = self.bias.numel()
        bias_broadcastable_1d = bias_numel == N or bias_numel == 1
        extra_bias_scalar = bias_numel == 1
        extra_bias_flat = self.bias.reshape(-1) if bias_broadcastable_1d else x

        out = torch.empty((M, N), device=x.device, dtype=torch.float32)

        if bias_broadcastable_1d and c_g in (16, 32, 64, 128) and (N % c_g == 0):
            grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, c_g),)
            _fused_linear_swish_bias_gn_kernel[grid](
                x,
                w,
                lin_bias_ptr,
                extra_bias_flat,
                gn_w_ptr,
                gn_b_ptr,
                out,
                M,
                N,
                K,
                x.stride(0),
                x.stride(1),
                w.stride(0),
                w.stride(1),
                out.stride(0),
                out.stride(1),
                eps,
                HAS_LIN_BIAS=has_lin_bias,
                HAS_EXTRA_BIAS=True,
                EXTRA_BIAS_SCALAR=extra_bias_scalar,
                HAS_GN_W=has_gn_w,
                HAS_GN_B=has_gn_b,
                BLOCK_N=c_g,
            )
            return out

        # General fallback path for arbitrary group sizes or 2D bias shapes
        tmp = torch.empty((M, N), device=x.device, dtype=torch.float32)
        grid1 = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
        _fused_linear_swish_bias_kernel[grid1](
            x,
            w,
            lin_bias_ptr,
            extra_bias_flat,
            tmp,
            M,
            N,
            K,
            x.stride(0),
            x.stride(1),
            w.stride(0),
            w.stride(1),
            tmp.stride(0),
            tmp.stride(1),
            HAS_LIN_BIAS=has_lin_bias,
            HAS_EXTRA_BIAS=bias_broadcastable_1d,
            EXTRA_BIAS_SCALAR=extra_bias_scalar,
        )
        if not bias_broadcastable_1d:
            tmp = tmp + self.bias

        block_g = max(16, triton.next_power_of_2(c_g))
        if block_g <= 4096:
            _group_norm_2d_kernel[(M, num_groups)](
                tmp,
                gn_w_ptr,
                gn_b_ptr,
                out,
                tmp.stride(0),
                out.stride(0),
                c_g,
                eps,
                HAS_GN_W=has_gn_w,
                HAS_GN_B=has_gn_b,
                BLOCK_G=block_g,
                num_warps=4,
            )
            return out

        return self.group_norm(tmp)
