import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=4),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=4),
    ],
    key=["M_key", "N", "K"],
)
@triton.jit
def _fused_gemm_swish_bias_gn_kernel(
    X_ptr,
    W_ptr,
    LinB_ptr,
    ExtraB_ptr,
    GNW_ptr,
    GNB_ptr,
    Y_ptr,
    M,
    N,
    K,
    M_key,
    stride_xm,
    stride_wn,
    stride_ym,
    eps,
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
    w_base = W_ptr + offs_n[:, None].to(tl.int64) * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_offs = k * BLOCK_K + offs_k
        if EVEN_K:
            a = tl.load(x_base + k_offs[None, :], mask=mask_m[:, None], other=0.0)
            b = tl.load(w_base + k_offs[None, :], mask=mask_n[:, None], other=0.0)
        else:
            mask_k = k_offs < K
            a = tl.load(x_base + k_offs[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(w_base + k_offs[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)

    lin_b = tl.load(LinB_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    extra_b = tl.load(ExtraB_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    gn_w = tl.load(GNW_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
    gn_b = tl.load(GNB_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)

    val = acc + lin_b[None, :]
    val = val * tl.sigmoid(val) + extra_b[None, :]

    val_grouped = tl.reshape(val, (BLOCK_M, BLOCK_N // GROUP_SIZE, GROUP_SIZE))
    inv_gs = 1.0 / GROUP_SIZE
    mean = tl.sum(val_grouped, axis=2) * inv_gs
    diff = val_grouped - mean[:, :, None]
    var = tl.sum(diff * diff, axis=2) * inv_gs
    rstd = tl.rsqrt(var + eps)
    normed = tl.reshape(diff * rstd[:, :, None], (BLOCK_M, BLOCK_N))
    out = normed * gn_w[None, :] + gn_b[None, :]

    y_ptrs = Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :]
    tl.store(y_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fused_swish_bias_gn_fallback_kernel(
    Z_ptr,
    ExtraB_ptr,
    GNW_ptr,
    GNB_ptr,
    Y_ptr,
    stride_zm,
    stride_ym,
    group_size,
    eps,
    HAS_SCALAR_BIAS: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < group_size
    col = g * group_size + offs

    z = tl.load(Z_ptr + row * stride_zm + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALAR_BIAS:
        extra_b = tl.load(ExtraB_ptr).to(tl.float32)
    else:
        extra_b = tl.load(ExtraB_ptr + col, mask=mask, other=0.0).to(tl.float32)
    gn_w = tl.load(GNW_ptr + col, mask=mask, other=1.0).to(tl.float32)
    gn_b = tl.load(GNB_ptr + col, mask=mask, other=0.0).to(tl.float32)

    val = z * tl.sigmoid(z) + extra_b
    val_masked = tl.where(mask, val, 0.0)
    mean = tl.sum(val_masked, axis=0) / group_size
    diff = tl.where(mask, val - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)
    out = diff * rstd * gn_w + gn_b

    tl.store(Y_ptr + row * stride_ym + col, out, mask=mask)


class ModelNew(nn.Module):
    """
    H100-optimized fused Matmul + Swish + Bias + GroupNorm module.
    Eliminates the 537 MB intermediate HBM round-trip by fusing GroupNorm
    reductions directly into the Hopper TF32 Tensor-Core GEMM register epilogue.
    """

    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        K = orig_shape[-1]
        x_2d = x.reshape(-1, K)
        M = x_2d.shape[0]
        N = self.matmul.out_features

        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=x.device, dtype=x.dtype)

        x_contig = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        w = self.matmul.weight
        w_contig = w if w.is_contiguous() else w.contiguous()
        lin_b = self.matmul.bias.contiguous()
        gn_w = self.group_norm.weight.contiguous()
        gn_b = self.group_norm.bias.contiguous()
        eps = self.group_norm.eps
        num_groups = self.group_norm.num_groups
        group_size = N // num_groups

        y = torch.empty((M, N), device=x.device, dtype=torch.float32)

        can_fuse_single_kernel = (
            x_contig.is_cuda
            and x_contig.dtype == torch.float32
            and M >= 256
            and group_size <= 64
            and (group_size & (group_size - 1)) == 0
            and self.bias.numel() == N
        )

        with torch.cuda.device(x.device):
            if can_fuse_single_kernel:
                extra_b = self.bias.reshape(N)
                extra_b = extra_b if extra_b.is_contiguous() else extra_b.contiguous()
                m_key = triton.next_power_of_2(min(max(M, 256), 65536))
                even_k = (K % 64) == 0
                grid = lambda meta: (
                    triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),
                )
                _fused_gemm_swish_bias_gn_kernel[grid](
                    x_contig,
                    w_contig,
                    lin_b,
                    extra_b,
                    gn_w,
                    gn_b,
                    y,
                    M,
                    N,
                    K,
                    m_key,
                    x_contig.stride(0),
                    w_contig.stride(0),
                    y.stride(0),
                    eps,
                    GROUP_SIZE=group_size,
                    EVEN_K=even_k,
                )
            else:
                z = F.linear(x_contig.float(), w_contig.float(), lin_b.float())
                z_contig = z if z.is_contiguous() else z.contiguous()
                if self.bias.numel() == N or self.bias.numel() == 1:
                    extra_b = self.bias.reshape(-1).contiguous().float()
                    has_scalar = self.bias.numel() == 1
                    block_g = triton.next_power_of_2(max(group_size, 16))
                    num_warps = 4 if block_g <= 1024 else 8
                    _fused_swish_bias_gn_fallback_kernel[(M, num_groups)](
                        z_contig,
                        extra_b,
                        gn_w,
                        gn_b,
                        y,
                        z_contig.stride(0),
                        y.stride(0),
                        group_size,
                        eps,
                        HAS_SCALAR_BIAS=has_scalar,
                        BLOCK_G=block_g,
                        num_warps=num_warps,
                    )
                else:
                    val = torch.sigmoid(z) * z + self.bias.float()
                    y = F.group_norm(val, num_groups, gn_w.float(), gn_b.float(), eps)

        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y.reshape(*orig_shape[:-1], N)
