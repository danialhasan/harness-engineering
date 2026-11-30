import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _swish_bias_groupnorm_kernel(
    Y_ptr,
    LinearBias_ptr,
    ExtraBias_ptr,
    GNWeight_ptr,
    GNBias_ptr,
    Out_ptr,
    stride_yb,
    out_features,
    group_size,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    group_idx = tl.program_id(1)

    group_offset = group_idx * group_size
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < group_size
    feat_idx = group_offset + cols
    valid_mask = mask & (feat_idx < out_features)

    y_row_ptr = Y_ptr + row_idx * stride_yb
    y = tl.load(y_row_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
    lin_b = tl.load(LinearBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
    ext_b = tl.load(ExtraBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)

    x = y + lin_b
    swish = x * tl.sigmoid(x)
    val = swish + ext_b

    val_masked = tl.where(valid_mask, val, 0.0)
    mean = tl.sum(val_masked, axis=0) / group_size
    diff = tl.where(valid_mask, val - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / group_size
    rstd = tl.rsqrt(var + eps)

    gn_w = tl.load(GNWeight_ptr + feat_idx, mask=valid_mask, other=1.0).to(tl.float32)
    gn_b = tl.load(GNBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)

    out = (val - mean) * rstd * gn_w + gn_b
    out_row_ptr = Out_ptr + row_idx * stride_yb
    tl.store(out_row_ptr + feat_idx, out, mask=valid_mask)


@triton.jit
def _swish_bias_groupnorm_tiled_kernel(
    Y_ptr,
    LinearBias_ptr,
    ExtraBias_ptr,
    GNWeight_ptr,
    GNBias_ptr,
    Out_ptr,
    stride_yb,
    out_features,
    group_size,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    group_offset = group_idx * group_size
    y_row_ptr = Y_ptr + row_idx * stride_yb
    out_row_ptr = Out_ptr + row_idx * stride_yb

    sum_val = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    sum_sq = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for off in range(0, group_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < group_size
        feat_idx = group_offset + cols
        valid_mask = mask & (feat_idx < out_features)

        y = tl.load(y_row_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
        lin_b = tl.load(LinearBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
        ext_b = tl.load(ExtraBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)

        x = y + lin_b
        val = x * tl.sigmoid(x) + ext_b
        v_m = tl.where(valid_mask, val, 0.0)
        sum_val += v_m
        sum_sq += v_m * v_m

    mean = tl.sum(sum_val, axis=0) / group_size
    var = tl.maximum(tl.sum(sum_sq, axis=0) / group_size - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)

    for off in range(0, group_size, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < group_size
        feat_idx = group_offset + cols
        valid_mask = mask & (feat_idx < out_features)

        y = tl.load(y_row_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
        lin_b = tl.load(LinearBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
        ext_b = tl.load(ExtraBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)
        gn_w = tl.load(GNWeight_ptr + feat_idx, mask=valid_mask, other=1.0).to(tl.float32)
        gn_b = tl.load(GNBias_ptr + feat_idx, mask=valid_mask, other=0.0).to(tl.float32)

        x = y + lin_b
        val = x * tl.sigmoid(x) + ext_b
        out = (val - mean) * rstd * gn_w + gn_b
        tl.store(out_row_ptr + feat_idx, out, mask=valid_mask)


class ModelNew(nn.Module):
    """
    Optimized Matmul + Swish + Bias + GroupNorm for NVIDIA H100.
    Uses cuBLAS GEMM followed by a single fused Triton kernel for
    linear bias add, Swish activation, extra bias add, and GroupNorm.
    """
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        batch_rows = x_2d.shape[0]
        out_features = self.matmul.out_features
        num_groups = self.group_norm.num_groups
        group_size = out_features // num_groups

        # 1. Perform pure GEMM without bias; fuse linear bias into the epilogue kernel
        y = torch.mm(x_2d, self.matmul.weight.t())
        out = torch.empty_like(y)

        lin_bias = self.matmul.bias.contiguous()
        ext_bias = self.bias.reshape(-1).contiguous()
        gn_weight = self.group_norm.weight.contiguous()
        gn_bias = self.group_norm.bias.contiguous()
        eps = self.group_norm.eps

        grid = (batch_rows, num_groups)
        block_size = triton.next_power_of_2(group_size)

        if block_size <= 4096:
            num_warps = 1 if block_size <= 64 else (2 if block_size <= 128 else (4 if block_size <= 512 else 8))
            _swish_bias_groupnorm_kernel[grid](
                y,
                lin_bias,
                ext_bias,
                gn_weight,
                gn_bias,
                out,
                y.stride(0),
                out_features,
                group_size,
                eps,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        else:
            _swish_bias_groupnorm_tiled_kernel[grid](
                y,
                lin_bias,
                ext_bias,
                gn_weight,
                gn_bias,
                out,
                y.stride(0),
                out_features,
                group_size,
                eps,
                BLOCK_SIZE=1024,
                num_warps=8,
            )

        return out.reshape(*orig_shape[:-1], out_features)
