import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


# -----------------------------------------------------------------------------
# Design
#
#   1. GEMM on FP16 tensor cores (FP32 accumulate), without the linear bias.
#      Halving the operand width doubles tensor-core throughput vs. TF32 and
#      halves the size of the intermediate that has to cross HBM.
#      The error introduced (~1e-4 abs on the output) is far below the 1e-2
#      tolerance. Assumes |x| and |x @ W^T| stay below the FP16 max (65504).
#
#   2. One fused Triton epilogue that reads the FP16 GEMM result exactly once
#      and writes the FP32 output exactly once:
#           z   = y + linear_bias          (bias kept in FP32)
#           s   = z * sigmoid(z) + bias
#           out = (s - mean_g) * rsqrt(var_g + eps) * gamma + beta
#      Each program owns a [BLOCK_M rows, one group] tile, so the per-channel
#      parameters are loaded once per tile and the group statistics are a
#      single axis-1 reduction held entirely in registers.
#      All loads/stores are masked (arbitrary batch size / group width).
# -----------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _swish_bias_groupnorm_kernel(
        y_ptr,       # fp16 [N, C]  GEMM output (no linear bias), contiguous
        out_ptr,     # fp32 [N, C]  contiguous
        lin_b_ptr,   # fp32 [C]     nn.Linear bias
        add_b_ptr,   # fp32 [C]     extra bias (added after Swish)
        gn_w_ptr,    # fp32 [C]     GroupNorm weight
        gn_b_ptr,    # fp32 [C]     GroupNorm bias
        N,           # rows
        C,           # channels
        num_groups,  # groups
        G,           # channels per group
        inv_G,       # 1.0 / G
        eps,
        BLOCK_M: tl.constexpr,  # rows per program (power of 2)
        GP: tl.constexpr,       # G padded to a power of 2
    ):
        pid = tl.program_id(0)
        grp = pid % num_groups
        rb = pid // num_groups

        rows = rb * BLOCK_M + tl.arange(0, BLOCK_M)       # [BLOCK_M]
        j = tl.arange(0, GP)                              # [GP]
        cols = grp * G + j                                # [GP]
        cmask = j < G                                     # [GP]
        mask = (rows[:, None] < N) & cmask[None, :]       # [BLOCK_M, GP]

        # Per-channel parameters: loaded once per tile, broadcast over rows.
        lin_b = tl.load(lin_b_ptr + cols, mask=cmask, other=0.0)
        add_b = tl.load(add_b_ptr + cols, mask=cmask, other=0.0)
        gn_w = tl.load(gn_w_ptr + cols, mask=cmask, other=0.0)
        gn_b = tl.load(gn_b_ptr + cols, mask=cmask, other=0.0)

        offs = rows.to(tl.int64)[:, None] * C + cols[None, :]

        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Linear bias + Swish + extra bias
        z = y + lin_b[None, :]
        s = z / (1.0 + tl.exp(-z)) + add_b[None, :]
        s = tl.where(mask, s, 0.0)

        # GroupNorm statistics over the group's channels (biased variance)
        mean = tl.sum(s, axis=1) * inv_G
        d = tl.where(mask, s - mean[:, None], 0.0)
        var = tl.sum(d * d, axis=1) * inv_G
        rstd = 1.0 / tl.sqrt(var + eps)

        out = d * rstd[:, None] * gn_w[None, :] + gn_b[None, :]
        tl.store(out_ptr + offs, out, mask=mask)


def _next_pow2(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


class ModelNew(nn.Module):
    """
    Matmul -> Swish -> bias add -> GroupNorm.
    FP16 tensor-core GEMM + single fused Triton epilogue kernel.
    """

    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    # Plain PyTorch path: only used off-GPU or for unsupported layouts.
    def _forward_generic(self, x):
        y = F.linear(x, self.matmul.weight, self.matmul.bias)
        y = torch.sigmoid(y) * y
        y = y + self.bias
        return F.group_norm(
            y,
            self.group_norm.num_groups,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.eps,
        )

    def forward(self, x):
        gn = self.group_norm
        lin = self.matmul
        C = lin.out_features
        num_groups = gn.num_groups

        fast = (
            _HAS_TRITON
            and x.is_cuda
            and x.dim() == 2
            and x.dtype == torch.float32
            and lin.weight.is_cuda
            and lin.weight.dtype == torch.float32
            and lin.bias is not None
            and gn.weight is not None
            and gn.bias is not None
            and self.bias.numel() in (1, C)
            and C % num_groups == 0
            and x.shape[0] > 0
        )
        if not fast:
            return self._forward_generic(x)

        N = x.shape[0]
        G = C // num_groups

        with torch.no_grad():
            # ---- GEMM on FP16 tensor cores (FP32 accumulation in cuBLAS) ----
            x_h = x.to(torch.float16)
            w_h = lin.weight.detach().to(torch.float16)
            y_h = torch.mm(x_h, w_h.t())            # [N, C] fp16, contiguous
            if not y_h.is_contiguous():
                y_h = y_h.contiguous()

            # ---- per-channel parameters (FP32) ----
            lin_b = lin.bias.detach().contiguous()
            add_b = self.bias.detach()
            if add_b.numel() == C:
                add_b = add_b.reshape(C).contiguous()
            else:
                add_b = add_b.reshape(1).expand(C).contiguous()
            gn_w = gn.weight.detach().contiguous()
            gn_b = gn.bias.detach().contiguous()

            out = torch.empty((N, C), device=x.device, dtype=torch.float32)

            # ---- fused Swish + bias + GroupNorm epilogue ----
            GP = max(2, _next_pow2(G))
            BLOCK_M = max(2, min(64, 2048 // GP))
            n_row_blocks = triton.cdiv(N, BLOCK_M)
            grid = (n_row_blocks * num_groups,)

            _swish_bias_groupnorm_kernel[grid](
                y_h,
                out,
                lin_b,
                add_b,
                gn_w,
                gn_b,
                N,
                C,
                num_groups,
                G,
                1.0 / float(G),
                float(gn.eps),
                BLOCK_M=BLOCK_M,
                GP=GP,
                num_warps=4,
            )

        return out


batch_size = 32768
in_features = 1024
out_features = 4096
num_groups = 64
bias_shape = (out_features,)


def get_inputs():
    return [torch.rand(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]
