import torch
import torch.nn as nn
import triton
import triton.language as tl


def _fused_configs():
    cfgs = []
    for bm, bn, bk, st, nw in [
        (128, 128, 32, 4, 8),
        (128, 128, 32, 3, 4),
        (128, 256, 32, 3, 8),
        (256, 128, 32, 3, 8),
        (128, 128, 64, 3, 8),
        (64, 256, 32, 4, 4),
        (128, 256, 16, 4, 8),
    ]:
        cfgs.append(
            triton.Config(
                {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8},
                num_stages=st,
                num_warps=nw,
            )
        )
    return cfgs


@triton.autotune(configs=_fused_configs(), key=["M", "N", "K", "GS"])
@triton.heuristics({"EVEN_K": lambda args: args["K"] % args["BK"] == 0})
@triton.jit
def _fused_linear_swish_bias_groupnorm_kernel(
    x_ptr, w_ptr, b_lin_ptr, b2_ptr, gamma_ptr, beta_ptr, out_ptr,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    eps,
    GS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, EVEN_K: tl.constexpr,
):
    # ---- tile scheduling with grouped ordering for L2 reuse ----
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_in_group = pid % num_pid_in_group
    pid_m = first_pid_m + (pid_in_group % group_size_m)
    pid_n = pid_in_group // group_size_m

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # wrap rows for loads (stores are masked) -> no masks in the hot loop
    offs_am = (offs_m % M).to(tl.int64)

    a_ptrs = x_ptr + offs_am[:, None] * stride_xm + offs_k[None, :] * stride_xk
    # W is (N, K) row-major: load as (BK, BN), K-major for the MMA
    b_ptrs = w_ptr + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_rem = K - k * BK
            a = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK * stride_xk
        b_ptrs += BK * stride_wk

    # ---- epilogue: linear bias, swish, extra bias ----
    b_lin = tl.load(b_lin_ptr + offs_n)
    b2 = tl.load(b2_ptr + offs_n)
    y = acc + b_lin[None, :]
    y = y * tl.sigmoid(y)
    y = y + b2[None, :]

    # ---- GroupNorm: tile holds whole groups (BN % GS == 0) ----
    NG: tl.constexpr = BN // GS
    y3 = tl.reshape(y, (BM, NG, GS))
    mean = tl.sum(y3, axis=2) / GS
    d = y3 - mean[:, :, None]
    var = tl.sum(d * d, axis=2) / GS
    rstd = 1.0 / tl.sqrt(var + eps)
    yn = tl.reshape(d * rstd[:, :, None], (BM, BN))

    gamma = tl.load(gamma_ptr + offs_n)
    beta = tl.load(beta_ptr + offs_n)
    out = yn * gamma[None, :] + beta[None, :]

    offs_om = offs_m.to(tl.int64)
    o_ptrs = out_ptr + offs_om[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(o_ptrs, out, mask=(offs_m < M)[:, None])


class ModelNew(nn.Module):
    """
    Fused Linear + Swish + Bias + GroupNorm in a single Triton kernel.
    The GEMM tile spans complete GroupNorm groups, so group statistics are
    computed in registers and the final normalized output is written once.
    """

    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def _fallback(self, x):
        y = torch.nn.functional.linear(x, self.matmul.weight, self.matmul.bias)
        y = torch.sigmoid(y) * y
        y = y + self.bias
        return self.group_norm(y)

    def forward(self, x):
        N = self.matmul.out_features
        G = self.group_norm.num_groups
        GS = N // G if G > 0 else 0
        fusable = (
            x.is_cuda
            and x.dim() == 2
            and x.dtype == torch.float32
            and self.matmul.weight.dtype == torch.float32
            and G > 0
            and N % G == 0
            and GS > 0
            and (GS & (GS - 1)) == 0
            and GS <= 128
            and N % 256 == 0
            and self.bias.numel() == N
            and self.group_norm.affine
        )
        if not fusable:
            return self._fallback(x)

        x = x.contiguous()
        M, K = x.shape
        out = torch.empty((M, N), device=x.device, dtype=torch.float32)
        if M == 0:
            return out

        w = self.matmul.weight.contiguous()
        b_lin = self.matmul.bias.contiguous()
        b2 = self.bias.reshape(-1).contiguous()
        gamma = self.group_norm.weight.contiguous()
        beta = self.group_norm.bias.contiguous()

        grid = lambda meta: (
            triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),
        )
        _fused_linear_swish_bias_groupnorm_kernel[grid](
            x, w, b_lin, b2, gamma, beta, out,
            M, N, K,
            x.stride(0), x.stride(1),
            w.stride(0), w.stride(1),
            out.stride(0), out.stride(1),
            float(self.group_norm.eps),
            GS=GS,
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
