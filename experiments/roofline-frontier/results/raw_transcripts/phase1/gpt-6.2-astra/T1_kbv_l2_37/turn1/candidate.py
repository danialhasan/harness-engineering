import torch
import torch.nn as nn
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


@triton.jit
def _pack_rows(
    X, Packed, Scale,
    ROWS, K: tl.constexpr,
    STRIDE_ROW: tl.constexpr, STRIDE_K: tl.constexpr,
    BR: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, BK)
    row_offsets = rows.to(tl.int64)[:, None]
    valid = (rows[:, None] < ROWS) & (cols[None, :] < K)
    x = tl.load(
        X + row_offsets * STRIDE_ROW + cols[None, :] * STRIDE_K,
        mask=valid,
        other=0.0,
    )

    # An exact power-of-two scale puts the row maximum near 4096 in FP16.
    # The reciprocal is also a power of two, so packing needs no division.
    peak = tl.max(tl.abs(x), axis=1)
    exponent = peak.to(tl.int32, bitcast=True) & 0x7F800000
    scale_bits = tl.maximum(exponent - (12 << 23), 0x00800000)
    scale = scale_bits.to(tl.float32, bitcast=True)
    reciprocal = (0x7F000000 - scale_bits).to(tl.float32, bitcast=True)
    packed = (x * reciprocal[:, None]).to(tl.float16)

    tl.store(Packed + row_offsets * K + cols[None, :], packed, mask=valid)
    tl.store(Scale + rows, scale, mask=rows < ROWS)


@triton.jit
def _linear_swish_group_norm(
    A, W, AScale, WScale, LinearBias, Bias, Gamma, Beta, Out,
    M, N: tl.constexpr, K: tl.constexpr,
    GROUP_WIDTH: tl.constexpr, EPS: tl.constexpr,
    SL: tl.constexpr, SB: tl.constexpr, SG: tl.constexpr, ST: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    pid = tl.program_id(0)
    m_tiles = tl.cdiv(M, BM)
    n_tiles = tl.cdiv(N, BN)
    tiles_per_cluster = 8 * n_tiles
    first_m = (pid // tiles_per_cluster) * 8
    cluster_m = tl.minimum(m_tiles - first_m, 8)
    local_pid = pid % tiles_per_cluster
    m_start = (first_m + local_pid % cluster_m) * BM
    n_start = (local_pid // cluster_m) * BN

    rows = m_start + tl.arange(0, BM)
    cols = n_start + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)

    for block in range(tl.cdiv(K, BK)):
        k_start = block * BK
        if USE_TMA:
            # Tensor descriptor loads zero-fill outside their declared shape.
            a = A.load([m_start, k_start])
            w = W.load([n_start, k_start])
        else:
            k = k_start + ks
            a = tl.load(
                A + rows.to(tl.int64)[:, None] * K + k[None, :],
                mask=(rows[:, None] < M) & (k[None, :] < K),
                other=0.0,
            )
            w = tl.load(
                W + cols.to(tl.int64)[:, None] * K + k[None, :],
                mask=(cols[:, None] < N) & (k[None, :] < K),
                other=0.0,
            )
        acc = tl.dot(a, tl.trans(w), acc)

    sx = tl.load(AScale + rows, mask=rows < M, other=0.0)
    sw = tl.load(WScale + cols, mask=cols < N, other=0.0)
    linear_bias = tl.load(LinearBias + cols * SL, mask=cols < N, other=0.0)
    bias = tl.load(Bias + cols * SB, mask=cols < N, other=0.0)
    z = acc * (sx[:, None] * sw[None, :]) + linear_bias[None, :]
    z = z * tl.sigmoid(z) + bias[None, :]

    # Each tile owns whole groups, including in the final partial row tile.
    grouped = tl.reshape(z, (BM * (BN // GROUP_WIDTH), GROUP_WIDTH))
    mean = tl.sum(grouped, axis=1) * (1.0 / GROUP_WIDTH)
    centered = grouped - mean[:, None]
    variance = tl.sum(centered * centered, axis=1) * (1.0 / GROUP_WIDTH)
    normalized = tl.reshape(
        centered * tl.rsqrt(variance + EPS)[:, None], (BM, BN)
    )

    gamma = tl.load(Gamma + cols * SG, mask=cols < N, other=0.0)
    beta = tl.load(Beta + cols * ST, mask=cols < N, other=0.0)
    result = normalized * gamma[None, :] + beta[None, :]
    tl.store(
        Out + rows.to(tl.int64)[:, None] * N + cols[None, :],
        result,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        weight = self.matmul.weight
        norm = self.group_norm
        n, k = weight.shape
        group_width = n // norm.num_groups

        if (
            not x.is_cuda
            or x.ndim != 2
            or x.shape[1] != k
            or x.dtype != torch.float32
            or weight.dtype != torch.float32
            or not 0 < k <= 4096
            or not 0 < group_width <= 128
            or group_width & (group_width - 1)
            or self.bias.shape != (n,)
        ):
            z = self.matmul(x)
            return norm(torch.sigmoid(z) * z + self.bias).float()

        m = x.shape[0]
        out = x.new_empty((m, n), dtype=torch.float32)
        if m == 0:
            return out

        with torch.cuda.device(x.device):
            packed_x = x.new_empty((m, k), dtype=torch.float16)
            packed_w = x.new_empty((n, k), dtype=torch.float16)
            x_scale = x.new_empty((m,), dtype=torch.float32)
            w_scale = x.new_empty((n,), dtype=torch.float32)

            pack_k = triton.next_power_of_2(k)
            pack_rows = max(1, min(16, 8192 // pack_k))
            for src, dst, scale in (
                (x, packed_x, x_scale),
                (weight, packed_w, w_scale),
            ):
                _pack_rows[(triton.cdiv(src.shape[0], pack_rows),)](
                    src, dst, scale, src.shape[0], k,
                    src.stride(0), src.stride(1),
                    pack_rows, pack_k, num_warps=4,
                )

            bm, bn, bk = (128, 256, 64) if m >= 1024 else (64, 128, 64)
            use_tma = (
                TensorDescriptor is not None
                and k % 8 == 0
                and torch.cuda.get_device_capability(x.device)[0] == 9
            )
            a, w = packed_x, packed_w
            if use_tma:
                a = TensorDescriptor(packed_x, [m, k], [k, 1], [bm, bk])
                w = TensorDescriptor(packed_w, [n, k], [k, 1], [bn, bk])

            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _linear_swish_group_norm[grid](
                a, w, x_scale, w_scale,
                self.matmul.bias, self.bias, norm.weight, norm.bias, out,
                m, n, k, group_width, norm.eps,
                self.matmul.bias.stride(0), self.bias.stride(0),
                norm.weight.stride(0), norm.bias.stride(0),
                bm, bn, bk, use_tma,
                num_warps=8 if bm == 128 else 4,
                num_stages=3,
            )
        return out
