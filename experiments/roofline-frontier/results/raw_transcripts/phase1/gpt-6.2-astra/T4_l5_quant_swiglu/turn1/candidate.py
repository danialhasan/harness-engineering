import torch
import torch.nn as nn
import triton
import triton.language as tl


def quantize_group_int8(w, group_size):
    n, k = w.shape
    groups = w.view(n, k // group_size, group_size)
    scale = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.view(n, k), scale


@triton.jit
def _load_weight_tile(
    GateQ, GateScale, UpQ, UpScale,
    first_channel, packed_cols, valid_cols, k_start,
    K: tl.constexpr, GROUP: tl.constexpr,
    P: tl.constexpr, BK: tl.constexpr,
):
    # Consecutive rows contain the gate and up weights for one output channel.
    channel = first_channel + packed_cols // 2
    is_gate = (packed_cols & 1) == 0
    q_row = tl.where(is_gate, GateQ, UpQ) + channel * K
    s_row = tl.where(is_gate, GateScale, UpScale) + channel * (K // GROUP)
    ks = k_start + tl.arange(0, BK)
    valid = valid_cols[:, None] & (ks[None, :] < K)

    q = tl.load(q_row[:, None] + ks[None, :], mask=valid, other=0)
    if BK % GROUP == 0:
        groups = k_start // GROUP + tl.arange(0, BK // GROUP)
        scale = tl.load(
            s_row[:, None] + groups[None, :],
            mask=valid_cols[:, None] & (groups[None, :] < K // GROUP),
            other=0,
        )
        grouped_q = tl.reshape(q.to(tl.float32), (P, BK // GROUP, GROUP))
        w = tl.reshape(grouped_q * scale.to(tl.float32)[:, :, None], (P, BK))
    else:
        scale = tl.load(
            s_row[:, None] + (ks[None, :] // GROUP), mask=valid, other=0
        )
        w = q.to(tl.float32) * scale.to(tl.float32)
    return w.to(tl.bfloat16)


@triton.jit
def _stage_weight_stripe(
    GateQ, GateScale, UpQ, UpScale, Y,
    first_channel, width,
    N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
    P: tl.constexpr, BK: tl.constexpr,
):
    packed_cols = tl.program_id(0) * P + tl.arange(0, P)
    k_start = tl.program_id(1) * BK
    ks = k_start + tl.arange(0, BK)
    valid_cols = packed_cols < 2 * width
    w = _load_weight_tile(
        GateQ, GateScale, UpQ, UpScale,
        first_channel, packed_cols, valid_cols, k_start, K, GROUP, P, BK,
    )

    # This region of Y is reserved until the following GEMM finishes reading it.
    scratch_col = N - 2 * width
    dst = Y + ks[:, None] * N + scratch_col + packed_cols[None, :]
    tl.store(dst, tl.trans(w), mask=(ks[:, None] < K) & valid_cols[None, :])


@triton.jit
def _swiglu_stripe(
    X, GateQ, GateScale, UpQ, UpScale, Y,
    M, first_channel, width,
    SXM: tl.constexpr, SXK: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr, GROUP: tl.constexpr,
    BM: tl.constexpr, P: tl.constexpr, BK: tl.constexpr,
    STAGED: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(width, P // 2)
    group_span = 8 * num_n
    first_m = (pid // group_span) * 8
    group_m = tl.minimum(num_m - first_m, 8)
    local_pid = pid % group_span
    tile_m = first_m + local_pid % group_m
    tile_n = local_pid // group_m

    rows = tile_m * BM + tl.arange(0, BM)
    packed_cols = tile_n * P + tl.arange(0, P)
    valid_cols = packed_cols < 2 * width
    x_rows = X + rows.to(tl.int64) * SXM

    if STAGED:
        acc = tl.full((BM, P), 0, tl.float32)
    else:
        # Put decoded weights on the left of the Hopper tensor-core operation.
        acc = tl.full((P, BM), 0, tl.float32)

    for block in range(tl.cdiv(K, BK)):
        k_start = block * BK
        ks = k_start + tl.arange(0, BK)
        x = tl.load(
            x_rows[:, None] + ks[None, :] * SXK,
            mask=(rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        ).to(tl.bfloat16)

        if STAGED:
            w = tl.load(
                Y + ks[:, None] * N + (N - 2 * width) + packed_cols[None, :],
                mask=(ks[:, None] < K) & valid_cols[None, :],
                other=0,
            )
            acc = tl.dot(x, w, acc)
        else:
            w = _load_weight_tile(
                GateQ, GateScale, UpQ, UpScale,
                first_channel, packed_cols, valid_cols, k_start, K, GROUP, P, BK,
            )
            acc = tl.dot(w, tl.trans(x), acc)

    if STAGED:
        projections = acc
    else:
        projections = tl.trans(acc)

    gate, up = tl.split(tl.reshape(projections, (BM, P // 2, 2)))
    result = (gate * tl.sigmoid(gate)) * up

    cols = tile_n * (P // 2) + tl.arange(0, P // 2)
    dst = Y + rows.to(tl.int64)[:, None] * N + first_channel + cols[None, :]
    tl.store(
        dst, result.to(tl.bfloat16),
        mask=(rows[:, None] < M) & (cols[None, :] < width),
    )


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, group_size):
        super().__init__()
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
        m, k = x.shape
        n = self.w_gate_q.shape[0]
        y = x.new_empty((m, n), dtype=torch.bfloat16)
        if m == 0 or n == 0:
            return y

        bm = min(128, max(16, triton.next_power_of_2(m)))
        packed_tile = 128
        channels_per_tile = packed_tile // 2
        weights = (
            self.w_gate_q, self.w_gate_scale,
            self.w_up_q, self.w_up_scale,
        )

        with torch.cuda.device(x.device):
            first = 0
            while first < n:
                remaining = n - first

                # A stripe needs width columns for results and 2 * width
                # columns for its decoded weights. Both fit inside the
                # unwritten output when 3 * width <= remaining and m >= k.
                width = 0
                if m >= k and k >= 1024:
                    width = (remaining // (3 * channels_per_tile)) * channels_per_tile
                staged = width >= 512
                if staged:
                    pack_grid = (triton.cdiv(2 * width, 64), triton.cdiv(k, 32))
                    _stage_weight_stripe[pack_grid](
                        *weights, y, first, width,
                        n, k, self.group_size, 64, 32, num_warps=4,
                    )
                else:
                    width = remaining

                grid = (triton.cdiv(m, bm) * triton.cdiv(width, channels_per_tile),)
                _swiglu_stripe[grid](
                    x, *weights, y, m, first, width,
                    x.stride(0), x.stride(1), n, k, self.group_size,
                    bm, packed_tile, 64, staged,
                    num_warps=8 if bm >= 128 else 4,
                    num_stages=3,
                )
                first += width

        return y
