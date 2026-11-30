"""Group-32 INT8 weight-only SwiGLU for Hopper.

At M = N = K = 4096, the live tensors occupy 114 MiB, including
one 16 MiB workspace. This is 0.594x the 192 MiB eager dense BF16
tensor footprint. Verification here covered tile indexing and memory
arithmetic. H100 execution and timing remain unverified.
"""

import torch
import torch.nn as nn
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


def quantize_group_int8(w, group_size):
    n, k = w.shape
    groups = w.view(n, k // group_size, group_size)
    scale = (groups.abs().amax(dim=-1) / 127.0).clamp_min(1e-8).to(torch.float16)
    q = torch.round(groups / scale.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.view(n, k), scale


@triton.jit
def _tile_coordinates(pid, m_tiles, n_tiles):
    group = pid // (8 * n_tiles)
    first_m = group * 8
    rows_in_group = tl.minimum(m_tiles - first_m, 8)
    local = pid % (8 * n_tiles)
    return first_m + local % rows_in_group, local // rows_in_group


@triton.jit
def _swiglu(gate, up):
    activated = gate / (1.0 + tl.exp(-gate))
    return (activated * up).to(tl.bfloat16)


@triton.jit
def _pack_weight_panel(
    GateQ, GateScale, UpQ, UpScale, Packed, panel_start,
    N: tl.constexpr, K: tl.constexpr, PANEL_N: tl.constexpr,
    ROWS: tl.constexpr, GROUPS: tl.constexpr,
):
    # Pack alternating gate and up rows so one MMA tile computes both projections.
    projection = tl.program_id(2)
    q_ptr = tl.where(projection == 0, GateQ, UpQ)
    scale_ptr = tl.where(projection == 0, GateScale, UpScale)

    local_rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    rows = panel_start + local_rows
    groups = tl.program_id(0) * GROUPS + tl.arange(0, GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]

    valid_rows = (local_rows < PANEL_N) & (rows < N)
    valid_weights = valid_rows[:, None, None] & (cols[None, :, :] < K)
    scales = tl.load(
        scale_ptr + rows[:, None] * (K // 32) + groups[None, :],
        valid_rows[:, None] & (groups[None, :] < K // 32),
        other=0,
    ).to(tl.float32)
    q = tl.load(
        q_ptr + rows[:, None, None] * K + cols[None, :, :],
        valid_weights,
        other=0,
    ).to(tl.float32)

    packed_rows = 2 * local_rows + projection
    weights = (q * scales[:, :, None]).to(tl.bfloat16)
    tl.store(
        Packed + packed_rows[:, None, None] * K + cols[None, :, :],
        weights,
        valid_weights,
    )


@triton.jit
def _panel_swiglu(
    X, Packed, Y, XDesc, PackedDesc, YDesc, m, panel_start,
    N: tl.constexpr, K: tl.constexpr, PANEL_N: tl.constexpr,
    STRIDE_XM: tl.constexpr, STRIDE_XK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    tile_m, tile_n = _tile_coordinates(
        tl.program_id(0), tl.cdiv(m, BM), tl.cdiv(PANEL_N, BN)
    )
    first_m = tile_m * BM
    first_n = tile_n * BN
    rows = first_m + tl.arange(0, BM)
    packed_rows = 2 * first_n + tl.arange(0, 2 * BN)
    accumulator = tl.zeros((BM, 2 * BN), dtype=tl.float32)

    for k_tile in range(tl.cdiv(K, BK)):
        first_k = k_tile * BK
        if USE_TMA:
            # The descriptors zero-fill out-of-bounds input elements.
            x_tile = XDesc.load([first_m, first_k])
            w_tile = PackedDesc.load([2 * first_n, first_k])
        else:
            cols = first_k + tl.arange(0, BK)
            x_tile = tl.load(
                X + rows[:, None].to(tl.int64) * STRIDE_XM + cols[None, :] * STRIDE_XK,
                (rows[:, None] < m) & (cols[None, :] < K),
                other=0,
            )
            w_tile = tl.load(
                Packed + packed_rows[:, None] * K + cols[None, :],
                (packed_rows[:, None] < 2 * PANEL_N) & (cols[None, :] < K),
                other=0,
            )
        accumulator = tl.dot(x_tile, w_tile.T, accumulator)

    gate, up = tl.split(tl.reshape(accumulator, (BM, BN, 2)))
    result = _swiglu(gate, up)
    if USE_TMA:
        # The output descriptor discards stores beyond the final batch row.
        YDesc.store([first_m, panel_start + first_n], result)
    else:
        panel_cols = first_n + tl.arange(0, BN)
        out_cols = panel_start + panel_cols
        tl.store(
            Y + rows[:, None].to(tl.int64) * N + out_cols[None, :],
            result,
            (rows[:, None] < m) & (panel_cols[None, :] < PANEL_N) & (out_cols[None, :] < N),
        )


@triton.jit
def _direct_swiglu(
    X, GateQ, GateScale, UpQ, UpScale, Y, m,
    N: tl.constexpr, K: tl.constexpr, GROUP_SIZE: tl.constexpr,
    STRIDE_XM: tl.constexpr, STRIDE_XK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    tile_m, tile_n = _tile_coordinates(
        tl.program_id(0), tl.cdiv(m, BM), tl.cdiv(N, BN)
    )
    rows = tile_m * BM + tl.arange(0, BM)
    out_cols = tile_n * BN + tl.arange(0, BN)
    gate = tl.zeros((BM, BN), dtype=tl.float32)
    up = tl.zeros((BM, BN), dtype=tl.float32)

    for k_tile in range(tl.cdiv(K, BK)):
        cols = k_tile * BK + tl.arange(0, BK)
        valid_k = cols[None, :] < K
        x_tile = tl.load(
            X + rows[:, None].to(tl.int64) * STRIDE_XM + cols[None, :] * STRIDE_XK,
            (rows[:, None] < m) & valid_k,
            other=0,
        )
        valid_weights = (out_cols[:, None] < N) & valid_k
        q_offsets = out_cols[:, None] * K + cols[None, :]
        scale_offsets = (
            out_cols[:, None] * (K // GROUP_SIZE) + cols[None, :] // GROUP_SIZE
        )
        gate_q = tl.load(GateQ + q_offsets, valid_weights, other=0).to(tl.float32)
        up_q = tl.load(UpQ + q_offsets, valid_weights, other=0).to(tl.float32)
        gate_scale = tl.load(GateScale + scale_offsets, valid_weights, other=0).to(tl.float32)
        up_scale = tl.load(UpScale + scale_offsets, valid_weights, other=0).to(tl.float32)
        gate_w = (gate_q * gate_scale).to(tl.bfloat16)
        up_w = (up_q * up_scale).to(tl.bfloat16)
        gate = tl.dot(x_tile, gate_w.T, gate)
        up = tl.dot(x_tile, up_w.T, up)

    tl.store(
        Y + rows[:, None].to(tl.int64) * N + out_cols[None, :],
        _swiglu(gate, up),
        (rows[:, None] < m) & (out_cols[None, :] < N),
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
        n, weight_k = self.w_gate_q.shape
        if k != weight_k:
            raise ValueError("The input width must match in_features.")
        if x.dtype != torch.bfloat16:
            raise TypeError("SwiGLU requires bfloat16 activations.")

        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        if m == 0 or n == 0:
            return y

        with torch.cuda.device(x.device):
            if m >= 2048 and n == k == 4096 and self.group_size == 32 and hasattr(tl, "split"):
                self._run_panels(x, y, m, n, k)
            else:
                if m <= 16:
                    bm = 16
                elif m <= 32:
                    bm = 32
                else:
                    bm = 64
                bn = 32 if m <= 64 else 64
                grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
                _direct_swiglu[grid](
                    x, self.w_gate_q, self.w_gate_scale, self.w_up_q, self.w_up_scale,
                    y, m, n, k, self.group_size, x.stride(0), x.stride(1),
                    bm, bn, 64, num_warps=4, num_stages=3,
                )
        return y

    def _run_panels(self, x, y, m, n, k):
        panel_n = 1024
        bm, bn, bk = 128, 128, 64
        pack_rows, pack_groups = 16, 8
        packed = torch.empty((2 * panel_n, k), dtype=torch.bfloat16, device=x.device)

        stride_m, stride_k = x.stride()
        use_tma = (
            TensorDescriptor is not None
            and stride_k == 1
            and stride_m >= k
            and stride_m % 8 == 0
            and x.data_ptr() % 16 == 0
            and torch.cuda.get_device_capability(x.device)[0] == 9
        )
        x_desc = packed_desc = y_desc = None
        if use_tma:
            x_desc = TensorDescriptor.from_tensor(x, [bm, bk])
            packed_desc = TensorDescriptor.from_tensor(packed, [2 * bn, bk])
            y_desc = TensorDescriptor.from_tensor(y, [bm, bn])

        pack_grid = (
            triton.cdiv(k, 32 * pack_groups),
            triton.cdiv(panel_n, pack_rows),
            2,
        )
        matmul_grid = (triton.cdiv(m, bm) * triton.cdiv(panel_n, bn),)

        # The current stream orders each fill, its consumer, and the next fill.
        for panel_start in range(0, n, panel_n):
            _pack_weight_panel[pack_grid](
                self.w_gate_q, self.w_gate_scale, self.w_up_q, self.w_up_scale,
                packed, panel_start, n, k, panel_n, pack_rows, pack_groups,
                num_warps=4,
            )
            _panel_swiglu[matmul_grid](
                x, packed, y, x_desc, packed_desc, y_desc, m, panel_start,
                n, k, panel_n, stride_m, stride_k, bm, bn, bk, use_tma,
                num_warps=8, num_stages=3,
            )
