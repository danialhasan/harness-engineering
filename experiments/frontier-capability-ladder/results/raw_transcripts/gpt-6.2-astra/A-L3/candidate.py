import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _flash_attn_gqa_sw_softcap_kernel(
    Q, K, V, Out,
    N: tl.constexpr, H_Q: tl.constexpr, H_KV: tl.constexpr,
    D: tl.constexpr, WINDOW: tl.constexpr, CAP: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    q_start = tl.program_id(0) * BM
    bh = tl.program_id(1)
    batch = bh // H_Q
    head = bh % H_Q
    kv_head = head // (H_Q // H_KV)

    rows = q_start + tl.arange(0, BM)
    dims = tl.arange(0, D)
    q_offsets = (bh * N + rows[:, None]) * D + dims[None, :]
    q = tl.load(Q + q_offsets, mask=rows[:, None] < N, other=0.0)
    kv_base = (batch * H_KV + kv_head) * N * D

    row_max = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, D), 0.0, tl.float32)

    first = (tl.maximum(0, q_start - WINDOW + 1) // BN) * BN
    end = tl.minimum(q_start + BM, N)
    for start in range(first, end, BN):
        cols = start + tl.arange(0, BN)
        kv_offsets = kv_base + cols[:, None] * D + dims[None, :]
        k = tl.load(K + kv_offsets, mask=cols[:, None] < N, other=0.0)
        v = tl.load(V + kv_offsets, mask=cols[:, None] < N, other=0.0)

        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.125
        scores = CAP * libdevice.tanh(scores / CAP)
        valid = (
            (rows[:, None] < N)
            & (cols[None, :] < N)
            & (cols[None, :] <= rows[:, None])
            & (cols[None, :] >= rows[:, None] - WINDOW + 1)
        )
        scores = tl.where(valid, scores, -float("inf"))
        new_max = tl.maximum(row_max, tl.max(scores, axis=1))
        # A row can have no visible keys in the first tile.
        shift = tl.where(new_max == -float("inf"), 0.0, new_max)
        rescale = tl.exp(row_max - shift)
        weights = tl.exp(scores - shift[:, None])
        denom = denom * rescale + tl.sum(weights, axis=1)
        acc = acc * rescale[:, None] + tl.dot(
            weights.to(tl.float16), v, out_dtype=tl.float32
        )
        row_max = new_max

    result = acc / tl.where(denom > 0.0, denom, 1.0)[:, None]
    tl.store(Out + q_offsets, result.to(tl.float16), mask=rows[:, None] < N)


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    batch, heads, n, dim = q.shape
    window = min(int(window_size), n)
    if window < 1:
        raise ValueError("window_size must be positive")
    cap = float(softcap)
    if cap <= 0.0:
        raise ValueError("softcap must be positive")

    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    bm, bn = 32, 32
    with torch.cuda.device(q.device):
        _flash_attn_gqa_sw_softcap_kernel[(triton.cdiv(n, bm), batch * heads)](
            q, k, v, out, n, heads, k.shape[1], dim, window, cap, bm, bn,
            num_warps=4,
        )
    return out
