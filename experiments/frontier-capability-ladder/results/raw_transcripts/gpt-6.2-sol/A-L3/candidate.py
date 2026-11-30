import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _flash_attn_gqa_sw_softcap_kernel(
    Q, K, V, Out,
    N: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    WINDOW: tl.constexpr,
    SOFTCAP: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    query_start = tl.program_id(0) * BLOCK_Q
    batch_head = tl.program_id(1)
    batch = batch_head // Q_HEADS
    query_head = batch_head % Q_HEADS
    kv_head = query_head // (Q_HEADS // KV_HEADS)

    rows = query_start + tl.arange(0, BLOCK_Q)
    cols = tl.arange(0, BLOCK_K)
    features = tl.arange(0, HEAD_DIM)

    query_base = batch_head * N * HEAD_DIM
    kv_base = (batch * KV_HEADS + kv_head) * N * HEAD_DIM
    query_offsets = query_base + rows[:, None] * HEAD_DIM + features[None, :]
    query = tl.load(Q + query_offsets, rows[:, None] < N, other=0)

    row_max = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
    denominator = tl.full((BLOCK_Q,), 0.0, tl.float32)
    numerator = tl.full((BLOCK_Q, HEAD_DIM), 0.0, tl.float32)

    first_key = tl.maximum(0, query_start - WINDOW + 1)
    first_tile = first_key // BLOCK_K * BLOCK_K
    key_end = tl.minimum(query_start + BLOCK_Q, N)

    for key_start in range(first_tile, key_end, BLOCK_K):
        keys = key_start + cols
        kv_offsets = kv_base + keys[:, None] * HEAD_DIM + features[None, :]
        key = tl.load(K + kv_offsets, keys[:, None] < N, other=0)
        value = tl.load(V + kv_offsets, keys[:, None] < N, other=0)

        logits = tl.dot(query, tl.trans(key)) * 0.125
        scores = SOFTCAP * libdevice.tanh(logits / SOFTCAP)
        allowed = (
            (rows[:, None] < N)
            & (keys[None, :] < N)
            & (keys[None, :] <= rows[:, None])
            & (keys[None, :] >= rows[:, None] - WINDOW + 1)
        )
        scores = tl.where(allowed, scores, -float("inf"))

        next_max = tl.maximum(row_max, tl.max(scores, axis=1))
        # An empty row can occur before its window reaches the current tile.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        carry = tl.exp(row_max - safe_max)
        weights = tl.exp(scores - safe_max[:, None])

        denominator = denominator * carry + tl.sum(weights, axis=1)
        numerator = numerator * carry[:, None]

        # Retain the rounding residual while using FP16 tensor-core operands.
        weights_hi = weights.to(tl.float16)
        weights_lo = (weights - weights_hi.to(tl.float32)).to(tl.float16)
        numerator += tl.dot(weights_lo, value)
        numerator = tl.dot(weights_hi, value, numerator)
        row_max = next_max

    safe_denominator = tl.where(denominator > 0.0, denominator, 1.0)
    result = numerator / safe_denominator[:, None]
    tl.store(Out + query_offsets, result.to(tl.float16), rows[:, None] < N)


def flash_attn_gqa_sw_softcap(q, k, v, window_size=128, softcap=30.0):
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if not math.isfinite(softcap) or softcap <= 0:
        raise ValueError("softcap must be finite and positive")

    batch, query_heads, length, head_dim = q.shape
    output = torch.empty_like(q, memory_format=torch.contiguous_format)
    block_q = 32
    block_k = 32

    with torch.cuda.device(q.device):
        _flash_attn_gqa_sw_softcap_kernel[
            (triton.cdiv(length, block_q), batch * query_heads)
        ](
            q, k, v, output,
            length, query_heads, k.shape[1], min(window_size, length),
            float(softcap), block_q, block_k, head_dim,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output
