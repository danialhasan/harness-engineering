import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _paged_attention(
    Q, K, V, KScale, VScale, Table, Length, Partial, Stats,
    B: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr,
    G: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
    CAPACITY: tl.constexpr, SPLITS: tl.constexpr, LOG2_SCALE: tl.constexpr,
    QB: tl.constexpr, QH: tl.constexpr, QD: tl.constexpr,
    KP: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr, KD: tl.constexpr,
    VP: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr, VD: tl.constexpr,
    KSP: tl.constexpr, KSH: tl.constexpr,
    VSP: tl.constexpr, VSH: tl.constexpr,
    TB: tl.constexpr, TP: tl.constexpr, LB: tl.constexpr,
    BG: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
):
    pid = tl.program_id(0)
    kv_head = pid % HKV
    split = (pid // HKV) % SPLITS
    batch = pid // (HKV * SPLITS)
    length = tl.minimum(
        tl.load(Length + batch * LB, mask=batch < B, other=0), CAPACITY
    )
    start = split * BT

    if (start < length) | (SPLITS == 1):
        group = tl.arange(0, BG)
        dim = tl.arange(0, BD)
        token = start + tl.arange(0, BT)
        head = kv_head * G + group
        row_valid = (batch < B) & (group < G) & (head < HQ)
        token_valid = (batch < B) & (token < length)
        feature_valid = dim < D

        q = tl.load(
            Q + batch.to(tl.int64) * QB + head[:, None] * QH + dim[None, :] * QD,
            mask=row_valid[:, None] & feature_valid[None, :],
            other=0,
        ).to(tl.bfloat16)

        page = tl.load(
            Table + batch.to(tl.int64) * TB + (token // PS) * TP,
            mask=token_valid,
            other=0,
        ).to(tl.int64)
        slot = token % PS
        k_base = page * KP + slot * KT + kv_head * KH
        v_base = page * VP + slot * VT + kv_head * VH
        cache_mask = token_valid[:, None] & feature_valid[None, :]

        k = tl.load(
            K + k_base[:, None] + dim[None, :] * KD,
            mask=cache_mask, other=0, cache_modifier=".cg",
        )
        v = tl.load(
            V + v_base[:, None] + dim[None, :] * VD,
            mask=cache_mask, other=0, cache_modifier=".cg",
        )
        ks = tl.load(
            KScale + page * KSP + kv_head * KSH, mask=token_valid, other=0
        ).to(tl.float32)
        vs = tl.load(
            VScale + page * VSP + kv_head * VSH, mask=token_valid, other=0
        ).to(tl.float32)

        # Every INT8 key is exactly representable in BF16. All queries in
        # the group share this key tile and its per-page scales.
        scores = tl.dot(q, tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32)
        scores = scores * (ks * LOG2_SCALE)[None, :]
        scores = tl.where(token_valid[None, :], scores, -float("inf"))
        maximum = tl.max(scores, axis=1)
        weights = tl.where(
            token_valid[None, :], tl.exp2(scores - maximum[:, None]), 0.0
        )
        denominator = tl.sum(weights, axis=1)

        # Fold each page's value scale into the weights. A common factor
        # keeps small FP16 scales from underflowing during the tensor product.
        unit = tl.maximum(tl.max(tl.abs(vs), axis=0), 5.960464477539063e-8)
        scaled_weights = weights * (vs * (1.0 / unit))[None, :]
        numerator = tl.dot(
            scaled_weights.to(tl.float16), v.to(tl.float16), out_dtype=tl.float32
        ) * unit

        row = batch.to(tl.int64) * HQ + head
        if SPLITS == 1:
            result = numerator / denominator[:, None]
        else:
            stat_offset = row * (2 * SPLITS) + split
            tl.store(Stats + stat_offset, maximum, mask=row_valid)
            tl.store(Stats + stat_offset + SPLITS, denominator, mask=row_valid)
            result = numerator

        tl.store(
            Partial + ((row * SPLITS + split) * D)[:, None] + dim[None, :],
            result,
            mask=row_valid[:, None] & feature_valid[None, :],
        )


@triton.jit
def _merge_attention(
    Partial, Stats, Length, Out,
    B: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr,
    CAPACITY: tl.constexpr, SPLITS: tl.constexpr, LB: tl.constexpr,
    BT: tl.constexpr, BS: tl.constexpr, BD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // HQ
    split = tl.arange(0, BS)
    dim = tl.arange(0, BD)
    length = tl.minimum(
        tl.load(Length + batch * LB, mask=batch < B, other=0), CAPACITY
    )
    valid = (batch < B) & (split < SPLITS) & (split * BT < length)

    stat_offset = row * (2 * SPLITS) + split
    maxima = tl.load(Stats + stat_offset, mask=valid, other=-float("inf"))
    denominators = tl.load(Stats + stat_offset + SPLITS, mask=valid, other=0)
    factors = tl.where(valid, tl.exp2(maxima - tl.max(maxima, axis=0)), 0.0)
    denominator = tl.sum(denominators * factors, axis=0)

    numerators = tl.load(
        Partial + ((row * SPLITS + split) * D)[:, None] + dim[None, :],
        mask=valid[:, None] & (dim[None, :] < D),
        other=0,
    )
    result = tl.sum(numerators * factors[:, None], axis=0) / denominator
    tl.store(Out + row * D + dim, result, mask=(batch < B) & (dim < D))


class ModelNew(nn.Module):
    def __init__(self, n_q_heads, n_kv_heads, head_dim, page_size):
        super().__init__()
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.sm_scale = 1.0 / math.sqrt(head_dim)

    def forward(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens):
        b, hq, d = q.shape
        hkv = self.n_kv_heads
        g = hq // hkv
        capacity = block_table.shape[1] * self.page_size
        out = torch.empty((b, hq, d), device=q.device, dtype=torch.bfloat16)
        if b == 0:
            return out
        if capacity == 0:
            return out.zero_()

        if capacity <= 128:
            tile = max(16, triton.next_power_of_2(capacity))
        elif b * hkv < 64:
            tile = 32
        elif b * hkv < 256:
            tile = 64
        else:
            tile = 128

        splits = triton.cdiv(capacity, tile)
        block_d = max(16, triton.next_power_of_2(d))
        block_g = max(16, triton.next_power_of_2(g))
        if splits == 1:
            partial = stats = out
        else:
            partial = torch.empty(
                (b, hq, splits, d), device=q.device, dtype=torch.float32
            )
            stats = torch.empty(
                (b, hq, 2, splits), device=q.device, dtype=torch.float32
            )

        _paged_attention[(b * hkv * splits,)](
            q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens,
            partial, stats,
            b, hq, hkv, g, d, self.page_size, capacity, splits,
            self.sm_scale * 1.4426950408889634,
            *q.stride(), *k_cache.stride(), *v_cache.stride(),
            *k_scale.stride(), *v_scale.stride(), *block_table.stride(),
            seq_lens.stride(0), block_g, tile, block_d,
            num_warps=4, num_stages=1,
        )
        if splits > 1:
            _merge_attention[(b * hq,)](
                partial, stats, seq_lens, out, b, hq, d, capacity, splits,
                seq_lens.stride(0), tile, triton.next_power_of_2(splits), block_d,
                num_warps=4,
            )
        return out
