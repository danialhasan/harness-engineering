import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# The split arithmetic and indexing were checked with a CPU emulation.
# CUDA compilation and H100 throughput remain unverified.


@triton.jit
def _repeat_pages(x, TILE: tl.constexpr, REPEAT: tl.constexpr):
    expanded = tl.broadcast_to(x[:, None], (TILE // REPEAT, REPEAT))
    return tl.reshape(expanded, (TILE,))


@triton.jit
def _decode_tiles(
    Q, K, V, KScale, VScale, Table, Lengths, Partial, Stats, Out,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    KS_STRIDES: tl.constexpr,
    VS_STRIDES: tl.constexpr,
    TABLE_STRIDES: tl.constexpr,
    LENGTH_STRIDE: tl.constexpr,
    BATCH: tl.constexpr,
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MAX_PAGES: tl.constexpr,
    LOG2_SCALE: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    REPEAT: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    sequence = tl.program_id(1)
    work = tl.program_id(0)
    kv_head = work % HKV
    split = work // HKV
    start = split * TILE
    length = tl.load(
        Lengths + sequence * LENGTH_STRIDE, sequence < BATCH, other=0
    )
    length = tl.minimum(length, MAX_PAGES * PAGE_SIZE)

    g = tl.arange(0, BLOCK_G)
    d = tl.arange(0, BLOCK_D)
    heads = kv_head * GROUP + g
    rows = g < GROUP
    matrix_mask = rows[:, None] & (d[None, :] < D)
    head_offsets = sequence * HQ + heads

    if start < length:
        tokens = start + tl.arange(0, TILE)
        page_tokens = start + tl.arange(0, TILE // REPEAT) * REPEAT
        page_slots = page_tokens // PAGE_SIZE
        page_mask = (page_tokens < length) & (page_slots < MAX_PAGES)
        physical = tl.load(
            Table + sequence * TABLE_STRIDES[0] + page_slots * TABLE_STRIDES[1],
            page_mask,
            other=0,
        ).to(tl.int64)
        key_scale = tl.load(
            KScale + physical * KS_STRIDES[0] + kv_head * KS_STRIDES[1],
            page_mask,
            other=0,
        ).to(tl.float32)
        value_scale = tl.load(
            VScale + physical * VS_STRIDES[0] + kv_head * VS_STRIDES[1],
            page_mask,
            other=0,
        ).to(tl.float32)

        pages = _repeat_pages(physical, TILE, REPEAT)
        within_page = tokens % PAGE_SIZE
        valid = tokens < length
        kv_mask = valid[:, None] & (d[None, :] < D)
        key_rows = (
            pages * K_STRIDES[0] + within_page * K_STRIDES[1] + kv_head * K_STRIDES[2]
        )
        value_rows = (
            pages * V_STRIDES[0] + within_page * V_STRIDES[1] + kv_head * V_STRIDES[2]
        )
        q_offsets = (
            sequence * Q_STRIDES[0]
            + heads[:, None] * Q_STRIDES[1]
            + d[None, :] * Q_STRIDES[2]
        )
        q = tl.load(Q + q_offsets, matrix_mask, other=0).to(tl.bfloat16)
        k = tl.load(
            K + key_rows[:, None] + d[None, :] * K_STRIDES[3],
            kv_mask,
            other=0,
            cache_modifier=".cg",
        )
        v = tl.load(
            V + value_rows[:, None] + d[None, :] * V_STRIDES[3],
            kv_mask,
            other=0,
            cache_modifier=".cg",
        )

        # Each key scale is constant over the inner product.
        logits = tl.dot(q, tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32)
        key_multiplier = _repeat_pages(key_scale * LOG2_SCALE, TILE, REPEAT)
        logits = tl.where(
            valid[None, :], logits * key_multiplier[None, :], -float("inf")
        )
        maximum = tl.max(logits, axis=1)
        p = tl.exp2(logits - maximum[:, None])
        mass = tl.sum(p, axis=1)

        # Normalizing the value scales bounds each partial by 128 * TILE,
        # so FP16 scratch can hold the result even for large page scales.
        peak = tl.max(tl.abs(value_scale), axis=0)
        safe_peak = tl.where(peak > 0.0, peak, 1.0)
        value_multiplier = _repeat_pages(value_scale / safe_peak, TILE, REPEAT)
        weights = (p * value_multiplier[None, :]).to(tl.float16)
        value_sum = tl.dot(weights, v.to(tl.float16), out_dtype=tl.float32)

        if SPLITS == 1:
            result = value_sum * (peak / mass)[:, None]
            tl.store(Out + head_offsets[:, None] * D + d[None, :], result, matrix_mask)
        else:
            partial_offsets = (head_offsets * SPLITS + split) * D
            tl.store(
                Partial + partial_offsets[:, None] + d[None, :], value_sum, matrix_mask
            )
            stats_offsets = head_offsets * (3 * SPLITS) + split
            tl.store(Stats + stats_offsets, maximum, rows)
            tl.store(Stats + stats_offsets + SPLITS, mass, rows)
            tl.store(Stats + stats_offsets + 2 * SPLITS, peak, rows)
    else:
        if SPLITS == 1:
            tl.store(
                Out + head_offsets[:, None] * D + d[None, :], float("nan"), matrix_mask
            )


@triton.jit
def _merge_tiles(
    Partial, Stats, Lengths, Out,
    LENGTH_STRIDE: tl.constexpr,
    BATCH: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    sequence = tl.program_id(1)
    head = sequence * HQ + tl.program_id(0)
    length = tl.load(
        Lengths + sequence * LENGTH_STRIDE, sequence < BATCH, other=0
    )
    splits = tl.arange(0, BLOCK_S)
    d = tl.arange(0, BLOCK_D)
    active = (splits < SPLITS) & (splits * TILE < length)

    stats_offsets = head * (3 * SPLITS) + splits
    maxima = tl.load(Stats + stats_offsets, active, other=-float("inf"))
    masses = tl.load(Stats + stats_offsets + SPLITS, active, other=0.0)
    peaks = tl.load(Stats + stats_offsets + 2 * SPLITS, active, other=0.0)
    largest = tl.max(maxima, axis=0)
    correction = tl.exp2(tl.where(active, maxima - largest, -float("inf")))

    partial_offsets = ((head * SPLITS + splits) * D)[:, None] + d[None, :]
    partials = tl.load(
        Partial + partial_offsets,
        active[:, None] & (d[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    numerator = tl.sum(partials * (correction * peaks)[:, None], axis=0)
    denominator = tl.sum(masses * correction, axis=0)
    result = tl.where(length > 0, numerator / denominator, float("nan"))
    tl.store(Out + head * D + d, result, d < D)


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
        batch, query_heads, head_dim = q.shape
        max_pages = block_table.shape[1]
        if max_pages == 0:
            return torch.zeros(q.shape, device=q.device, dtype=torch.bfloat16)

        out = torch.empty(q.shape, device=q.device, dtype=torch.bfloat16)
        if batch == 0 or query_heads == 0:
            return out

        group = query_heads // self.n_kv_heads
        capacity = max_pages * self.page_size
        tile = 64 if batch < 16 or capacity <= 64 else 128
        splits = triton.cdiv(capacity, tile)
        repeat = self.page_size if tile % self.page_size == 0 else 1
        block_d = max(16, triton.next_power_of_2(head_dim))

        if splits == 1:
            partial, stats = out, out
        else:
            partial = torch.empty(
                (batch, query_heads, splits, head_dim), device=q.device, dtype=torch.float16
            )
            stats = torch.empty(
                (batch, query_heads, 3, splits), device=q.device, dtype=torch.float32
            )

        with torch.cuda.device(q.device):
            _decode_tiles[(splits * self.n_kv_heads, batch)](
                q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens,
                partial, stats, out,
                Q_STRIDES=q.stride(),
                K_STRIDES=k_cache.stride(),
                V_STRIDES=v_cache.stride(),
                KS_STRIDES=k_scale.stride(),
                VS_STRIDES=v_scale.stride(),
                TABLE_STRIDES=block_table.stride(),
                LENGTH_STRIDE=seq_lens.stride(0),
                BATCH=batch,
                HQ=query_heads,
                HKV=self.n_kv_heads,
                GROUP=group,
                D=head_dim,
                PAGE_SIZE=self.page_size,
                MAX_PAGES=max_pages,
                LOG2_SCALE=self.sm_scale * math.log2(math.e),
                SPLITS=splits,
                TILE=tile,
                REPEAT=repeat,
                BLOCK_G=max(16, triton.next_power_of_2(group)),
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=1,
            )
            if splits > 1:
                _merge_tiles[(query_heads, batch)](
                    partial, stats, seq_lens, out,
                    LENGTH_STRIDE=seq_lens.stride(0),
                    BATCH=batch,
                    HQ=query_heads,
                    D=head_dim,
                    SPLITS=splits,
                    TILE=tile,
                    BLOCK_S=triton.next_power_of_2(splits),
                    BLOCK_D=block_d,
                    num_warps=4,
                )
        return out
