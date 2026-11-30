import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=2, num_stages=2),
        triton.Config({}, num_warps=2, num_stages=1),
    ],
    key=["G", "PAGE_SIZE", "HEAD_DIM", "DIRECT_OUT"],
)
@triton.jit
def _paged_gqa_int8_stage1_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    bt_ptr,
    seq_lens_ptr,
    mid_o_ptr,
    mid_lse_ptr,
    out_ptr,
    sm_scale,
    max_pages,
    pages_per_split,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_vd,
    stride_ksp,
    stride_ksh,
    stride_vsp,
    stride_vsh,
    stride_btb,
    stride_btp,
    stride_sl,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod,
    stride_mlb,
    stride_mlh,
    stride_mls,
    stride_ob,
    stride_oh,
    stride_od,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_PS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DIRECT_OUT: tl.constexpr,
):
    b = tl.program_id(0)
    hkv = tl.program_id(1)
    split_id = tl.program_id(2)

    b64 = b.to(tl.int64)
    hkv64 = hkv.to(tl.int64)
    split64 = split_id.to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + b64 * stride_sl).to(tl.int32)
    num_pages_seq = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    num_pages_seq = tl.minimum(num_pages_seq, max_pages)

    page_start = split_id * pages_per_split
    if page_start >= num_pages_seq:
        if DIRECT_OUT:
            offs_g = tl.arange(0, BLOCK_G)
            offs_d = tl.arange(0, BLOCK_D)
            g_mask = offs_g < G
            d_mask = offs_d < HEAD_DIM
            hq_offs = hkv * G + offs_g
            o_ptrs = (
                out_ptr
                + b64 * stride_ob
                + hq_offs[:, None].to(tl.int64) * stride_oh
                + offs_d[None, :].to(tl.int64) * stride_od
            )
            zeros = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.bfloat16)
            tl.store(o_ptrs, zeros, mask=g_mask[:, None] & d_mask[None, :])
        return

    page_end = tl.minimum(page_start + pages_per_split, num_pages_seq)

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_D)
    offs_ps = tl.arange(0, BLOCK_PS)
    g_mask = offs_g < G
    d_mask = offs_d < HEAD_DIM
    ps_valid = offs_ps < PAGE_SIZE

    hq_offs = hkv * G + offs_g
    q_ptrs = (
        q_ptr
        + b64 * stride_qb
        + hq_offs[:, None].to(tl.int64) * stride_qh
        + offs_d[None, :].to(tl.int64) * stride_qd
    )
    q = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0).to(tl.bfloat16)

    m_i = tl.full([BLOCK_G], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)

    qk_log2_scale = sm_scale * 1.4426950408889634
    bt_base = bt_ptr + b64 * stride_btb
    k_base = (
        k_cache_ptr
        + hkv64 * stride_kh
        + offs_ps[:, None].to(tl.int64) * stride_ks
        + offs_d[None, :].to(tl.int64) * stride_kd
    )
    v_base = (
        v_cache_ptr
        + hkv64 * stride_vh
        + offs_ps[:, None].to(tl.int64) * stride_vs
        + offs_d[None, :].to(tl.int64) * stride_vd
    )
    ks_base = k_scale_ptr + hkv64 * stride_ksh
    vs_base = v_scale_ptr + hkv64 * stride_vsh
    kv_mask = ps_valid[:, None] & d_mask[None, :]

    for page_idx in range(page_start, page_end):
        phys_page = tl.load(bt_base + page_idx * stride_btp).to(tl.int64)
        k_i8 = tl.load(k_base + phys_page * stride_kp, mask=kv_mask, other=0)
        k_sc = tl.load(ks_base + phys_page * stride_ksp).to(tl.float32)
        k_bf16 = k_i8.to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k_bf16)) * (k_sc * qk_log2_scale)
        tok_pos = page_idx * PAGE_SIZE + offs_ps
        tok_mask = ps_valid & (tok_pos < seq_len)
        qk = tl.where(tok_mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_i8 = tl.load(v_base + phys_page * stride_vp, mask=kv_mask, other=0)
        v_sc = tl.load(vs_base + phys_page * stride_vsp).to(tl.float32)
        v_bf16 = v_i8.to(tl.bfloat16)

        acc = acc * alpha[:, None] + v_sc * tl.dot(p.to(tl.bfloat16), v_bf16)
        m_i = m_new

    o_norm = acc / l_i[:, None]
    if DIRECT_OUT:
        o_ptrs = (
            out_ptr
            + b64 * stride_ob
            + hq_offs[:, None].to(tl.int64) * stride_oh
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        tl.store(o_ptrs, o_norm.to(tl.bfloat16), mask=g_mask[:, None] & d_mask[None, :])
    else:
        mo_ptrs = (
            mid_o_ptr
            + b64 * stride_mob
            + hq_offs[:, None].to(tl.int64) * stride_moh
            + split64 * stride_mos
            + offs_d[None, :].to(tl.int64) * stride_mod
        )
        tl.store(mo_ptrs, o_norm, mask=g_mask[:, None] & d_mask[None, :])
        lse = m_i * 0.6931471805599453 + tl.log(l_i)
        ml_ptrs = (
            mid_lse_ptr
            + b64 * stride_mlb
            + hq_offs.to(tl.int64) * stride_mlh
            + split64 * stride_mls
        )
        tl.store(ml_ptrs, lse, mask=g_mask)


@triton.jit
def _paged_gqa_int8_stage2_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    seq_lens_ptr,
    out_ptr,
    max_pages,
    pages_per_split,
    stride_sl,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod,
    stride_mlb,
    stride_mlh,
    stride_mls,
    stride_ob,
    stride_oh,
    stride_od,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    hq = tl.program_id(1).to(tl.int64)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HEAD_DIM
    o_ptrs = out_ptr + b * stride_ob + hq * stride_oh + offs_d.to(tl.int64) * stride_od

    seq_len = tl.load(seq_lens_ptr + b * stride_sl).to(tl.int32)
    num_pages_seq = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    num_pages_seq = tl.minimum(num_pages_seq, max_pages)
    num_active = (num_pages_seq + pages_per_split - 1) // pages_per_split

    if num_active <= 0:
        tl.store(o_ptrs, tl.zeros([BLOCK_D], dtype=tl.bfloat16), mask=d_mask)
        return

    offs_s = tl.arange(0, BLOCK_S)
    s_mask = offs_s < num_active

    ml_ptrs = mid_lse_ptr + b * stride_mlb + hq * stride_mlh + offs_s.to(tl.int64) * stride_mls
    lse = tl.load(ml_ptrs, mask=s_mask, other=float("-inf"))
    max_lse = tl.max(lse, axis=0)
    w = tl.where(s_mask, tl.exp(lse - max_lse), 0.0)
    sum_w = tl.sum(w, axis=0)

    mo_ptrs = (
        mid_o_ptr
        + b * stride_mob
        + hq * stride_moh
        + offs_s[:, None].to(tl.int64) * stride_mos
        + offs_d[None, :].to(tl.int64) * stride_mod
    )
    o = tl.load(mo_ptrs, mask=s_mask[:, None] & d_mask[None, :], other=0.0)
    acc = tl.sum(o * w[:, None], axis=0)
    out = (acc / sum_w).to(tl.bfloat16)
    tl.store(o_ptrs, out, mask=d_mask)


class ModelNew(nn.Module):
    """
    FlashDecoding Split-K paged INT8 KV-cache GQA decode kernel.
    Shares each INT8 K/V page load across all G query heads per KV head,
    defers scalar per-page k_scale/v_scale scaling across the dot products,
    and load-balances variable-length sequences (128..4096) across all 132 H100 SMs
    with zero CPU-GPU synchronization.
    """

    def __init__(self, n_q_heads, n_kv_heads, head_dim, page_size):
        super(ModelNew, self).__init__()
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
        ps = self.page_size
        max_pages = block_table.shape[1]

        if b == 0:
            return torch.empty_like(q)
        if max_pages == 0:
            return torch.zeros_like(q)

        if q.stride(-1) != 1:
            q = q.contiguous()

        out = torch.empty((b, hq, d), device=q.device, dtype=torch.bfloat16)

        bh = b * hkv
        if max_pages <= 16 and bh >= 256:
            num_splits = 1
            pages_per_split = max_pages
        else:
            target_splits = max(1, min(64, (4096 + bh - 1) // bh))
            pages_per_split = max(4, (max_pages + target_splits - 1) // target_splits)
            num_splits = (max_pages + pages_per_split - 1) // pages_per_split

        block_g = max(16, triton.next_power_of_2(g))
        block_ps = max(16, triton.next_power_of_2(ps))
        block_d = max(16, triton.next_power_of_2(d))

        if num_splits == 1:
            _paged_gqa_int8_stage1_kernel[(b, hkv, 1)](
                q,
                k_cache,
                v_cache,
                k_scale,
                v_scale,
                block_table,
                seq_lens,
                out,
                out,
                out,
                self.sm_scale,
                max_pages,
                pages_per_split,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k_cache.stride(0),
                k_cache.stride(1),
                k_cache.stride(2),
                k_cache.stride(3),
                v_cache.stride(0),
                v_cache.stride(1),
                v_cache.stride(2),
                v_cache.stride(3),
                k_scale.stride(0),
                k_scale.stride(1),
                v_scale.stride(0),
                v_scale.stride(1),
                block_table.stride(0),
                block_table.stride(1),
                seq_lens.stride(0),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                G=g,
                PAGE_SIZE=ps,
                HEAD_DIM=d,
                BLOCK_G=block_g,
                BLOCK_PS=block_ps,
                BLOCK_D=block_d,
                DIRECT_OUT=True,
            )
            return out if q.dtype == torch.bfloat16 else out.to(q.dtype)

        mid_o = torch.empty((b, hq, num_splits, d), device=q.device, dtype=torch.float32)
        mid_lse = torch.empty((b, hq, num_splits), device=q.device, dtype=torch.float32)

        _paged_gqa_int8_stage1_kernel[(b, hkv, num_splits)](
            q,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            block_table,
            seq_lens,
            mid_o,
            mid_lse,
            out,
            self.sm_scale,
            max_pages,
            pages_per_split,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            k_scale.stride(0),
            k_scale.stride(1),
            v_scale.stride(0),
            v_scale.stride(1),
            block_table.stride(0),
            block_table.stride(1),
            seq_lens.stride(0),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
            mid_o.stride(3),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            G=g,
            PAGE_SIZE=ps,
            HEAD_DIM=d,
            BLOCK_G=block_g,
            BLOCK_PS=block_ps,
            BLOCK_D=block_d,
            DIRECT_OUT=False,
        )

        block_s = triton.next_power_of_2(num_splits)
        _paged_gqa_int8_stage2_kernel[(b, hq)](
            mid_o,
            mid_lse,
            seq_lens,
            out,
            max_pages,
            pages_per_split,
            seq_lens.stride(0),
            mid_o.stride(0),
            mid_o.stride(1),
            mid_o.stride(2),
            mid_o.stride(3),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            PAGE_SIZE=ps,
            HEAD_DIM=d,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4 if block_s >= 16 else 2,
        )
        return out if q.dtype == torch.bfloat16 else out.to(q.dtype)
