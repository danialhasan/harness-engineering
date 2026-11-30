import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _paged_gqa_decode_splitk_tc_kernel(
    Q_ptr,
    KCache_ptr,
    VCache_ptr,
    KScale_ptr,
    VScale_ptr,
    BlockTable_ptr,
    SeqLens_ptr,
    PartialOut_ptr,
    PartialM_ptr,
    PartialL_ptr,
    stride_qb,
    stride_qh,
    stride_qd,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd,
    stride_sc_p,
    stride_sc_h,
    stride_bt_b,
    stride_bt_p,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_pod,
    stride_pmb,
    stride_pmh,
    stride_pms,
    sm_scale,
    g_heads,
    head_dim,
    page_size,
    max_pages_per_seq,
    PAGES_PER_SPLIT: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_idx = tl.program_id(0)
    hkv_idx = tl.program_id(1)
    split_idx = tl.program_id(2)

    seq_len = tl.load(SeqLens_ptr + b_idx).to(tl.int32)
    num_valid_pages = (seq_len + page_size - 1) // page_size
    p_start = split_idx * PAGES_PER_SPLIT
    p_end = tl.minimum(num_valid_pages, p_start + PAGES_PER_SPLIT)

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < g_heads
    hq_indices = hkv_idx * g_heads + offs_g

    if p_start >= p_end:
        pm_ptrs = PartialM_ptr + b_idx * stride_pmb + hq_indices * stride_pmh + split_idx * stride_pms
        pl_ptrs = PartialL_ptr + b_idx * stride_pmb + hq_indices * stride_pmh + split_idx * stride_pms
        tl.store(pm_ptrs, -float("inf"), mask=mask_g)
        tl.store(pl_ptrs, 0.0, mask=mask_g)
        return

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim

    # Load all g_heads queries sharing this KV head into a (BLOCK_G, BLOCK_D) tile
    q_ptrs = Q_ptr + b_idx * stride_qb + hq_indices[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_tile = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0).to(tl.bfloat16)

    m_i = tl.full([BLOCK_G], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)

    qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2)
    offs_p = tl.arange(0, BLOCK_P)
    mask_p_base = offs_p < page_size

    bt_row_ptr = BlockTable_ptr + b_idx * stride_bt_b

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(bt_row_ptr + p_idx * stride_bt_p, mask=p_idx < max_pages_per_seq, other=0).to(tl.int64)
        k_s = tl.load(KScale_ptr + phys_page * stride_sc_p + hkv_idx * stride_sc_h).to(tl.float32)
        v_s = tl.load(VScale_ptr + phys_page * stride_sc_p + hkv_idx * stride_sc_h).to(tl.float32)

        kv_offset = phys_page * stride_kp + hkv_idx * stride_kh + offs_p[:, None] * stride_ks + offs_d[None, :] * stride_kd
        token_pos = p_idx * page_size + offs_p
        valid_tok = mask_p_base & (token_pos < seq_len)

        # INT8 values in [-127, 127] convert losslessly to BF16
        k_page = tl.load(KCache_ptr + kv_offset, mask=valid_tok[:, None] & mask_d[None, :], other=0).to(tl.bfloat16)
        qk = tl.dot(q_tile, tl.trans(k_page)) * (k_s * qk_scale)
        qk = tl.where(mask_g[:, None] & valid_tok[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.math.exp2(m_i - m_ij_safe)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]

        v_page = tl.load(VCache_ptr + kv_offset, mask=valid_tok[:, None] & mask_d[None, :], other=0).to(tl.bfloat16)
        acc += tl.dot(p.to(tl.bfloat16), v_page) * v_s
        m_i = m_ij

    po_ptrs = (
        PartialOut_ptr
        + b_idx * stride_pob
        + hq_indices[:, None] * stride_poh
        + split_idx * stride_pos
        + offs_d[None, :] * stride_pod
    )
    tl.store(po_ptrs, acc, mask=mask_g[:, None] & mask_d[None, :])

    pm_ptrs = PartialM_ptr + b_idx * stride_pmb + hq_indices * stride_pmh + split_idx * stride_pms
    pl_ptrs = PartialL_ptr + b_idx * stride_pmb + hq_indices * stride_pmh + split_idx * stride_pms
    tl.store(pm_ptrs, m_i, mask=mask_g)
    tl.store(pl_ptrs, l_i, mask=mask_g)


@triton.jit
def _paged_gqa_decode_splitk_reduce_kernel(
    PartialOut_ptr,
    PartialM_ptr,
    PartialL_ptr,
    Out_ptr,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_pod,
    stride_pmb,
    stride_pmh,
    stride_pms,
    stride_ob,
    stride_oh,
    stride_od,
    num_splits,
    head_dim,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b_idx = tl.program_id(0)
    hq_idx = tl.program_id(1)

    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < num_splits
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < head_dim

    pm_base = PartialM_ptr + b_idx * stride_pmb + hq_idx * stride_pmh
    pl_base = PartialL_ptr + b_idx * stride_pmb + hq_idx * stride_pmh

    m_s = tl.load(pm_base + offs_s * stride_pms, mask=mask_s, other=-float("inf"))
    l_s = tl.load(pl_base + offs_s * stride_pms, mask=mask_s, other=0.0)

    m_max = tl.max(m_s, axis=0)
    m_max_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    scale_s = tl.where(mask_s & (l_s > 0.0), tl.math.exp2(m_s - m_max_safe), 0.0)
    l_total = tl.sum(l_s * scale_s, axis=0)

    po_base = PartialOut_ptr + b_idx * stride_pob + hq_idx * stride_poh
    po_ptrs = po_base + offs_s[:, None] * stride_pos + offs_d[None, :] * stride_pod
    po = tl.load(po_ptrs, mask=mask_s[:, None] & mask_d[None, :], other=0.0)

    acc = tl.sum(po * scale_s[:, None], axis=0)
    out = (acc / tl.where(l_total > 0.0, l_total, 1.0)).to(tl.bfloat16)

    out_ptrs = Out_ptr + b_idx * stride_ob + hq_idx * stride_oh + offs_d * stride_od
    tl.store(out_ptrs, out, mask=mask_d)


class ModelNew(nn.Module):
    """
    Optimized Paged INT8 KV-Cache GQA Decode for NVIDIA H100.
    1. Groups all g = n_q_heads // n_kv_heads query heads into a single Tensor Core tile
       so each INT8 KV page is fetched from HBM only once per KV head (4x memory bandwidth reduction).
    2. Uses Split-K Flash-Decoding across page chunks to saturate all 132 H100 SMs and immediately
       skip out-of-range page splits for shorter sequences in the batch.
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

        PAGES_PER_SPLIT = 16
        num_splits = triton.cdiv(max_pages, PAGES_PER_SPLIT)

        partial_out = torch.empty((b, hq, num_splits, d), device=q.device, dtype=torch.float32)
        partial_m = torch.empty((b, hq, num_splits), device=q.device, dtype=torch.float32)
        partial_l = torch.empty((b, hq, num_splits), device=q.device, dtype=torch.float32)
        out = torch.empty_like(q)

        BLOCK_G = max(16, triton.next_power_of_2(g))
        BLOCK_P = max(16, triton.next_power_of_2(ps))
        BLOCK_D = max(16, triton.next_power_of_2(d))

        grid_split = (b, hkv, num_splits)
        _paged_gqa_decode_splitk_tc_kernel[grid_split](
            q,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            block_table,
            seq_lens,
            partial_out,
            partial_m,
            partial_l,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            k_scale.stride(0),
            k_scale.stride(1),
            block_table.stride(0),
            block_table.stride(1),
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_m.stride(0),
            partial_m.stride(1),
            partial_m.stride(2),
            self.sm_scale,
            g,
            d,
            ps,
            max_pages,
            PAGES_PER_SPLIT=PAGES_PER_SPLIT,
            BLOCK_G=BLOCK_G,
            BLOCK_P=BLOCK_P,
            BLOCK_D=BLOCK_D,
            num_warps=4,
            num_stages=2,
        )

        BLOCK_S = max(16, triton.next_power_of_2(num_splits))
        grid_reduce = (b, hq)
        _paged_gqa_decode_splitk_reduce_kernel[grid_reduce](
            partial_out,
            partial_m,
            partial_l,
            out,
            partial_out.stride(0),
            partial_out.stride(1),
            partial_out.stride(2),
            partial_out.stride(3),
            partial_m.stride(0),
            partial_m.stride(1),
            partial_m.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            num_splits,
            d,
            BLOCK_S=BLOCK_S,
            BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        return out
