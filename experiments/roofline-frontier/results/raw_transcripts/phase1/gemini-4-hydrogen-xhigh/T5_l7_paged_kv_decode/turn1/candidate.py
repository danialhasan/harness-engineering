import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["G_PAD", "PAGE_SIZE_PAD", "HEAD_DIM_PAD", "IS_SINGLE_SPLIT"],
)
@triton.jit
def _paged_gqa_decode_stage1_kernel(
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
    stride_qb,
    stride_qh,
    stride_qd: tl.constexpr,
    stride_kp,
    stride_ks,
    stride_kh,
    stride_kd: tl.constexpr,
    stride_vp,
    stride_vs,
    stride_vh,
    stride_vd: tl.constexpr,
    stride_ksp,
    stride_ksh,
    stride_vsp,
    stride_vsh,
    stride_btb,
    stride_btp,
    stride_seq,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod: tl.constexpr,
    stride_mlb,
    stride_mlh,
    stride_mls,
    stride_ob,
    stride_oh,
    stride_od: tl.constexpr,
    max_pages,
    pages_per_split,
    sm_scale,
    G: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    G_PAD: tl.constexpr,
    PAGE_SIZE_PAD: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    IS_SINGLE_SPLIT: tl.constexpr,
    OUT_DTYPE_CODE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_hkv = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2)

    seq_len = tl.load(seq_lens_ptr + pid_b * stride_seq)
    num_valid_pages = tl.minimum(tl.cdiv(seq_len, PAGE_SIZE), max_pages)
    start_page = split_id * pages_per_split

    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, HEAD_DIM_PAD)
    g_mask = offs_g < G
    d_mask = offs_d < HEAD_DIM

    if start_page >= num_valid_pages:
        if IS_SINGLE_SPLIT:
            out_ptrs = (
                out_ptr
                + pid_b * stride_ob
                + (pid_hkv * G + offs_g[:, None]).to(tl.int64) * stride_oh
                + offs_d[None, :].to(tl.int64) * stride_od
            )
            zeros = tl.zeros((G_PAD, HEAD_DIM_PAD), dtype=tl.float32)
            if OUT_DTYPE_CODE == 0:
                tl.store(out_ptrs, zeros.to(tl.bfloat16), mask=g_mask[:, None] & d_mask[None, :])
            elif OUT_DTYPE_CODE == 1:
                tl.store(out_ptrs, zeros.to(tl.float16), mask=g_mask[:, None] & d_mask[None, :])
            else:
                tl.store(out_ptrs, zeros, mask=g_mask[:, None] & d_mask[None, :])
        return

    end_page = tl.minimum(start_page + pages_per_split, num_valid_pages)

    q_ptrs = (
        q_ptr
        + pid_b * stride_qb
        + (pid_hkv * G + offs_g[:, None]).to(tl.int64) * stride_qh
        + offs_d[None, :].to(tl.int64) * stride_qd
    )
    q_val = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32) * sm_scale

    m_i = tl.full([G_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([G_PAD], dtype=tl.float32)
    acc = tl.zeros([G_PAD, HEAD_DIM_PAD], dtype=tl.float32)

    offs_s = tl.arange(0, PAGE_SIZE_PAD)
    bt_base = bt_ptr + pid_b * stride_btb

    for p_idx in range(start_page, end_page):
        phys_p = tl.load(bt_base + p_idx * stride_btp).to(tl.int64)

        tok_offs = p_idx * PAGE_SIZE + offs_s
        s_mask = (offs_s < PAGE_SIZE) & (tok_offs < seq_len)
        kv_mask = s_mask[:, None] & d_mask[None, :]

        k_ptrs = (
            k_cache_ptr
            + phys_p * stride_kp
            + pid_hkv * stride_kh
            + offs_s[:, None].to(tl.int64) * stride_ks
            + offs_d[None, :].to(tl.int64) * stride_kd
        )
        v_ptrs = (
            v_cache_ptr
            + phys_p * stride_vp
            + pid_hkv * stride_vh
            + offs_s[:, None].to(tl.int64) * stride_vs
            + offs_d[None, :].to(tl.int64) * stride_vd
        )

        # Issue both K and V page loads together before dot product to overlap DRAM latency
        k_i8 = tl.load(k_ptrs, mask=kv_mask, other=0)
        v_i8 = tl.load(v_ptrs, mask=kv_mask, other=0)
        ks = tl.load(k_scale_ptr + phys_p * stride_ksp + pid_hkv * stride_ksh).to(tl.float32)
        vs = tl.load(v_scale_ptr + phys_p * stride_vsp + pid_hkv * stride_vsh).to(tl.float32)

        qk = tl.dot(q_val, tl.trans(k_i8.to(tl.float32))) * ks
        qk = tl.where(s_mask[None, :], qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)

        pv = tl.dot(p, v_i8.to(tl.float32)) * vs
        acc = acc * alpha[:, None] + pv
        m_i = m_ij

    acc = acc * (1.0 / l_i[:, None])

    if IS_SINGLE_SPLIT:
        out_ptrs = (
            out_ptr
            + pid_b * stride_ob
            + (pid_hkv * G + offs_g[:, None]).to(tl.int64) * stride_oh
            + offs_d[None, :].to(tl.int64) * stride_od
        )
        if OUT_DTYPE_CODE == 0:
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=g_mask[:, None] & d_mask[None, :])
        elif OUT_DTYPE_CODE == 1:
            tl.store(out_ptrs, acc.to(tl.float16), mask=g_mask[:, None] & d_mask[None, :])
        else:
            tl.store(out_ptrs, acc, mask=g_mask[:, None] & d_mask[None, :])
    else:
        lse = m_i + tl.log(l_i)
        mid_o_ptrs = (
            mid_o_ptr
            + pid_b * stride_mob
            + (pid_hkv * G + offs_g[:, None]).to(tl.int64) * stride_moh
            + split_id.to(tl.int64) * stride_mos
            + offs_d[None, :].to(tl.int64) * stride_mod
        )
        mid_lse_ptrs = (
            mid_lse_ptr
            + pid_b * stride_mlb
            + (pid_hkv * G + offs_g).to(tl.int64) * stride_mlh
            + split_id.to(tl.int64) * stride_mls
        )
        tl.store(mid_o_ptrs, acc, mask=g_mask[:, None] & d_mask[None, :])
        tl.store(mid_lse_ptrs, lse, mask=g_mask)


@triton.jit
def _paged_gqa_decode_stage2_kernel(
    mid_o_ptr,
    mid_lse_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_mob,
    stride_moh,
    stride_mos,
    stride_mod: tl.constexpr,
    stride_mlb,
    stride_mlh,
    stride_mls,
    stride_seq,
    stride_ob,
    stride_oh,
    stride_od: tl.constexpr,
    max_pages,
    pages_per_split,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_PAD: tl.constexpr,
    OUT_DTYPE_CODE: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    pid_hq = tl.program_id(1).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + pid_b * stride_seq)
    num_valid_pages = tl.minimum(tl.cdiv(seq_len, PAGE_SIZE), max_pages)
    num_splits = tl.cdiv(num_valid_pages, pages_per_split)

    offs_d = tl.arange(0, HEAD_DIM_PAD)
    d_mask = offs_d < HEAD_DIM
    out_ptrs = out_ptr + pid_b * stride_ob + pid_hq * stride_oh + offs_d.to(tl.int64) * stride_od

    if num_splits == 0:
        zeros = tl.zeros((HEAD_DIM_PAD,), dtype=tl.float32)
        if OUT_DTYPE_CODE == 0:
            tl.store(out_ptrs, zeros.to(tl.bfloat16), mask=d_mask)
        elif OUT_DTYPE_CODE == 1:
            tl.store(out_ptrs, zeros.to(tl.float16), mask=d_mask)
        else:
            tl.store(out_ptrs, zeros, mask=d_mask)
        return

    m = -float("inf")
    l = 0.0
    acc = tl.zeros((HEAD_DIM_PAD,), dtype=tl.float32)

    mid_o_base = mid_o_ptr + pid_b * stride_mob + pid_hq * stride_moh + offs_d.to(tl.int64) * stride_mod
    mid_lse_base = mid_lse_ptr + pid_b * stride_mlb + pid_hq * stride_mlh

    for s in range(0, num_splits):
        lse_s = tl.load(mid_lse_base + s * stride_mls)
        o_s = tl.load(mid_o_base + s * stride_mos, mask=d_mask, other=0.0)
        m_new = tl.maximum(m, lse_s)
        alpha = tl.exp(m - m_new)
        beta = tl.exp(lse_s - m_new)
        acc = acc * alpha + o_s * beta
        l = l * alpha + beta
        m = m_new

    res = acc * (1.0 / l)
    if OUT_DTYPE_CODE == 0:
        tl.store(out_ptrs, res.to(tl.bfloat16), mask=d_mask)
    elif OUT_DTYPE_CODE == 1:
        tl.store(out_ptrs, res.to(tl.float16), mask=d_mask)
    else:
        tl.store(out_ptrs, res, mask=d_mask)


class ModelNew(nn.Module):
    """
    Split-KV FlashDecoding Triton kernel for grouped-query attention over a non-contiguous
    paged INT8 KV cache with per-(page, kv_head) FP16 scales.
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
        if b == 0:
            return torch.empty_like(q)

        hkv = self.n_kv_heads
        g = hq // hkv
        ps = self.page_size
        max_pages = block_table.shape[1]
        if max_pages == 0:
            return torch.zeros_like(q)

        if q.dtype == torch.bfloat16:
            out_dtype_code = 0
        elif q.dtype == torch.float16:
            out_dtype_code = 1
        else:
            out_dtype_code = 2

        total_kv_heads = b * hkv
        target_ctas = 8192
        desired_splits = max(1, (target_ctas + total_kv_heads - 1) // total_kv_heads)
        if max_pages <= 8:
            pages_per_split = max_pages
        else:
            pages_per_split = (max_pages + desired_splits - 1) // desired_splits
            pages_per_split = min(32, max(4, pages_per_split))
        max_splits = (max_pages + pages_per_split - 1) // pages_per_split

        out = torch.empty((b, hq, d), device=q.device, dtype=q.dtype)

        g_pad = max(16, triton.next_power_of_2(g))
        ps_pad = max(16, triton.next_power_of_2(ps))
        d_pad = max(16, triton.next_power_of_2(d))

        is_single_split = max_splits == 1
        if is_single_split:
            mid_o = out
            mid_lse = seq_lens
            mob, moh, mos, mod = 0, 0, 0, 1
            mlb, mlh, mls = 0, 0, 0
        else:
            mid_o = torch.empty((b, hq, max_splits, d), device=q.device, dtype=torch.float32)
            mid_lse = torch.empty((b, hq, max_splits), device=q.device, dtype=torch.float32)
            mob, moh, mos, mod = mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3)
            mlb, mlh, mls = mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2)

        _paged_gqa_decode_stage1_kernel[(b, hkv, max_splits)](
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
            mob,
            moh,
            mos,
            mod,
            mlb,
            mlh,
            mls,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            max_pages,
            pages_per_split,
            self.sm_scale,
            G=g,
            PAGE_SIZE=ps,
            HEAD_DIM=d,
            G_PAD=g_pad,
            PAGE_SIZE_PAD=ps_pad,
            HEAD_DIM_PAD=d_pad,
            IS_SINGLE_SPLIT=is_single_split,
            OUT_DTYPE_CODE=out_dtype_code,
        )

        if not is_single_split:
            _paged_gqa_decode_stage2_kernel[(b, hq)](
                mid_o,
                mid_lse,
                seq_lens,
                out,
                mob,
                moh,
                mos,
                mod,
                mlb,
                mlh,
                mls,
                seq_lens.stride(0),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                max_pages,
                pages_per_split,
                PAGE_SIZE=ps,
                HEAD_DIM=d,
                HEAD_DIM_PAD=d_pad,
                OUT_DTYPE_CODE=out_dtype_code,
                num_warps=4,
            )

        return out
