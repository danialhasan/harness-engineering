import math
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _paged_gqa_splitk_stage1_kernel(
    Q_ptr,
    K_cache_ptr,
    V_cache_ptr,
    K_scale_ptr,
    V_scale_ptr,
    Block_table_ptr,
    Seq_lens_ptr,
    Partial_Out_ptr,
    Partial_LSE_ptr,
    Out_ptr,
    stride_qb,
    stride_qh,
    stride_kp,
    stride_kt,
    stride_kh,
    stride_vp,
    stride_vt,
    stride_vh,
    stride_ks_p,
    stride_ks_h,
    stride_vs_p,
    stride_vs_h,
    stride_bt_b,
    stride_bt_p,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_lseb,
    stride_lseh,
    stride_lses,
    stride_ob,
    stride_oh,
    sm_scale_log2,
    H_KV: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EVEN_PD: tl.constexpr,
    WRITE_DIRECT: tl.constexpr,
):
    split_id = tl.program_id(0)
    bh_kv = tl.program_id(1)
    b = (bh_kv // H_KV).to(tl.int64)
    h_kv = bh_kv % H_KV

    seq_len = tl.load(Seq_lens_ptr + b)
    seq_len_pos = tl.maximum(seq_len, 0)
    num_valid_pages = (seq_len_pos + PAGE_SIZE - 1) // PAGE_SIZE
    start_page = split_id * PAGES_PER_SPLIT

    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, BLOCK_D)
    mask_g = offs_g < G
    mask_d = offs_d < HEAD_DIM
    q_heads = h_kv * G + offs_g

    if WRITE_DIRECT:
        if num_valid_pages == 0:
            out_ptrs = Out_ptr + b * stride_ob + q_heads[:, None] * stride_oh + offs_d[None, :]
            tl.store(
                out_ptrs,
                tl.zeros((BLOCK_G, BLOCK_D), dtype=Out_ptr.dtype.element_ty),
                mask=mask_g[:, None] & mask_d[None, :],
            )
        else:
            end_page = tl.minimum(start_page + PAGES_PER_SPLIT, num_valid_pages)
            q_ptrs = Q_ptr + b * stride_qb + q_heads[:, None] * stride_qh + offs_d[None, :]
            q_tile = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)

            m_i = tl.zeros((BLOCK_G,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)

            offs_p = tl.arange(0, BLOCK_P)
            mask_p_base = offs_p < PAGE_SIZE

            for p_idx in range(start_page, end_page):
                phys_page = tl.load(Block_table_ptr + b * stride_bt_b + p_idx * stride_bt_p).to(tl.int64)
                ks = tl.load(K_scale_ptr + phys_page * stride_ks_p + h_kv * stride_ks_h).to(tl.float32)
                vs = tl.load(V_scale_ptr + phys_page * stride_vs_p + h_kv * stride_vs_h).to(tl.float32)

                k_ptrs = (
                    K_cache_ptr
                    + phys_page * stride_kp
                    + offs_p[:, None] * stride_kt
                    + h_kv * stride_kh
                    + offs_d[None, :]
                )
                if EVEN_PD:
                    k_int8 = tl.load(k_ptrs)
                else:
                    k_int8 = tl.load(k_ptrs, mask=mask_p_base[:, None] & mask_d[None, :], other=0)

                k_bf16 = k_int8.to(q_tile.dtype)
                qk = tl.dot(q_tile, tl.trans(k_bf16)) * (ks * sm_scale_log2)

                tok_pos = p_idx * PAGE_SIZE + offs_p
                valid_tok = mask_p_base & (tok_pos < seq_len)
                qk = tl.where(valid_tok[None, :], qk, -float("inf"))

                m_ij = tl.max(qk, 1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)

                v_ptrs = (
                    V_cache_ptr
                    + phys_page * stride_vp
                    + offs_p[:, None] * stride_vt
                    + h_kv * stride_vh
                    + offs_d[None, :]
                )
                if EVEN_PD:
                    v_int8 = tl.load(v_ptrs)
                else:
                    v_int8 = tl.load(v_ptrs, mask=mask_p_base[:, None] & mask_d[None, :], other=0)

                v_bf16 = v_int8.to(q_tile.dtype)
                p_scaled = (p * vs).to(q_tile.dtype)
                acc = tl.dot(p_scaled, v_bf16, acc * alpha[:, None])
                m_i = m_new

            out_tile = acc * (1.0 / l_i)[:, None]
            out_ptrs = Out_ptr + b * stride_ob + q_heads[:, None] * stride_oh + offs_d[None, :]
            tl.store(out_ptrs, out_tile.to(Out_ptr.dtype.element_ty), mask=mask_g[:, None] & mask_d[None, :])
    else:
        if start_page < num_valid_pages:
            end_page = tl.minimum(start_page + PAGES_PER_SPLIT, num_valid_pages)
            q_ptrs = Q_ptr + b * stride_qb + q_heads[:, None] * stride_qh + offs_d[None, :]
            q_tile = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)

            m_i = tl.zeros((BLOCK_G,), dtype=tl.float32) - float("inf")
            l_i = tl.zeros((BLOCK_G,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_G, BLOCK_D), dtype=tl.float32)

            offs_p = tl.arange(0, BLOCK_P)
            mask_p_base = offs_p < PAGE_SIZE

            for p_idx in range(start_page, end_page):
                phys_page = tl.load(Block_table_ptr + b * stride_bt_b + p_idx * stride_bt_p).to(tl.int64)
                ks = tl.load(K_scale_ptr + phys_page * stride_ks_p + h_kv * stride_ks_h).to(tl.float32)
                vs = tl.load(V_scale_ptr + phys_page * stride_vs_p + h_kv * stride_vs_h).to(tl.float32)

                k_ptrs = (
                    K_cache_ptr
                    + phys_page * stride_kp
                    + offs_p[:, None] * stride_kt
                    + h_kv * stride_kh
                    + offs_d[None, :]
                )
                if EVEN_PD:
                    k_int8 = tl.load(k_ptrs)
                else:
                    k_int8 = tl.load(k_ptrs, mask=mask_p_base[:, None] & mask_d[None, :], other=0)

                k_bf16 = k_int8.to(q_tile.dtype)
                qk = tl.dot(q_tile, tl.trans(k_bf16)) * (ks * sm_scale_log2)

                tok_pos = p_idx * PAGE_SIZE + offs_p
                valid_tok = mask_p_base & (tok_pos < seq_len)
                qk = tl.where(valid_tok[None, :], qk, -float("inf"))

                m_ij = tl.max(qk, 1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)

                v_ptrs = (
                    V_cache_ptr
                    + phys_page * stride_vp
                    + offs_p[:, None] * stride_vt
                    + h_kv * stride_vh
                    + offs_d[None, :]
                )
                if EVEN_PD:
                    v_int8 = tl.load(v_ptrs)
                else:
                    v_int8 = tl.load(v_ptrs, mask=mask_p_base[:, None] & mask_d[None, :], other=0)

                v_bf16 = v_int8.to(q_tile.dtype)
                p_scaled = (p * vs).to(q_tile.dtype)
                acc = tl.dot(p_scaled, v_bf16, acc * alpha[:, None])
                m_i = m_new

            out_tile = acc * (1.0 / l_i)[:, None]
            lse = m_i + tl.math.log2(l_i)
            po_ptrs = (
                Partial_Out_ptr
                + b * stride_pob
                + q_heads[:, None] * stride_poh
                + split_id * stride_pos
                + offs_d[None, :]
            )
            lse_ptrs = Partial_LSE_ptr + b * stride_lseb + q_heads * stride_lseh + split_id * stride_lses
            tl.store(po_ptrs, out_tile, mask=mask_g[:, None] & mask_d[None, :])
            tl.store(lse_ptrs, lse, mask=mask_g)


@triton.jit
def _paged_gqa_splitk_reduce_kernel(
    Partial_Out_ptr,
    Partial_LSE_ptr,
    Seq_lens_ptr,
    Out_ptr,
    stride_pob,
    stride_poh,
    stride_pos,
    stride_lseb,
    stride_lseh,
    stride_lses,
    stride_ob,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    TOKENS_PER_SPLIT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h_q = tl.program_id(1)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HEAD_DIM
    out_ptrs = Out_ptr + b * stride_ob + h_q * stride_oh + offs_d

    seq_len = tl.load(Seq_lens_ptr + b)
    if seq_len <= 0:
        tl.store(out_ptrs, tl.zeros((BLOCK_D,), dtype=Out_ptr.dtype.element_ty), mask=mask_d)
    else:
        num_active_splits = (seq_len + TOKENS_PER_SPLIT - 1) // TOKENS_PER_SPLIT
        if num_active_splits == 1:
            val = tl.load(Partial_Out_ptr + b * stride_pob + h_q * stride_poh + offs_d, mask=mask_d, other=0.0)
            tl.store(out_ptrs, val.to(Out_ptr.dtype.element_ty), mask=mask_d)
        else:
            offs_s = tl.arange(0, BLOCK_S)
            m_acc = tl.zeros((1,), dtype=tl.float32) - float("inf")
            l_acc = tl.zeros((1,), dtype=tl.float32)
            acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

            po_base = Partial_Out_ptr + b * stride_pob + h_q * stride_poh
            lse_base = Partial_LSE_ptr + b * stride_lseb + h_q * stride_lseh

            for s_start in range(0, num_active_splits, BLOCK_S):
                s_idx = s_start + offs_s
                mask_s = s_idx < num_active_splits
                lse = tl.load(lse_base + s_idx * stride_lses, mask=mask_s, other=-float("inf"))

                m_blk = tl.max(lse, axis=0)
                m_new = tl.maximum(m_acc, m_blk)
                alpha = tl.math.exp2(m_acc - m_new)
                w = tl.math.exp2(lse - m_new)

                po = tl.load(
                    po_base + s_idx[:, None] * stride_pos + offs_d[None, :],
                    mask=mask_s[:, None] & mask_d[None, :],
                    other=0.0,
                )
                acc = acc * alpha + tl.sum(po * w[:, None], axis=0)
                l_acc = l_acc * alpha + tl.sum(w, axis=0)
                m_acc = m_new

            out_val = acc / l_acc
            tl.store(out_ptrs, out_val.to(Out_ptr.dtype.element_ty), mask=mask_d)


class ModelNew(nn.Module):
    """
    H100-optimized Paged INT8 KV Cache GQA Decode module (Flash-Decoding).
    - Groups all G=n_q_heads//n_kv_heads query heads per KV head so scattered INT8
      pages are read once from HBM3 (4x bandwidth reduction over per-head decode).
    - Exploits exact INT8->BF16 lossless representation and per-page scalar scales
      to execute Q*K^T and P*V directly on Hopper BF16 Tensor Cores with zero
      per-element dequantization multiplications.
    - Dynamically partitions variable-length sequences across Split-KV blocks with
      zero-write early exit on inactive splits and an L2-resident LSE combine pass.
    """

    def __init__(self, n_q_heads, n_kv_heads, head_dim, page_size):
        super(ModelNew, self).__init__()
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.sm_scale = 1.0 / math.sqrt(head_dim)

    def forward(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        b, hq, d = q.shape
        if b == 0:
            return torch.empty_like(q)

        max_pages = block_table.shape[1]
        if max_pages == 0:
            return torch.zeros_like(q)

        q_c = q if q.stride(-1) == 1 else q.contiguous()
        kc = k_cache if k_cache.stride(-1) == 1 else k_cache.contiguous()
        vc = v_cache if v_cache.stride(-1) == 1 else v_cache.contiguous()
        ks = k_scale if k_scale.is_contiguous() else k_scale.contiguous()
        vs = v_scale if v_scale.is_contiguous() else v_scale.contiguous()
        bt = block_table if block_table.is_contiguous() else block_table.contiguous()
        sl = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()

        hkv = self.n_kv_heads
        g = hq // hkv
        ps = self.page_size
        bh_kv = b * hkv

        if bh_kv * triton.cdiv(max_pages, 16) >= 2048:
            pages_per_split = 16
        elif bh_kv * triton.cdiv(max_pages, 8) >= 1024:
            pages_per_split = 8
        elif bh_kv * triton.cdiv(max_pages, 4) >= 512:
            pages_per_split = 4
        else:
            pages_per_split = 2

        num_splits = triton.cdiv(max_pages, pages_per_split)
        write_direct = num_splits == 1

        block_g = max(16, triton.next_power_of_2(g))
        block_p = max(16, triton.next_power_of_2(ps))
        block_d = max(16, triton.next_power_of_2(d))
        even_pd = (ps == block_p) and (d == block_d)
        sm_scale_log2 = self.sm_scale * 1.4426950408889634

        out = torch.empty((b, hq, d), device=q.device, dtype=q.dtype)

        if write_direct:
            partial_out = out  # unused placeholder when WRITE_DIRECT=True
            partial_lse = out  # unused placeholder when WRITE_DIRECT=True
            s_pob, s_poh, s_pos = 0, 0, 0
            s_lseb, s_lseh, s_lses = 0, 0, 0
        else:
            partial_out = torch.empty((b, hq, num_splits, d), device=q.device, dtype=torch.float32)
            partial_lse = torch.empty((b, hq, num_splits), device=q.device, dtype=torch.float32)
            s_pob, s_poh, s_pos = partial_out.stride(0), partial_out.stride(1), partial_out.stride(2)
            s_lseb, s_lseh, s_lses = partial_lse.stride(0), partial_lse.stride(1), partial_lse.stride(2)

        with torch.cuda.device(q.device):
            _paged_gqa_splitk_stage1_kernel[(num_splits, bh_kv)](
                q_c,
                kc,
                vc,
                ks,
                vs,
                bt,
                sl,
                partial_out,
                partial_lse,
                out,
                q_c.stride(0),
                q_c.stride(1),
                kc.stride(0),
                kc.stride(1),
                kc.stride(2),
                vc.stride(0),
                vc.stride(1),
                vc.stride(2),
                ks.stride(0),
                ks.stride(1),
                vs.stride(0),
                vs.stride(1),
                bt.stride(0),
                bt.stride(1),
                s_pob,
                s_poh,
                s_pos,
                s_lseb,
                s_lseh,
                s_lses,
                out.stride(0),
                out.stride(1),
                sm_scale_log2,
                H_KV=hkv,
                G=g,
                HEAD_DIM=d,
                PAGE_SIZE=ps,
                PAGES_PER_SPLIT=pages_per_split,
                BLOCK_G=block_g,
                BLOCK_P=block_p,
                BLOCK_D=block_d,
                EVEN_PD=even_pd,
                WRITE_DIRECT=write_direct,
                num_warps=4,
                num_stages=2,
            )

            if not write_direct:
                block_s = 32 if num_splits > 16 else 16
                _paged_gqa_splitk_reduce_kernel[(b, hq)](
                    partial_out,
                    partial_lse,
                    sl,
                    out,
                    s_pob,
                    s_poh,
                    s_pos,
                    s_lseb,
                    s_lseh,
                    s_lses,
                    out.stride(0),
                    out.stride(1),
                    HEAD_DIM=d,
                    TOKENS_PER_SPLIT=pages_per_split * ps,
                    BLOCK_S=block_s,
                    BLOCK_D=block_d,
                    num_warps=4,
                )

        return out
