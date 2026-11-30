import math

import torch
import torch.nn as nn
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
SPLIT_TOKENS = 512  # tokens per split-K work item (multiple of every BLOCK_N and page size)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": bn}, num_warps=w, num_stages=s)
        for bn in (32, 64, 128)
        for w in (4, 8)
        for s in (2, 3, 4)
    ],
    key=["G", "D", "PS", "SPLIT"],
)
@triton.jit
def _paged_int8_decode_split_kernel(
    q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, bt_ptr, sl_ptr,
    o_part_ptr, m_part_ptr, l_part_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kp, stride_kt, stride_kh, stride_kd,
    stride_vp, stride_vt, stride_vh, stride_vd,
    stride_ksp, stride_ksh,
    stride_vsp, stride_vsh,
    stride_btb, stride_btp,
    qk_scale,
    HQ, NS,
    G: tl.constexpr, GP: tl.constexpr,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    PS: tl.constexpr, SPLIT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    seq_len = tl.load(sl_ptr + pid_b).to(tl.int32)
    start = pid_s * SPLIT
    end = tl.minimum(start + SPLIT, seq_len)

    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, BLOCK_N)
    g_mask = offs_g < G
    d_mask = offs_d < D

    q_heads = pid_h * G + offs_g
    q = tl.load(
        q_ptr + pid_b.to(tl.int64) * stride_qb
        + q_heads[:, None] * stride_qh + offs_d[None, :] * stride_qd,
        mask=g_mask[:, None] & d_mask[None, :], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([GP], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GP], dtype=tl.float32)
    acc = tl.zeros([GP, BLOCK_D], dtype=tl.float32)

    bt_row = bt_ptr + pid_b.to(tl.int64) * stride_btb

    for n0 in range(start, end, BLOCK_N):
        tok = n0 + offs_n
        nm = tok < end
        pg_idx = tok // PS
        tip = tok % PS
        page = tl.load(bt_row + pg_idx * stride_btp, mask=nm, other=0).to(tl.int64)

        # ---- K ----
        k_off = page * stride_kp + tip * stride_kt + pid_h * stride_kh
        k = tl.load(
            k_ptr + k_off[:, None] + offs_d[None, :] * stride_kd,
            mask=nm[:, None] & d_mask[None, :], other=0,
        )
        ksc = tl.load(ks_ptr + page * stride_ksp + pid_h * stride_ksh,
                      mask=nm, other=0.0).to(tl.float32)

        qk = tl.dot(q, tl.trans(k.to(tl.bfloat16)))  # (GP, BLOCK_N) fp32, exact products
        qk = qk * (ksc * qk_scale)[None, :]
        qk = tl.where(nm[None, :], qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        # ---- V ----
        v_off = page * stride_vp + tip * stride_vt + pid_h * stride_vh
        v = tl.load(
            v_ptr + v_off[:, None] + offs_d[None, :] * stride_vd,
            mask=nm[:, None] & d_mask[None, :], other=0,
        )
        vsc = tl.load(vs_ptr + page * stride_vsp + pid_h * stride_vsh,
                      mask=nm, other=0.0).to(tl.float32)
        pv = (p * vsc[None, :]).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(pv, v.to(tl.float16))
        m_i = m_new

    row = (pid_b.to(tl.int64) * HQ + q_heads) * NS + pid_s
    tl.store(m_part_ptr + row, m_i, mask=g_mask)
    tl.store(l_part_ptr + row, l_i, mask=g_mask)
    tl.store(o_part_ptr + row[:, None] * D + offs_d[None, :], acc,
             mask=g_mask[:, None] & d_mask[None, :])


@triton.jit
def _paged_decode_reduce_kernel(
    o_part_ptr, m_part_ptr, l_part_ptr, sl_ptr, out_ptr,
    stride_ob, stride_oh, stride_od,
    HQ, NS,
    D: tl.constexpr, BLOCK_D: tl.constexpr,
    SPLIT: tl.constexpr, BLOCK_S: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HQ
    h = pid % HQ
    seq_len = tl.load(sl_ptr + b).to(tl.int32)
    n_valid = (seq_len + SPLIT - 1) // SPLIT

    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = (offs_s < n_valid) & (offs_s < NS)
    d_mask = offs_d < D

    base = pid.to(tl.int64) * NS
    m = tl.load(m_part_ptr + base + offs_s, mask=s_mask, other=float("-inf"))
    l = tl.load(l_part_ptr + base + offs_s, mask=s_mask, other=0.0)
    M = tl.max(m, 0)
    w = tl.where(s_mask, tl.exp2(m - M), 0.0)
    acc = tl.load(
        o_part_ptr + (base + offs_s)[:, None] * D + offs_d[None, :],
        mask=s_mask[:, None] & d_mask[None, :], other=0.0,
    )
    num = tl.sum(w[:, None] * acc, 0)
    den = tl.sum(w * l, 0)
    den = tl.where(den > 0, den, 1.0)
    out = num / den
    tl.store(out_ptr + b.to(tl.int64) * stride_ob + h * stride_oh + offs_d * stride_od,
             out.to(out_ptr.dtype.element_ty), mask=d_mask)


class ModelNew(nn.Module):
    """
    Split-K (flash-decoding) paged INT8 GQA decode: each program handles one (sequence,
    kv-head, token-chunk), walks the block table page-by-page, dequantizes INT8 K/V on the fly
    with per-page scales, and runs an online softmax for all query heads of the group at once.
    A small reduce kernel merges the per-chunk partial results.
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
        max_tokens = max_pages * ps
        split = SPLIT_TOKENS
        ns = max(1, triton.cdiv(max_tokens, split))

        dev = q.device
        out = torch.empty((b, hq, d), dtype=q.dtype, device=dev)
        if b == 0:
            return out

        o_part = torch.empty((b, hq, ns, d), dtype=torch.float32, device=dev)
        m_part = torch.empty((b, hq, ns), dtype=torch.float32, device=dev)
        l_part = torch.empty((b, hq, ns), dtype=torch.float32, device=dev)

        GP = max(16, triton.next_power_of_2(g))
        BLOCK_D = max(16, triton.next_power_of_2(d))

        grid = (ns, hkv, b)
        _paged_int8_decode_split_kernel[grid](
            q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens,
            o_part, m_part, l_part,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            k_scale.stride(0), k_scale.stride(1),
            v_scale.stride(0), v_scale.stride(1),
            block_table.stride(0), block_table.stride(1),
            self.sm_scale * LOG2E,
            hq, ns,
            G=g, GP=GP, D=d, BLOCK_D=BLOCK_D, PS=ps, SPLIT=split,
        )

        BLOCK_S = max(2, triton.next_power_of_2(ns))
        _paged_decode_reduce_kernel[(b * hq,)](
            o_part, m_part, l_part, seq_lens, out,
            out.stride(0), out.stride(1), out.stride(2),
            hq, ns,
            D=d, BLOCK_D=BLOCK_D, SPLIT=split, BLOCK_S=BLOCK_S,
            num_warps=4,
        )
        return out


batch_size = 64
min_seq_len = 128
max_seq_len = 4096
page_size = 16
n_q_heads = 32
n_kv_heads = 8
head_dim = 128


def get_inputs():
    lens = torch.randint(min_seq_len, max_seq_len + 1, (batch_size,), dtype=torch.int32)
    if batch_size >= 2:
        lens[0] = min_seq_len
        lens[-1] = max_seq_len
    pages_per_seq = (lens + page_size - 1) // page_size
    max_pages = (max_seq_len + page_size - 1) // page_size
    total_pages = int(pages_per_seq.sum())
    physical = torch.randperm(total_pages) + 1
    block_table = torch.zeros(batch_size, max_pages, dtype=torch.int32)
    cursor = 0
    for i in range(batch_size):
        n = int(pages_per_seq[i])
        block_table[i, :n] = physical[cursor:cursor + n].to(torch.int32)
        cursor += n
    num_pages = total_pages + 1
    k_cache = torch.randint(-127, 128, (num_pages, page_size, n_kv_heads, head_dim), dtype=torch.int8)
    v_cache = torch.randint(-127, 128, (num_pages, page_size, n_kv_heads, head_dim), dtype=torch.int8)
    k_scale = (torch.rand(num_pages, n_kv_heads) * 0.02 + 0.005).to(torch.float16)
    v_scale = (torch.rand(num_pages, n_kv_heads) * 0.02 + 0.005).to(torch.float16)
    q = torch.randn(batch_size, n_q_heads, head_dim).to(torch.bfloat16)
    return [q, k_cache, v_cache, k_scale, v_scale, block_table, lens]


def get_init_inputs():
    return [n_q_heads, n_kv_heads, head_dim, page_size]
