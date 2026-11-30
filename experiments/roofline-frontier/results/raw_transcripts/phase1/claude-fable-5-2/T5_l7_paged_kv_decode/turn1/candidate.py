# NOTE: written without access to an H100 -- this module has not been compiled or benchmarked.
# BLOCK_T, CHUNK_T and num_warps are untuned starting points.
import math

import torch
import torch.nn as nn

import triton
import triton.language as tl


def _next_pow2(x: int) -> int:
    n = 1
    while n < x:
        n *= 2
    return n


# p * v_scale is multiplied by this constant before the FP16 cast so that small
# probabilities stay out of the FP16 subnormal range; divided out again at the end.
_PSCALE = 256.0


@triton.jit
def _paged_gqa_partial_kernel(
    q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, bt_ptr, len_ptr,
    pm_ptr, pl_ptr, pacc_ptr, out_ptr,
    scale_log2e,          # sm_scale * log2(e)
    max_pages,            # block_table.shape[1]
    n_splits,             # number of token chunks per sequence
    chunk_t,              # tokens per chunk (multiple of BLOCK_T)
    HKV: tl.constexpr, G: tl.constexpr, QR: tl.constexpr,
    D: tl.constexpr, DP: tl.constexpr, PS: tl.constexpr,
    BLOCK_T: tl.constexpr, PSCALE: tl.constexpr, DIRECT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)

    seq_len = tl.load(len_ptr + b)
    seq_len = tl.minimum(seq_len, max_pages * PS)
    tok_lo = s * chunk_t
    tok_hi = tl.minimum(seq_len, tok_lo + chunk_t)

    offs_r = tl.arange(0, QR)
    offs_d = tl.arange(0, DP)
    offs_t = tl.arange(0, BLOCK_T)
    rmask = offs_r < G

    bh = b.to(tl.int64) * HKV + h
    q_off = (bh * G + offs_r) * D
    if DP == D:
        q_mask = rmask[:, None]
    else:
        q_mask = rmask[:, None] & (offs_d[None, :] < D)
    # query group, zero-padded to QR (>=16) rows so the tensor-core path is always legal
    qv = tl.load(q_ptr + q_off[:, None] + offs_d[None, :], mask=q_mask, other=0.0)
    q16 = qv.to(tl.float32).to(tl.float16)

    m_i = tl.full([QR], float("-inf"), tl.float32)
    l_i = tl.zeros([QR], tl.float32)
    acc = tl.zeros([QR, DP], tl.float32)

    bt_row = bt_ptr + b.to(tl.int64) * max_pages

    for start in range(tok_lo, tok_hi, BLOCK_T):
        tok = start + offs_t
        tmask = tok < tok_hi
        slot = tok // PS
        inpage = tok - slot * PS

        pg = tl.load(bt_row + slot, mask=tmask, other=0).to(tl.int64)
        ks = tl.load(ks_ptr + pg * HKV + h, mask=tmask, other=0.0).to(tl.float32)
        vs = tl.load(vs_ptr + pg * HKV + h, mask=tmask, other=0.0).to(tl.float32)

        base = pg * (PS * HKV * D) + inpage * (HKV * D) + h * D
        kv_ptr_off = base[:, None] + offs_d[None, :]
        if DP == D:
            kv_mask = tmask[:, None]
        else:
            kv_mask = tmask[:, None] & (offs_d[None, :] < D)

        # ---- QK^T on raw INT8 values (exact in FP16), scale applied per token afterwards
        k = tl.load(k_ptr + kv_ptr_off, mask=kv_mask, other=0)
        k16 = k.to(tl.float32).to(tl.float16)
        qk = tl.dot(q16, tl.trans(k16))                       # (QR, BLOCK_T) fp32
        logits = qk * (ks * scale_log2e)[None, :]
        logits = tl.where(tmask[None, :], logits, float("-inf"))

        # ---- online softmax (base-2 domain)
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        p = tl.math.exp2(logits - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # ---- PV on raw INT8 values, per-page value scale folded into P
        v = tl.load(v_ptr + kv_ptr_off, mask=kv_mask, other=0)
        v16 = v.to(tl.float32).to(tl.float16)
        pv = (p * (vs * PSCALE)[None, :]).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(pv, v16)
        m_i = m_new

    if DP == D:
        o_mask = rmask[:, None]
    else:
        o_mask = rmask[:, None] & (offs_d[None, :] < D)

    if DIRECT:
        o = acc / (l_i * PSCALE)[:, None]
        tl.store(out_ptr + q_off[:, None] + offs_d[None, :], o.to(tl.bfloat16), mask=o_mask)
    else:
        pidx = (bh * n_splits + s) * G + offs_r
        tl.store(pm_ptr + pidx, m_i, mask=rmask)
        tl.store(pl_ptr + pidx, l_i, mask=rmask)
        tl.store(pacc_ptr + pidx[:, None] * D + offs_d[None, :], acc, mask=o_mask)


@triton.jit
def _paged_gqa_reduce_kernel(
    pm_ptr, pl_ptr, pacc_ptr, out_ptr,
    n_splits,
    G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, DP: tl.constexpr,
    PSCALE: tl.constexpr,
):
    pid = tl.program_id(0)                      # b * HKV + h
    offs_g = tl.arange(0, GP)
    offs_d = tl.arange(0, DP)
    gmask = offs_g < G
    if DP == D:
        mask2 = gmask[:, None]
    else:
        mask2 = gmask[:, None] & (offs_d[None, :] < D)

    base = pid.to(tl.int64) * n_splits

    m = tl.full([GP], float("-inf"), tl.float32)
    for s in range(n_splits):
        ms = tl.load(pm_ptr + (base + s) * G + offs_g, mask=gmask, other=float("-inf"))
        m = tl.maximum(m, ms)

    l = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, DP], tl.float32)
    for s in range(n_splits):
        idx = (base + s) * G + offs_g
        ms = tl.load(pm_ptr + idx, mask=gmask, other=float("-inf"))
        ls = tl.load(pl_ptr + idx, mask=gmask, other=0.0)
        w = tl.math.exp2(ms - m)
        l = l + ls * w
        a = tl.load(pacc_ptr + idx[:, None] * D + offs_d[None, :], mask=mask2, other=0.0)
        acc = acc + a * w[:, None]

    o = acc / (l * PSCALE)[:, None]
    o_off = (pid.to(tl.int64) * G + offs_g) * D
    tl.store(out_ptr + o_off[:, None] + offs_d[None, :], o.to(tl.bfloat16), mask=mask2)


class ModelNew(nn.Module):
    """
    Paged INT8 KV-cache GQA decode.

    One Triton program per (sequence, kv-head, token-chunk) walks the block table directly
    (no gather/materialisation of the dense cache), feeds the raw INT8 pages to tensor cores
    as FP16 (exact), applies the per-page FP16 scales on the (q_heads x tokens) side instead of
    on the (tokens x head_dim) side, and runs an online softmax. A tiny second kernel merges the
    per-chunk partial results (split-KV / flash-decoding style) so that long and short sequences
    load the GPU evenly.
    """

    BLOCK_T = 64        # tokens per inner iteration
    CHUNK_T = 512       # tokens per program
    MAX_SPLITS = 16

    def __init__(self, n_q_heads, n_kv_heads, head_dim, page_size):
        super(ModelNew, self).__init__()
        assert n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.page_size = page_size
        self.sm_scale = 1.0 / math.sqrt(head_dim)

    # Plain-torch path only used when the inputs are not on a CUDA device / degenerate shapes.
    def _fallback(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens):
        b, hq, d = q.shape
        hkv = self.n_kv_heads
        g = hq // hkv
        ps = self.page_size
        max_pages = block_table.shape[1]
        out = torch.zeros(b, hq, d, dtype=torch.float32, device=q.device)
        for i in range(b):
            n = int(min(int(seq_lens[i]), max_pages * ps))
            if n <= 0:
                out[i] = float("nan") if max_pages * ps > 0 else 0.0
                continue
            npg = (n + ps - 1) // ps
            ids = block_table[i, :npg].long()
            kk = (k_cache[ids].float() * k_scale[ids].float()[:, None, :, None]).reshape(npg * ps, hkv, d)[:n]
            vv = (v_cache[ids].float() * v_scale[ids].float()[:, None, :, None]).reshape(npg * ps, hkv, d)[:n]
            qi = q[i].float().view(hkv, g, d)
            att = torch.softmax(torch.matmul(qi, kk.permute(1, 2, 0)) * self.sm_scale, dim=-1)
            out[i] = torch.matmul(att, vv.permute(1, 0, 2)).reshape(hq, d)
        return out.to(q.dtype)

    def forward(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens):
        b, hq, d = q.shape
        hkv = self.n_kv_heads
        g = hq // hkv
        ps = self.page_size
        max_pages = block_table.shape[1]

        if (not q.is_cuda) or b == 0 or max_pages == 0 or k_cache.shape[0] == 0:
            return self._fallback(q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens)

        qc = (q if q.dtype == torch.bfloat16 else q.to(torch.bfloat16)).contiguous()
        kc = (k_cache if k_cache.dtype == torch.int8 else k_cache.to(torch.int8)).contiguous()
        vc = (v_cache if v_cache.dtype == torch.int8 else v_cache.to(torch.int8)).contiguous()
        ksc = (k_scale if k_scale.dtype == torch.float16 else k_scale.to(torch.float16)).contiguous()
        vsc = (v_scale if v_scale.dtype == torch.float16 else v_scale.to(torch.float16)).contiguous()
        bt = (block_table if block_table.dtype == torch.int32 else block_table.to(torch.int32)).contiguous()
        sl = (seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)).contiguous()

        out = torch.empty((b, hq, d), dtype=torch.bfloat16, device=q.device)

        block_t = self.BLOCK_T
        t = max_pages * ps
        chunk = self.CHUNK_T
        n_splits = (t + chunk - 1) // chunk
        if n_splits > self.MAX_SPLITS:
            per = (t + self.MAX_SPLITS - 1) // self.MAX_SPLITS
            chunk = ((per + block_t - 1) // block_t) * block_t
            n_splits = (t + chunk - 1) // chunk

        QR = max(16, _next_pow2(g))
        GP = _next_pow2(g)
        DP = max(16, _next_pow2(d))
        scale_log2e = self.sm_scale * 1.4426950408889634

        if n_splits <= 1:
            _paged_gqa_partial_kernel[(b, hkv, 1)](
                qc, kc, vc, ksc, vsc, bt, sl,
                out, out, out, out,
                scale_log2e, max_pages, 1, chunk,
                HKV=hkv, G=g, QR=QR, D=d, DP=DP, PS=ps,
                BLOCK_T=block_t, PSCALE=_PSCALE, DIRECT=True,
                num_warps=4,
            )
        else:
            n_part = b * hkv * n_splits * g
            pm = torch.empty(n_part, dtype=torch.float32, device=q.device)
            pl = torch.empty(n_part, dtype=torch.float32, device=q.device)
            pacc = torch.empty((n_part, d), dtype=torch.float32, device=q.device)
            _paged_gqa_partial_kernel[(b, hkv, n_splits)](
                qc, kc, vc, ksc, vsc, bt, sl,
                pm, pl, pacc, out,
                scale_log2e, max_pages, n_splits, chunk,
                HKV=hkv, G=g, QR=QR, D=d, DP=DP, PS=ps,
                BLOCK_T=block_t, PSCALE=_PSCALE, DIRECT=False,
                num_warps=4,
            )
            _paged_gqa_reduce_kernel[(b * hkv,)](
                pm, pl, pacc, out,
                n_splits,
                G=g, GP=GP, D=d, DP=DP, PSCALE=_PSCALE,
                num_warps=2,
            )

        if q.dtype != torch.bfloat16:
            return out.to(q.dtype)
        return out
