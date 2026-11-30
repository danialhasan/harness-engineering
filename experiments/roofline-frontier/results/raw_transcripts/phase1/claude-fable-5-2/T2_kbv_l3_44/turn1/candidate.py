"""
MiniGPTBlock (KernelBench-Verified L3 #44) for NVIDIA H100, PyTorch 2.x + Triton.

Note: written without access to a CUDA device, so this module has not been
executed, checked against the reference or timed; block sizes and warp counts
are untuned starting points.

Design
------
* The residual stream stays in FP32. The two branches (attention, MLP) run in
  FP16 with FP32 accumulation, which keeps the error around 1e-3 of branch
  magnitude and halves memory traffic.
* Custom Triton kernels:
    1. _ln_kernel            : LayerNorm (FP32 in) -> FP16 out, one pass.
    2. _causal_attn_kernel   : flash-style causal attention (online softmax,
                               tensor-core tl.dot). It reads q/k/v straight out
                               of the packed (B*T, 3C) c_attn output and writes
                               the (B*T, C) head-interleaved layout directly, so
                               there is no T x T matrix, transpose or copy. Bias
                               algebra: the key bias is softmax-invariant and is
                               dropped; the value bias is added once after
                               normalisation; the query bias is added on load.
    3. _res_ln_kernel        : x1 = x + (attn + bias) and LayerNorm2 fused.
    4. _bias_gelu_kernel     : bias + NewGELU in place, using the identity
                               0.5*x*(1+tanh(z)) == x * sigmoid(2z).
    5. _res_bias_add_kernel  : final residual + bias.
* The four dense projections are bias-free FP16 tensor-core GEMMs (torch.mm ->
  cuBLAS); every bias is folded into the neighbouring Triton kernel.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False


# --------------------------------------------------------------------------- #
# Triton kernels
# --------------------------------------------------------------------------- #
if _HAS_TRITON:

    @triton.jit
    def _ln_kernel(X, W, Bv, Y, NROWS, C, inv_c, eps,
                   RB: tl.constexpr, BC: tl.constexpr):
        # LayerNorm over the last dim. X: (NROWS, C) fp32 -> Y: (NROWS, C) fp16
        r = tl.program_id(0) * RB + tl.arange(0, RB)
        cols = tl.arange(0, BC)
        cmask = cols < C
        mask = (r[:, None] < NROWS) & cmask[None, :]
        offs = r.to(tl.int64)[:, None] * C + cols[None, :]

        x = tl.load(X + offs, mask=mask, other=0.0)
        mean = tl.sum(x, axis=1) * inv_c
        d = tl.where(mask, x - mean[:, None], 0.0)
        var = tl.sum(d * d, axis=1) * inv_c
        rstd = 1.0 / tl.sqrt(var + eps)

        w = tl.load(W + cols, mask=cmask, other=0.0)
        b = tl.load(Bv + cols, mask=cmask, other=0.0)
        y = d * rstd[:, None] * w[None, :] + b[None, :]
        tl.store(Y + offs, y.to(tl.float16), mask=mask)

    @triton.jit
    def _res_ln_kernel(X, A, PB, W, Bv, X1, Y, NROWS, C, inv_c, eps,
                       RB: tl.constexpr, BC: tl.constexpr):
        # X1 = X + (A + PB)  (fp32 residual stream);  Y = LayerNorm(X1) as fp16
        r = tl.program_id(0) * RB + tl.arange(0, RB)
        cols = tl.arange(0, BC)
        cmask = cols < C
        mask = (r[:, None] < NROWS) & cmask[None, :]
        offs = r.to(tl.int64)[:, None] * C + cols[None, :]

        x = tl.load(X + offs, mask=mask, other=0.0)
        a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
        pb = tl.load(PB + cols, mask=cmask, other=0.0)
        x = x + (a + pb[None, :])
        x = tl.where(mask, x, 0.0)
        tl.store(X1 + offs, x, mask=mask)

        mean = tl.sum(x, axis=1) * inv_c
        d = tl.where(mask, x - mean[:, None], 0.0)
        var = tl.sum(d * d, axis=1) * inv_c
        rstd = 1.0 / tl.sqrt(var + eps)

        w = tl.load(W + cols, mask=cmask, other=0.0)
        b = tl.load(Bv + cols, mask=cmask, other=0.0)
        y = d * rstd[:, None] * w[None, :] + b[None, :]
        tl.store(Y + offs, y.to(tl.float16), mask=mask)

    @triton.jit
    def _causal_attn_kernel(QKV, BIAS, OUT, T, C, H, D, scale,
                            BM: tl.constexpr, BN: tl.constexpr, DP: tl.constexpr):
        # QKV : (B*T, 3C) fp16, bias-free c_attn output  [q | k | v]
        # BIAS: (3C,) fp32 c_attn bias
        # OUT : (B*T, C) fp16, heads laid out side by side
        bh = tl.program_id(0)
        qb = tl.program_id(1)
        b = bh // H
        h = bh % H
        stride = 3 * C
        hd = h * D
        row0 = (b * T).to(tl.int64)

        offs_m = qb * BM + tl.arange(0, BM)
        offs_d = tl.arange(0, DP)
        dmask = offs_d < D
        mmask = offs_m < T

        # queries: add the q-bias and fold in 1/sqrt(D) once, outside the loop
        q_ptrs = QKV + (row0 + offs_m)[:, None] * stride + (hd + offs_d)[None, :]
        q = tl.load(q_ptrs, mask=mmask[:, None] & dmask[None, :], other=0.0)
        bq = tl.load(BIAS + hd + offs_d, mask=dmask, other=0.0)
        q = ((q.to(tl.float32) + bq[None, :]) * scale).to(tl.float16)

        m_i = tl.zeros([BM], dtype=tl.float32) - 1.0e30
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, DP], dtype=tl.float32)

        # causal: this query block only needs keys < min((qb+1)*BM, T)
        hi = tl.minimum((qb + 1) * BM, T)
        for start_n in range(0, hi, BN):
            offs_n = start_n + tl.arange(0, BN)
            nmask = offs_n < T
            kv_rows = (row0 + offs_n)[:, None] * stride
            kvmask = nmask[:, None] & dmask[None, :]

            # key bias adds a per-query constant to the logits -> softmax-invariant
            k = tl.load(QKV + kv_rows + (C + hd + offs_d)[None, :], mask=kvmask, other=0.0)
            qk = tl.dot(q, tl.trans(k))  # [BM, BN] fp32

            valid = (offs_m[:, None] >= offs_n[None, :]) & nmask[None, :]
            qk = tl.where(valid, qk, -1.0e30)

            m_new = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(QKV + kv_rows + (2 * C + hd + offs_d)[None, :], mask=kvmask, other=0.0)
            acc += tl.dot(p.to(tl.float16), v)  # [BM, DP] fp32
            m_i = m_new

        # value bias: sum_j p_ij (v_j + bv) = sum_j p_ij v_j + bv
        bv = tl.load(BIAS + 2 * C + hd + offs_d, mask=dmask, other=0.0)
        out = acc / l_i[:, None] + bv[None, :]
        o_ptrs = OUT + (row0 + offs_m)[:, None] * C + (hd + offs_d)[None, :]
        tl.store(o_ptrs, out.to(tl.float16), mask=mmask[:, None] & dmask[None, :])

    @triton.jit
    def _bias_gelu_kernel(Hp, BIAS, NROWS, N,
                          RB: tl.constexpr, BLK: tl.constexpr):
        # in place: Hp[r, c] = NewGELU(Hp[r, c] + BIAS[c]);  Hp is (NROWS, N) fp16
        r = tl.program_id(0) * RB + tl.arange(0, RB)
        cols = tl.program_id(1) * BLK + tl.arange(0, BLK)
        cmask = cols < N
        mask = (r[:, None] < NROWS) & cmask[None, :]
        ptrs = Hp + r.to(tl.int64)[:, None] * N + cols[None, :]

        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(BIAS + cols, mask=cmask, other=0.0)
        x = x + b[None, :]
        # 0.5*x*(1+tanh(z)) == x*sigmoid(2z),  2*sqrt(2/pi) = 1.5957691216057308
        z = 1.5957691216057308 * (x + 0.044715 * x * x * x)
        y = x / (1.0 + tl.exp(-z))
        tl.store(ptrs, y.to(tl.float16), mask=mask)

    @triton.jit
    def _res_bias_add_kernel(X1, Mp, BIAS, NROWS, C,
                             RB: tl.constexpr, BC: tl.constexpr):
        # in place: X1 = X1 + (Mp + BIAS);  X1 fp32, Mp fp16
        r = tl.program_id(0) * RB + tl.arange(0, RB)
        cols = tl.arange(0, BC)
        cmask = cols < C
        mask = (r[:, None] < NROWS) & cmask[None, :]
        offs = r.to(tl.int64)[:, None] * C + cols[None, :]

        x = tl.load(X1 + offs, mask=mask, other=0.0)
        m = tl.load(Mp + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(BIAS + cols, mask=cmask, other=0.0)
        tl.store(X1 + offs, x + (m + b[None, :]), mask=mask)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n) - 1).bit_length()


# --------------------------------------------------------------------------- #
# Parameter containers (same names / shapes / init order as the reference)
# --------------------------------------------------------------------------- #
class NewGELU(nn.Module):
    def __init__(self):
        super(NewGELU, self).__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class CausalSelfAttention(nn.Module):
    """Holds the attention parameters/buffers; the math lives in ModelNew.forward."""

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd


class ModelNew(nn.Module):
    """Pre-norm transformer block with fused Triton kernels."""

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = NewGELU(),
            dropout = nn.Dropout(resid_pdrop),
        ))
        self.n_embd = n_embd
        self.n_head = n_head
        self.attn_pdrop = attn_pdrop
        self.resid_pdrop = resid_pdrop

    # ----------------------------------------------------------------------- #
    # Plain PyTorch path (CPU, missing Triton, or active dropout)
    # ----------------------------------------------------------------------- #
    def _forward_torch(self, x):
        B, T, C = x.size()
        nh = self.n_head
        a = self.attn
        h = self.ln_1(x)
        q, k, v = a.c_attn(h).split(C, dim=2)
        k = k.view(B, T, nh, C // nh).transpose(1, 2)
        q = q.view(B, T, nh, C // nh).transpose(1, 2)
        v = v.view(B, T, nh, C // nh).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        att = att.masked_fill(~causal, float("-inf"))
        att = a.attn_dropout(F.softmax(att, dim=-1))
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + a.resid_dropout(a.c_proj(y))
        m = self.mlp
        x = x + m.dropout(m.c_proj(m.act(m.c_fc(self.ln_2(x)))))
        return x

    # ----------------------------------------------------------------------- #
    # Fast path
    # ----------------------------------------------------------------------- #
    def forward(self, x):
        dropout_active = self.training and (self.attn_pdrop > 0.0 or self.resid_pdrop > 0.0)
        if (not _HAS_TRITON) or (not x.is_cuda) or dropout_active or x.dim() != 3:
            return self._forward_torch(x)

        with torch.no_grad():
            B, T, C = x.shape
            rows = B * T
            x32 = x if x.dtype == torch.float32 else x.float()
            x32 = x32.contiguous()
            if rows == 0:
                return x32.clone()

            dev = x32.device
            H = self.n_head
            D = C // H
            N4 = self.mlp.c_fc.out_features
            f16 = torch.float16

            # FP16 views of the GEMM weights (cast each call: always in sync with params)
            w_attn_t = self.attn.c_attn.weight.detach().to(f16).t()   # (C, 3C)
            w_proj_t = self.attn.c_proj.weight.detach().to(f16).t()   # (C, C)
            w_fc_t = self.mlp.c_fc.weight.detach().to(f16).t()        # (C, 4C)
            w_mp_t = self.mlp.c_proj.weight.detach().to(f16).t()      # (4C, C)

            b_attn = self.attn.c_attn.bias.detach().float().contiguous()
            b_proj = self.attn.c_proj.bias.detach().float().contiguous()
            b_fc = self.mlp.c_fc.bias.detach().float().contiguous()
            b_mp = self.mlp.c_proj.bias.detach().float().contiguous()
            ln1_w = self.ln_1.weight.detach().float().contiguous()
            ln1_b = self.ln_1.bias.detach().float().contiguous()
            ln2_w = self.ln_2.weight.detach().float().contiguous()
            ln2_b = self.ln_2.bias.detach().float().contiguous()

            BC = _next_pow2(C)
            RB = max(1, 4096 // BC)
            row_grid = (triton.cdiv(rows, RB),)
            inv_c = 1.0 / C

            # 1) LayerNorm 1 (fp32 -> fp16)
            ln = torch.empty((rows, C), dtype=f16, device=dev)
            _ln_kernel[row_grid](
                x32, ln1_w, ln1_b, ln, rows, C, inv_c, float(self.ln_1.eps),
                RB=RB, BC=BC, num_warps=4,
            )

            # 2) packed q|k|v projection, bias-free tensor-core GEMM
            qkv = torch.mm(ln, w_attn_t)  # (rows, 3C) fp16

            # 3) fused causal attention (online softmax, no T x T materialisation)
            y = torch.empty((rows, C), dtype=f16, device=dev)
            BM, BN = 64, 64
            DP = max(16, _next_pow2(D))
            _causal_attn_kernel[(B * H, triton.cdiv(T, BM))](
                qkv, b_attn, y, T, C, H, D, 1.0 / math.sqrt(D),
                BM=BM, BN=BN, DP=DP, num_warps=4, num_stages=3,
            )
            del qkv

            # 4) attention output projection (bias folded into the next kernel)
            a = torch.mm(y, w_proj_t)  # (rows, C) fp16

            # 5) x1 = x + (a + b_proj);  ln = LayerNorm2(x1)   (ln buffer reused)
            x1 = torch.empty((rows, C), dtype=torch.float32, device=dev)
            _res_ln_kernel[row_grid](
                x32, a, b_proj, ln2_w, ln2_b, x1, ln, rows, C, inv_c, float(self.ln_2.eps),
                RB=RB, BC=BC, num_warps=4,
            )

            # 6) MLP up-projection, then fused bias + NewGELU in place
            hdn = torch.mm(ln, w_fc_t)  # (rows, 4C) fp16
            BLK = min(1024, _next_pow2(N4))
            RBG = max(1, 4096 // BLK)
            _bias_gelu_kernel[(triton.cdiv(rows, RBG), triton.cdiv(N4, BLK))](
                hdn, b_fc, rows, N4,
                RB=RBG, BLK=BLK, num_warps=4,
            )

            # 7) MLP down-projection, then fused bias + residual (in place on x1)
            m = torch.mm(hdn, w_mp_t)  # (rows, C) fp16
            del hdn
            _res_bias_add_kernel[row_grid](
                x1, m, b_mp, rows, C,
                RB=RB, BC=BC, num_warps=4,
            )

            return x1.view(B, T, C)


batch_size = 128
max_seqlen = 1024
seq_len = 512
n_embd = 768
n_head = 8
attn_pdrop = 0.0
resid_pdrop = 0.0


def get_inputs():
    return [torch.rand(batch_size, seq_len, n_embd)]


def get_init_inputs():
    return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]
