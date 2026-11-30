import math

import torch
import torch.nn as nn
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Reference-compatible submodules (same parameter / buffer names and order)
# ----------------------------------------------------------------------------
class NewGELU(nn.Module):
    def __init__(self):
        super(NewGELU, self).__init__()

    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


class CausalSelfAttention(nn.Module):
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


# ----------------------------------------------------------------------------
# LayerNorm kernel (one row per program, FP32)
# ----------------------------------------------------------------------------
@triton.jit
def _layernorm_kernel(X, W, B, Y, N, stride_x, stride_y, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(W + cols, mask=mask, other=0.0)
    b = tl.load(B + cols, mask=mask, other=0.0)
    tl.store(Y + row * stride_y + cols, xc * rstd * w + b, mask=mask)


# ----------------------------------------------------------------------------
# Linear: C = act(A @ W^T + bias) (+ R)   (TF32 tensor cores, FP32 accumulate)
# ----------------------------------------------------------------------------
_GEMM_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_stages=4, num_warps=4),
]


@triton.autotune(configs=_GEMM_CONFIGS, key=["M", "N", "K", "ACT", "HAS_RES"])
@triton.heuristics({"EVEN_K": lambda args: args["K"] % args["BLOCK_K"] == 0})
@triton.jit
def _linear_kernel(A, W, Bias, R, C, M, N, K,
                   stride_am, stride_wn, stride_rm, stride_cm,
                   ACT: tl.constexpr, HAS_RES: tl.constexpr,
                   BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                   GROUP_M: tl.constexpr, EVEN_K: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    # wrap out-of-range rows/cols for loads (stores are masked)
    rm = (offs_m % M).to(tl.int64)
    rn = (offs_n % N).to(tl.int64)

    a_ptrs = A + rm[:, None] * stride_am + offs_k[None, :]
    w_ptrs = W + rn[None, :] * stride_wn + offs_k[:, None]  # (BLOCK_K, BLOCK_N), K-major

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            w = tl.load(w_ptrs)
        else:
            kmask = (k * BLOCK_K + offs_k) < K
            a = tl.load(a_ptrs, mask=kmask[None, :], other=0.0)
            w = tl.load(w_ptrs, mask=kmask[:, None], other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    nmask = offs_n < N
    bias = tl.load(Bias + offs_n, mask=nmask, other=0.0)
    acc = acc + bias[None, :]

    if ACT == 1:
        # NewGELU: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
        u = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        t = 1.0 - 2.0 / (tl.exp(2.0 * u) + 1.0)
        acc = 0.5 * acc * (1.0 + t)

    om = offs_m.to(tl.int64)
    mask = (offs_m < M)[:, None] & nmask[None, :]
    if HAS_RES:
        r = tl.load(R + om[:, None] * stride_rm + offs_n[None, :], mask=mask, other=0.0)
        acc = acc + r
    tl.store(C + om[:, None] * stride_cm + offs_n[None, :], acc, mask=mask)


# ----------------------------------------------------------------------------
# Causal flash attention reading q/k/v straight from the fused qkv buffer.
# Head dim (96) is split into two power-of-2 chunks (64 + 32) to avoid padding.
# ----------------------------------------------------------------------------
@triton.jit
def _load2(ptrs, rmask, cmask, HAS_R: tl.constexpr, HAS_C: tl.constexpr):
    if HAS_R:
        if HAS_C:
            x = tl.load(ptrs, mask=rmask[:, None] & cmask[None, :], other=0.0)
        else:
            x = tl.load(ptrs, mask=rmask[:, None], other=0.0)
    else:
        if HAS_C:
            x = tl.load(ptrs, mask=cmask[None, :], other=0.0)
        else:
            x = tl.load(ptrs)
    return x


@triton.jit
def _attn_inner(acc0, acc1, l_i, m_i, q0, q1, k_base, v_base, stride_t,
                offs_m, offs_n, d0, d1, d1m, lo, hi, T,
                BLOCK_N: tl.constexpr, MASKED: tl.constexpr, HAS_DM: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        cols = start_n + offs_n
        cmask = cols < T
        kT0 = _load2(k_base + cols[None, :] * stride_t + d0[:, None], d0, cmask, False, MASKED)
        kT1 = _load2(k_base + cols[None, :] * stride_t + d1[:, None], d1m, cmask, HAS_DM, MASKED)
        s = tl.dot(q0, kT0) + tl.dot(q1, kT1)
        if MASKED:
            keep = (offs_m[:, None] >= cols[None, :]) & cmask[None, :]
            s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc0 = acc0 * alpha[:, None]
        acc1 = acc1 * alpha[:, None]
        v0 = _load2(v_base + cols[:, None] * stride_t + d0[None, :], cmask, d0, MASKED, False)
        v1 = _load2(v_base + cols[:, None] * stride_t + d1[None, :], cmask, d1m, MASKED, HAS_DM)
        acc0 += tl.dot(p, v0)
        acc1 += tl.dot(p, v1)
        m_i = m_new
    return acc0, acc1, l_i, m_i


_ATTN_CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_stages=2, num_warps=8),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_stages=3, num_warps=8),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_stages=3, num_warps=4),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_stages=3, num_warps=4),
]


@triton.autotune(configs=_ATTN_CONFIGS, key=["T", "H", "HEAD_DIM"])
@triton.jit
def _attn_fwd_kernel(QKV, Y, T, H, C,
                     stride_qb, stride_qt, stride_yb, stride_yt, qk_scale,
                     HEAD_DIM: tl.constexpr, D0: tl.constexpr, D1: tl.constexpr,
                     HAS_DM: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_m = tl.cdiv(T, BLOCK_M)
    start_m = num_m - 1 - tl.program_id(0)  # heaviest tiles first
    bh = tl.program_id(1)
    b = (bh // H).to(tl.int64)
    h = bh % H

    q_base = QKV + b * stride_qb + h * HEAD_DIM
    k_base = q_base + C
    v_base = q_base + 2 * C

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    d0 = tl.arange(0, D0)
    d1 = D0 + tl.arange(0, D1)
    d1m = d1 < HEAD_DIM
    m_mask = offs_m < T

    q0 = _load2(q_base + offs_m[:, None] * stride_qt + d0[None, :], m_mask, d0, True, False)
    q1 = _load2(q_base + offs_m[:, None] * stride_qt + d1[None, :], m_mask, d1m, True, HAS_DM)
    q0 = q0 * qk_scale
    q1 = q1 * qk_scale

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, D0), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, D1), dtype=tl.float32)

    # fully visible blocks (strictly below the diagonal tile): no masking
    acc0, acc1, l_i, m_i = _attn_inner(acc0, acc1, l_i, m_i, q0, q1, k_base, v_base, stride_qt,
                                       offs_m, offs_n, d0, d1, d1m,
                                       0, start_m * BLOCK_M, T,
                                       BLOCK_N, False, HAS_DM)
    # diagonal tile: causal + bounds masking
    hi = tl.minimum((start_m + 1) * BLOCK_M, T)
    acc0, acc1, l_i, m_i = _attn_inner(acc0, acc1, l_i, m_i, q0, q1, k_base, v_base, stride_qt,
                                       offs_m, offs_n, d0, d1, d1m,
                                       start_m * BLOCK_M, hi, T,
                                       BLOCK_N, True, HAS_DM)

    inv_l = 1.0 / l_i
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]

    y_base = Y + b * stride_yb + h * HEAD_DIM
    tl.store(y_base + offs_m[:, None] * stride_yt + d0[None, :], acc0, mask=m_mask[:, None])
    tl.store(y_base + offs_m[:, None] * stride_yt + d1[None, :], acc1,
             mask=m_mask[:, None] & d1m[None, :])


# ----------------------------------------------------------------------------
# Host wrappers
# ----------------------------------------------------------------------------
def _layernorm(x2d, ln):
    M, N = x2d.shape
    y = torch.empty_like(x2d)
    BLOCK = triton.next_power_of_2(N)
    nw = 4 if BLOCK <= 1024 else 8
    _layernorm_kernel[(M,)](x2d, ln.weight, ln.bias, y, N, x2d.stride(0), y.stride(0),
                            ln.eps, BLOCK=BLOCK, num_warps=nw)
    return y


def _linear(a, weight, bias, act=0, residual=None):
    M, K = a.shape
    N = weight.shape[0]
    w = weight.contiguous()
    out = torch.empty((M, N), device=a.device, dtype=torch.float32)
    has_res = residual is not None
    r = residual if has_res else out
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _linear_kernel[grid](a, w, bias, r, out, M, N, K,
                         a.stride(0), w.stride(0), r.stride(0), out.stride(0),
                         ACT=act, HAS_RES=has_res)
    return out


def _split_head_dim(hd):
    d0 = 1 << (hd.bit_length() - 1)  # largest power of 2 <= hd
    rem = hd - d0
    if rem == 0:
        if hd >= 32:
            return hd // 2, hd // 2, False
        return hd, 16, True  # degenerate tiny head dim: pad second chunk fully
    d1 = max(16, triton.next_power_of_2(rem))
    return d0, d1, (d0 + d1) != hd


def _causal_attention(qkv, B, T, C, H):
    hd = C // H
    D0, D1, has_dm = _split_head_dim(hd)
    y = torch.empty((B * T, C), device=qkv.device, dtype=torch.float32)
    qk_scale = (1.0 / math.sqrt(hd)) * 1.4426950408889634
    grid = lambda META: (triton.cdiv(T, META["BLOCK_M"]), B * H)
    _attn_fwd_kernel[grid](qkv, y, T, H, C,
                           T * qkv.stride(0), qkv.stride(0), T * y.stride(0), y.stride(0),
                           qk_scale,
                           HEAD_DIM=hd, D0=D0, D1=D1, HAS_DM=has_dm)
    return y


# ----------------------------------------------------------------------------
# Optimized model
# ----------------------------------------------------------------------------
class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc=nn.Linear(n_embd, 4 * n_embd),
            c_proj=nn.Linear(4 * n_embd, n_embd),
            act=NewGELU(),
            dropout=nn.Dropout(resid_pdrop),
        ))
        self.n_head = n_head
        self.n_embd = n_embd

    def forward(self, x):
        B, T, C = x.shape
        x2 = x.contiguous().view(B * T, C)
        if x2.dtype != torch.float32:
            x2 = x2.float()

        # attention branch
        h = _layernorm(x2, self.ln_1)
        qkv = _linear(h, self.attn.c_attn.weight, self.attn.c_attn.bias)
        y = _causal_attention(qkv, B, T, C, self.n_head)
        x1 = _linear(y, self.attn.c_proj.weight, self.attn.c_proj.bias, residual=x2)

        # MLP branch
        h2 = _layernorm(x1, self.ln_2)
        f = _linear(h2, self.mlp.c_fc.weight, self.mlp.c_fc.bias, act=1)
        out = _linear(f, self.mlp.c_proj.weight, self.mlp.c_proj.bias, residual=x1)
        return out.view(B, T, C)
