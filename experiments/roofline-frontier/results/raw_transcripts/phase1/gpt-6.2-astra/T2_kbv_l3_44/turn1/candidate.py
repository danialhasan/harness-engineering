# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MiniGPT with FP32 storage and accumulation and TF32 tensor-core products.

CPU emulation checked tile bounds and numerical agreement on uneven shapes.
H100 execution and timing remain unverified.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _tf32(x):
    bits = tl.inline_asm_elementwise(
        "cvt.rna.tf32.f32 $0, $1;",
        constraints="=r,f",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _norm_kernel(
    X, W, B, Y, M, C: tl.constexpr, EPS: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, COLS)
    idx = row.to(tl.int64)[:, None] * C + col[None, :]
    valid = (row[:, None] < M) & (col[None, :] < C)

    x = tl.load(X + idx, valid, other=0.0)
    mean = tl.sum(x, 1) / C
    centered = tl.where(col[None, :] < C, x - mean[:, None], 0.0)
    inv_std = tl.rsqrt(tl.sum(centered * centered, 1) / C + EPS)
    w = tl.load(W + col, col < C, other=0.0)
    b = tl.load(B + col, col < C, other=0.0)
    y = centered * inv_std[:, None] * w[None, :] + b[None, :]

    # The sole consumer of this temporary is a tensor-core projection.
    tl.store(Y + idx, _tf32(y), valid)


@triton.jit
def _round_weight_kernel(W, Packed, SIZE, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(W + idx, idx < SIZE, other=0.0)
    tl.store(Packed + idx, _tf32(w), idx < SIZE)


@triton.jit
def _linear_kernel(
    X, W, B, Skip, Y, M, N: tl.constexpr, K: tl.constexpr,
    GELU: tl.constexpr, RESIDUAL: tl.constexpr, PACKED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_m = tl.cdiv(M, BM)
    tiles_n = tl.cdiv(N, BN)
    first_m = (pid // (8 * tiles_n)) * 8
    group_m = tl.minimum(tiles_m - first_m, 8)
    local = pid % (8 * tiles_n)
    row = (first_m + local % group_m) * BM + tl.arange(0, BM)
    col = (local // group_m) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)

    a_base = X + row.to(tl.int64)[:, None] * K
    w_base = W + col.to(tl.int64)[:, None] * K
    acc = tl.full((BM, BN), 0, tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + inner
        k_valid = (K % BK == 0) | (k < K)
        a = tl.load(
            a_base + k[None, :],
            (row[:, None] < M) & k_valid[None, :],
            other=0.0,
        )
        w = tl.load(
            w_base + k[None, :],
            (col[:, None] < N) & k_valid[None, :],
            other=0.0,
        )
        if not PACKED:
            w = _tf32(w)
        acc += tl.dot(a, tl.trans(w), allow_tf32=True)

    bias = tl.load(B + col, col < N, other=0.0)
    acc += bias[None, :]
    idx = row.to(tl.int64)[:, None] * N + col[None, :]
    valid = (row[:, None] < M) & (col[None, :] < N)

    if GELU:
        arg = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc)
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[arg],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        acc = (0.5 * acc) * (1.0 + t)

    if RESIDUAL:
        acc += tl.load(Skip + idx, valid, other=0.0)
    else:
        # QKV and activated MLP outputs feed directly into TF32 products.
        acc = _tf32(acc)
    tl.store(Y + idx, acc, valid)


@triton.jit
def _attention_kernel(
    QKV, Out, T, C: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    SCALE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr,
):
    tiles = tl.cdiv(T, BQ)
    q_tile = tl.program_id(0) % tiles
    bh = tl.program_id(0) // tiles
    batch = (bh // H).to(tl.int64)
    head = bh % H
    qrow = q_tile * BQ + tl.arange(0, BQ)
    kcol = tl.arange(0, BK)
    d = tl.arange(0, BD)

    base = QKV + batch * T * (3 * C) + head * D
    qoff = qrow.to(tl.int64)[:, None] * (3 * C) + d[None, :]
    q = tl.load(base + qoff, (qrow[:, None] < T) & (d[None, :] < D), 0.0)
    maximum = tl.full((BQ,), -float("inf"), tl.float32)
    denom = tl.full((BQ,), 0, tl.float32)
    total = tl.full((BQ, BD), 0, tl.float32)

    for start in range(0, (q_tile + 1) * BQ, BK):
        key = start + kcol
        koff = key.to(tl.int64)[:, None] * (3 * C) + d[None, :]
        valid = (key[:, None] < T) & (d[None, :] < D)
        k = tl.load(base + C + koff, valid, 0.0)
        v = tl.load(base + 2 * C + koff, valid, 0.0)

        score = tl.dot(q, tl.trans(k), allow_tf32=True) * SCALE
        score = tl.where(
            (key[None, :] <= qrow[:, None]) & (key[None, :] < T),
            score,
            -float("inf"),
        )
        new_max = tl.maximum(maximum, tl.max(score, 1))
        old_scale = tl.exp2(maximum - new_max)
        p = tl.exp2(score - new_max[:, None])
        denom = denom * old_scale + tl.sum(p, 1)
        total = total * old_scale[:, None] + tl.dot(_tf32(p), v, allow_tf32=True)
        maximum = new_max

    out_idx = (batch * T + qrow.to(tl.int64))[:, None] * C + head * D + d[None, :]
    tl.store(
        Out + out_idx,
        _tf32(total / denom[:, None]),
        (qrow[:, None] < T) & (d[None, :] < D),
    )


def _norm(x, weight, bias, eps):
    rows, width = x.shape
    y = torch.empty_like(x)
    _norm_kernel[(triton.cdiv(rows, 4),)](
        x, weight.contiguous(), bias.contiguous(), y, rows, width, eps,
        4, triton.next_power_of_2(width), num_warps=4,
    )
    return y


def _linear(x, weight, bias, residual=None, gelu=False):
    rows, inner = x.shape
    cols = weight.shape[0]
    weight = weight.contiguous()
    packed = rows >= 512
    if packed:
        # Many row tiles share these weights. Round each weight once per call.
        rounded = torch.empty_like(weight)
        _round_weight_kernel[(triton.cdiv(weight.numel(), 1024),)](
            weight, rounded, weight.numel(), 1024, num_warps=4,
        )
        weight = rounded

    y = x.new_empty((rows, cols))
    bm = 64 if rows >= 64 else 32
    bn = 128 if cols >= 128 else 32
    grid = (triton.cdiv(rows, bm) * triton.cdiv(cols, bn),)
    _linear_kernel[grid](
        x, weight, bias.contiguous(), residual if residual is not None else x, y,
        rows, cols, inner, gelu, residual is not None, packed, bm, bn, 32,
        num_warps=4, num_stages=3,
    )
    return y


def _fast(x, heads, eps1, eps2, params):
    batch, length, width = x.shape
    dim = width // heads
    g1, b1, wq, bq, wo, bo, g2, b2, wu, bu, wd, bd = params
    x = x.contiguous().view(batch * length, width)
    qkv = _linear(_norm(x, g1, b1, eps1), wq, bq)
    attended = torch.empty_like(x)
    _attention_kernel[(triton.cdiv(length, 64) * batch * heads,)](
        qkv, attended, length, width, heads, dim,
        math.log2(math.e) / math.sqrt(dim),
        64, 32, max(16, triton.next_power_of_2(dim)),
        num_warps=4, num_stages=1,
    )
    del qkv
    skip = _linear(attended, wo, bo, residual=x)
    hidden = _linear(_norm(skip, g2, b2, eps2), wu, bu, gelu=True)
    return _linear(hidden, wd, bd, residual=skip).view(batch, length, width)


def _torch_forward(x, mask, heads, eps1, eps2, params, dropout):
    batch, length, width = x.shape
    dim = width // heads
    g1, b1, wq, bq, wo, bo, g2, b2, wu, bu, wd, bd = params
    pa, po, pm = dropout
    norm = F.layer_norm(x, (width,), g1, b1, eps1)
    qkv = F.linear(norm, wq, bq).reshape(batch, length, 3, heads, dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(dim))
    scores = scores.masked_fill(mask[:, :, :length, :length] == 0, -float("inf"))
    y = F.dropout(scores.softmax(-1), pa) @ v
    y = y.transpose(1, 2).reshape(batch, length, width)
    skip = x + F.dropout(F.linear(y, wo, bo), po)
    norm = F.layer_norm(skip, (width,), g2, b2, eps2)
    hidden = F.gelu(F.linear(norm, wu, bu), approximate="tanh")
    return skip + F.dropout(F.linear(hidden, wd, bd), pm)


class _DifferentiableBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, heads, eps1, eps2, *params):
        ctx.save_for_backward(x, mask, *params)
        ctx.config = heads, eps1, eps2
        with torch.cuda.device(x.device):
            return _fast(x, heads, eps1, eps2, params)

    @staticmethod
    def backward(ctx, grad):
        x, mask, *params = ctx.saved_tensors
        needs = (ctx.needs_input_grad[0], *ctx.needs_input_grad[5:])
        with torch.enable_grad():
            tensors = [
                t.detach().requires_grad_(need)
                for t, need in zip((x, *params), needs)
            ]
            y = _torch_forward(
                tensors[0], mask, *ctx.config, tensors[1:], (0.0, 0.0, 0.0),
            )
            active = [t for t in tensors if t.requires_grad]
            partials = iter(torch.autograd.grad(y, active, grad))
        grads = [next(partials) if need else None for need in needs]
        return (grads[0], None, None, None, None, *grads[1:])


class NewGELU(nn.Module):
    def forward(self, x):
        return F.gelu(x, approximate="tanh")


class _Attention(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(max_seqlen, max_seqlen)).view(
                1, 1, max_seqlen, max_seqlen
            ),
        )
        self.n_head = n_head
        self.n_embd = n_embd


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = _Attention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc=nn.Linear(n_embd, 4 * n_embd),
            c_proj=nn.Linear(4 * n_embd, n_embd),
            act=NewGELU(),
            dropout=nn.Dropout(resid_pdrop),
        ))

    def forward(self, x):
        _, length, width = x.shape
        a = self.attn
        if width != a.n_embd or length > a.bias.size(-1):
            raise ValueError("Input dimensions do not match the configured block shape")

        params = (
            self.ln_1.weight, self.ln_1.bias, a.c_attn.weight, a.c_attn.bias,
            a.c_proj.weight, a.c_proj.bias, self.ln_2.weight, self.ln_2.bias,
            self.mlp.c_fc.weight, self.mlp.c_fc.bias,
            self.mlp.c_proj.weight, self.mlp.c_proj.bias,
        )
        dropout = tuple(
            m.p if m.training else 0.0
            for m in (a.attn_dropout, a.resid_dropout, self.mlp.dropout)
        )
        config = a.n_head, self.ln_1.eps, self.ln_2.eps
        if (
            not x.is_cuda or x.dtype != torch.float32 or not x.numel()
            or any(dropout) or width // a.n_head > 256
        ):
            return _torch_forward(x, a.bias, *config, params, dropout).float()

        if torch.is_grad_enabled() and (
            x.requires_grad or any(p.requires_grad for p in params)
        ):
            return _DifferentiableBlock.apply(x, a.bias, *config, *params)

        with torch.cuda.device(x.device):
            return _fast(x, *config, params)
