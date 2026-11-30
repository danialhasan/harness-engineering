import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    TensorDescriptor = None


# H100 numerical accuracy and timing remain to be verified on the target GPU.


@triton.jit
def _cast_weight_tile(Source, Target, tile, SIZE: tl.constexpr, BLOCK: tl.constexpr):
    i = tile * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(Source + i, i < SIZE, other=0.0)
    tl.store(Target + i, w.to(tl.float16), i < SIZE)


@triton.jit
def _pack_weights(
    QKV, Proj, Up, Down,
    QKV16, Proj16, Up16, Down16,
    SQUARE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    nq: tl.constexpr = tl.cdiv(3 * SQUARE, BLOCK)
    np: tl.constexpr = tl.cdiv(SQUARE, BLOCK)
    nu: tl.constexpr = tl.cdiv(4 * SQUARE, BLOCK)

    if tile < nq:
        _cast_weight_tile(QKV, QKV16, tile, 3 * SQUARE, BLOCK)
    elif tile < nq + np:
        _cast_weight_tile(Proj, Proj16, tile - nq, SQUARE, BLOCK)
    elif tile < nq + np + nu:
        _cast_weight_tile(Up, Up16, tile - nq - np, 4 * SQUARE, BLOCK)
    else:
        _cast_weight_tile(Down, Down16, tile - nq - np - nu, 4 * SQUARE, BLOCK)


@triton.jit
def _layer_norm(
    X, Weight, Bias, Y, rows,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, BC)
    offsets = r[:, None].to(tl.int64) * C + c[None, :]
    valid = (r[:, None] < rows) & (c[None, :] < C)

    x = tl.load(X + offsets, valid, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) * (1.0 / C)
    centered = tl.where(c[None, :] < C, x - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) * (1.0 / C)
    w = tl.load(Weight + c, c < C, other=0.0).to(tl.float32)
    b = tl.load(Bias + c, c < C, other=0.0).to(tl.float32)
    y = centered * tl.rsqrt(var + EPS)[:, None] * w[None, :] + b[None, :]
    tl.store(Y + offsets, y.to(tl.float16), valid)


@triton.jit
def _projection(
    X, W, Bias, Residual, Y, rows,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    GELU: tl.constexpr,
    ADD_RESIDUAL: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    pid = tl.program_id(0)
    m_tiles = tl.cdiv(rows, BM)
    n_tiles: tl.constexpr = tl.cdiv(N, BN)
    group_tiles: tl.constexpr = GROUP_M * n_tiles
    first_m = (pid // group_tiles) * GROUP_M
    live_m = tl.minimum(m_tiles - first_m, GROUP_M)
    in_group = pid % group_tiles
    start_m = (first_m + in_group % live_m) * BM
    start_n = (in_group // live_m) * BN

    m = start_m + tl.arange(0, BM)
    n = start_n + tl.arange(0, BN)
    k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for tile_k in range(tl.cdiv(K, BK)):
        start_k = tile_k * BK
        if USE_TMA:
            a = X.load([start_m, start_k])
            b = W.load([start_n, start_k])
        else:
            kk = start_k + k
            a = tl.load(
                X + m[:, None].to(tl.int64) * K + kk[None, :],
                (m[:, None] < rows) & (kk[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                W + n[:, None].to(tl.int64) * K + kk[None, :],
                (n[:, None] < N) & (kk[None, :] < K),
                other=0.0,
            )
        acc = tl.dot(a, tl.trans(b), acc)

    value = acc + tl.load(Bias + n, n < N, other=0.0)[None, :]
    if GELU:
        u = 0.7978845608028654 * (
            value + 0.044715 * value * value * value
        )
        t = tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[u],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        value = 0.5 * value * (1.0 + t)

    offsets = m[:, None].to(tl.int64) * N + n[None, :]
    valid = (m[:, None] < rows) & (n[None, :] < N)
    if ADD_RESIDUAL:
        value += tl.load(Residual + offsets, valid, other=0.0)
    tl.store(Y + offsets, value, valid)


@triton.jit
def _attention_tile(
    q, K, V, q_pos, d, kv_start, seq, acc, normalizer, maximum,
    C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    DIAGONAL: tl.constexpr,
):
    kv_pos = kv_start + tl.arange(0, BLOCK)
    offsets = kv_pos[:, None].to(tl.int64) * (3 * C) + d[None, :]
    valid = (kv_pos[:, None] < seq) & (d[None, :] < HEAD_DIM)
    k = tl.load(K + offsets, valid, other=0.0)
    v = tl.load(V + offsets, valid, other=0.0)

    score = tl.dot(q, tl.trans(k)) * SCALE_LOG2
    if DIAGONAL:
        causal = (kv_pos[None, :] <= q_pos[:, None]) & (kv_pos[None, :] < seq)
        score = tl.where(causal, score, -float("inf"))

    next_max = tl.maximum(maximum, tl.max(score, axis=1))
    scale = tl.exp2(maximum - next_max)
    p = tl.exp2(score - next_max[:, None])
    acc = tl.dot(p.to(tl.float16), v, acc * scale[:, None])
    normalizer = normalizer * scale + tl.sum(p, axis=1)
    return acc, normalizer, next_max


@triton.jit
def _causal_attention(
    QKV, Y, seq,
    C: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    BD: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
):
    pid = tl.program_id(0)
    seq_tiles = tl.cdiv(seq, BLOCK)
    bh = pid // seq_tiles
    batch = bh // HEADS
    head = bh % HEADS
    q_start = (pid % seq_tiles) * BLOCK
    q_pos = q_start + tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    batch_token = batch.to(tl.int64) * seq
    head_offset = head * HEAD_DIM

    base = QKV + batch_token * (3 * C) + head_offset
    valid = (q_pos[:, None] < seq) & (d[None, :] < HEAD_DIM)
    q = tl.load(
        base + q_pos[:, None].to(tl.int64) * (3 * C) + d[None, :],
        valid,
        other=0.0,
    )

    acc = tl.zeros((BLOCK, BD), dtype=tl.float32)
    normalizer = tl.zeros((BLOCK,), dtype=tl.float32)
    maximum = tl.full((BLOCK,), -float("inf"), dtype=tl.float32)

    for start in range(0, q_start, BLOCK):
        acc, normalizer, maximum = _attention_tile(
            q, base + C, base + 2 * C, q_pos, d, start, seq,
            acc, normalizer, maximum, C, HEAD_DIM, BLOCK, SCALE_LOG2, False,
        )
    acc, normalizer, maximum = _attention_tile(
        q, base + C, base + 2 * C, q_pos, d, q_start, seq,
        acc, normalizer, maximum, C, HEAD_DIM, BLOCK, SCALE_LOG2, True,
    )

    offsets = (batch_token + q_pos[:, None]) * C + head_offset + d[None, :]
    tl.store(Y + offsets, (acc / normalizer[:, None]).to(tl.float16), valid)


def _norm_half(x, layer, rows, channels):
    y = torch.empty((rows, channels), device=x.device, dtype=torch.float16)
    row_tile = 4
    _layer_norm[(triton.cdiv(rows, row_tile),)](
        x, layer.weight.contiguous(), layer.bias.contiguous(), y, rows,
        channels, layer.eps, row_tile, triton.next_power_of_2(channels),
        num_warps=4,
    )
    return y


def _linear(x, weight, bias, use_tma, *, gelu=False, residual=None):
    rows, inner = x.shape
    cols = weight.shape[0]
    dtype = torch.float16 if residual is None else torch.float32
    y = torch.empty((rows, cols), device=x.device, dtype=dtype)

    bm = bn = 128 if rows >= 2048 else 64
    bk = 64
    use_tma = (
        use_tma and rows % bm == 0 and cols % bn == 0 and inner % bk == 0
    )
    if use_tma:
        x_arg = TensorDescriptor.from_tensor(x, [bm, bk])
        w_arg = TensorDescriptor.from_tensor(weight, [bn, bk])
    else:
        x_arg, w_arg = x, weight

    grid = (triton.cdiv(rows, bm) * triton.cdiv(cols, bn),)
    _projection[grid](
        x_arg, w_arg, bias.contiguous(),
        x if residual is None else residual, y, rows,
        cols, inner, bm, bn, bk, 8, gelu, residual is not None, use_tma,
        num_warps=4,
        num_stages=3,
    )
    return y


class NewGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (
            1.0 + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
            )
        )


class CausalSelfAttention(nn.Module):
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

    def forward(self, x):
        batch, seq, channels = x.shape
        head_dim = channels // self.n_head
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(batch, seq, self.n_head, head_dim).transpose(1, 2)
        k = k.view(batch, seq, self.n_head, head_dim).transpose(1, 2)
        v = v.view(batch, seq, self.n_head, head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
        scores = scores.masked_fill(self.bias[:, :, :seq, :seq] == 0, -float("inf"))
        p = self.attn_dropout(F.softmax(scores, dim=-1))
        y = (p @ v).transpose(1, 2).contiguous().view(batch, seq, channels)
        return self.resid_dropout(self.c_proj(y))


class ModelNew(nn.Module):
    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(
            n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen
        )
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc=nn.Linear(n_embd, 4 * n_embd),
            c_proj=nn.Linear(4 * n_embd, n_embd),
            act=NewGELU(),
            dropout=nn.Dropout(resid_pdrop),
        ))

    def _eager(self, x):
        x = x + self.attn(self.ln_1(x))
        m = self.mlp
        return x + m.dropout(m.c_proj(m.act(m.c_fc(self.ln_2(x)))))

    def forward(self, x):
        batch, seq, channels = x.shape
        attn = self.attn
        m = self.mlp
        heads = attn.n_head
        head_dim = channels // heads
        rows = batch * seq
        dropout_active = any(
            d.training and d.p > 0
            for d in (attn.attn_dropout, attn.resid_dropout, m.dropout)
        )

        if (
            not x.is_cuda
            or torch.version.cuda is None
            or x.dtype != torch.float32
            or rows == 0
            or channels != attn.n_embd
            or channels > 8192
            or head_dim > 128
            or seq > attn.bias.size(-1)
            or dropout_active
        ):
            return self._eager(x)

        major, _ = torch.cuda.get_device_capability(x.device)
        if major < 8:
            return self._eager(x)
        use_tma = major >= 9 and TensorDescriptor is not None

        with torch.cuda.device(x.device):
            x = x.contiguous()
            wq = attn.c_attn.weight.contiguous()
            wo = attn.c_proj.weight.contiguous()
            wu = m.c_fc.weight.contiguous()
            wd = m.c_proj.weight.contiguous()
            wq16 = torch.empty_like(wq, dtype=torch.float16)
            wo16 = torch.empty_like(wo, dtype=torch.float16)
            wu16 = torch.empty_like(wu, dtype=torch.float16)
            wd16 = torch.empty_like(wd, dtype=torch.float16)

            square = channels * channels
            block = 1024
            tiles = (
                triton.cdiv(3 * square, block)
                + triton.cdiv(square, block)
                + 2 * triton.cdiv(4 * square, block)
            )
            _pack_weights[(tiles,)](
                wq, wo, wu, wd, wq16, wo16, wu16, wd16, square, block,
                num_warps=4,
            )

            norm = _norm_half(x, self.ln_1, rows, channels)
            qkv = _linear(norm, wq16, attn.c_attn.bias, use_tma)
            attended = torch.empty(
                (rows, channels), device=x.device, dtype=torch.float16
            )
            tile = 64
            _causal_attention[(batch * heads * triton.cdiv(seq, tile),)](
                qkv, attended, seq, channels, heads, head_dim, tile,
                max(16, triton.next_power_of_2(head_dim)),
                math.log2(math.e) / math.sqrt(head_dim),
                num_warps=4,
                num_stages=2,
            )

            residual = _linear(
                attended, wo16, attn.c_proj.bias, use_tma, residual=x
            )
            norm = _norm_half(residual, self.ln_2, rows, channels)
            hidden = _linear(norm, wu16, m.c_fc.bias, use_tma, gelu=True)
            y = _linear(
                hidden, wd16, m.c_proj.bias, use_tma, residual=residual
            )
            return y.view(batch, seq, channels)
