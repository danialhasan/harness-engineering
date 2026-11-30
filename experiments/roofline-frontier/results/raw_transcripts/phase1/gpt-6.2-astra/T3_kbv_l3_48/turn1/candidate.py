"""FP32 Mamba-2 SSD forward. Kernel indexing was checked on CPU.
CUDA compilation, numerical validation on H100, and timing remain unverified.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.opt_einsum as opt_einsum
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _short_ssd(
    X, B, C, Prefix, Initial, Y,
    H: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
    L: tl.constexpr, Q: tl.constexpr, R: tl.constexpr,
    D: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
    HAS_INITIAL: tl.constexpr, SCALE_B: tl.constexpr, SCALE_C: tl.constexpr,
):
    # One program owns both chunks for a head and a tile of output channels.
    pid = tl.program_id(0)
    tiles = tl.cdiv(P, V)
    bh = (pid // tiles).to(tl.int64)
    p = (pid % tiles) * V + tl.arange(0, V)
    r = tl.arange(0, R)
    n = tl.arange(0, D)
    k = tl.arange(0, K)
    base = (bh // H) * Q * L * H + bh % H

    state = tl.full((D, V), 0, tl.float32)
    if HAS_INITIAL:
        state = tl.load(
            Initial + bh * P * N + p[None, :] * N + n[:, None],
            (n[:, None] < N) & (p[None, :] < P), 0,
        ).to(tl.float32)

    for q in tl.static_range(Q):
        row = base + q * L * H
        logs = Prefix + (bh * Q + q) * L
        a = tl.load(logs + r, r < L, 0)
        c = tl.load(
            C + (row + r[:, None] * H) * N + n[None, :],
            (r[:, None] < L) & (n[None, :] < N), 0,
        ).to(tl.float32)
        diag = tl.full((R, V), 0, tl.float32)
        delta = tl.full((D, V), 0, tl.float32)
        if q + 1 < Q:
            tail = tl.load(logs + (L - 1))

        for j in range(tl.cdiv(L, K)):
            s = j * K + k
            b = tl.load(
                B + (row + s[:, None] * H) * N + n[None, :],
                (s[:, None] < L) & (n[None, :] < N), 0,
            ).to(tl.float32)
            x = tl.load(
                X + (row + s[:, None] * H) * P + p[None, :],
                (s[:, None] < L) & (p[None, :] < P), 0,
            ).to(tl.float32)
            a_s = tl.load(logs + s, s < L, 0)

            cb = tl.dot(c, tl.trans(b), input_precision="ieee")
            valid = (s[None, :] <= r[:, None]) & (s[None, :] < L)
            log_weight = tl.where(valid, a[:, None] - a_s[None, :], 0.0)
            w = cb * tl.where(valid, libdevice.exp(log_weight), 0.0)
            diag = tl.dot(w, x, acc=diag, input_precision="ieee")

            # Reuse the same B and X tiles to build the next chunk's state.
            if q + 1 < Q:
                decay = libdevice.exp(tl.where(s < L, tail - a_s, -float("inf")))
                if SCALE_B:
                    delta = tl.dot(
                        tl.trans(b * decay[:, None]), x,
                        acc=delta, input_precision="ieee",
                    )
                else:
                    delta = tl.dot(
                        tl.trans(b), x * decay[:, None],
                        acc=delta, input_precision="ieee",
                    )

        if HAS_INITIAL or q > 0:
            out_scale = libdevice.exp(a)
            if SCALE_C:
                off = tl.dot(c * out_scale[:, None], state, input_precision="ieee")
            else:
                off = tl.dot(c, state, input_precision="ieee") * out_scale[:, None]
            diag = libdevice.add_rn(diag, off)

        tl.store(
            Y + (row + r[:, None] * H) * P + p[None, :], diag,
            (r[:, None] < L) & (p[None, :] < P),
        )

        if q + 1 < Q:
            if HAS_INITIAL:
                state = delta + libdevice.mul_rn(state, libdevice.exp(tail))
            else:
                state = delta


@triton.jit
def _batch_mm(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              T: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.cdiv(N, T)
    tiles = tl.cdiv(M, T) * cols
    batch = (pid // tiles).to(tl.int64)
    m = ((pid % tiles) // cols) * T + tl.arange(0, T)
    n = (pid % cols) * T + tl.arange(0, T)
    d = tl.arange(0, T)
    acc = tl.full((T, T), 0, tl.float32)

    for j in range(tl.cdiv(K, T)):
        k = j * T + d
        a = tl.load(
            A + (batch * M + m[:, None]) * K + k[None, :],
            (m[:, None] < M) & (k[None, :] < K), 0,
        )
        b = tl.load(
            B + (batch * K + k[:, None]) * N + n[None, :],
            (k[:, None] < K) & (n[None, :] < N), 0,
        )
        acc = tl.dot(a, b, acc=acc, input_precision="ieee")

    tl.store(
        C + (batch * M + m[:, None]) * N + n[None, :], acc,
        (m[:, None] < M) & (n[None, :] < N),
    )


def _mm(a, b):
    if not a.is_cuda:
        return a @ b
    m, k = a.shape[-2:]
    n = b.shape[-1]
    out = a.new_empty((*a.shape[:-2], m, n))
    count = a.numel() // (m * k)
    grid = (count * triton.cdiv(m, 16) * triton.cdiv(n, 16),)
    _batch_mm[grid](a.contiguous(), b.contiguous(), out, m, n, k, 16)
    return out


def _causal_weights(prefix):
    t = torch.arange(prefix.shape[-1], device=prefix.device)
    diff = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
    return diff.masked_fill(t[:, None] < t[None, :], -torch.inf).exp()


def _general_ssd(x, b, c, a, initial, scale_b, scale_c):
    batch, heads, chunks, length = a.shape

    def blocks(v):
        return v.float().reshape(batch, chunks, length, heads, -1).permute(0, 3, 1, 2, 4)

    x, b, c = blocks(x), blocks(b), blocks(c)
    y = _mm(_mm(c, b.transpose(-1, -2)) * _causal_weights(a), x)

    if initial is not None or chunks > 1:
        if initial is None:
            first = x.new_zeros((batch, heads, 1, b.shape[-1], x.shape[-1]))
        else:
            first = initial.float().permute(0, 2, 1, 4, 3)

        states = first
        if chunks > 1:
            prev = a[:, :, :-1]
            decay = (prev[..., -1:] - prev).exp().unsqueeze(-1)
            bp, xp = b[:, :, :-1], x[:, :, :-1]
            if scale_b:
                bp = bp * decay
            else:
                xp = xp * decay
            updates = _mm(bp.transpose(-1, -2), xp)
            terms = torch.cat((first, updates), dim=2)
            ends = F.pad(a[..., -1], (1, 0)).cumsum(-1)[..., :-1]
            states = _mm(_causal_weights(ends), terms.flatten(-2)).reshape_as(terms)

        decay = a.exp().unsqueeze(-1)
        off = _mm(c * decay, states) if scale_c else _mm(c, states) * decay
        y = y + off

    return y.permute(0, 2, 3, 1, 4).reshape(batch, chunks * length, heads, -1)


class ModelNew(nn.Module):
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super().__init__()
        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    def forward(self, X, initial_states=None):
        batch, seq, heads, p = X.shape
        length, n = self.block_len, self.d_state
        chunks = seq // length
        if n == 0:
            return torch.zeros_like(X, dtype=torch.float32)
        if X.numel() == 0:
            return torch.empty_like(X, dtype=torch.float32)

        # Preserve the reference scan's FP32 rounding before exponentiation.
        a = self.A.reshape(batch, chunks, length, heads).permute(0, 3, 1, 2)
        prefix = a.cumsum(-1, dtype=torch.float32)
        scale_b = not opt_einsum.enabled or n <= p
        scale_c = opt_einsum.enabled and n < p

        if not X.is_cuda:
            return _general_ssd(X, self.B, self.C, prefix, initial_states, scale_b, scale_c)

        with torch.cuda.device(X.device):
            if chunks > 2 or length > 64 or n > 32:
                return _general_ssd(X, self.B, self.C, prefix, initial_states, scale_b, scale_c)

            values = min(64, max(16, triton.next_power_of_2(p)))
            rows = max(16, triton.next_power_of_2(length))
            states = max(16, triton.next_power_of_2(n))
            y = torch.empty(X.shape, device=X.device, dtype=torch.float32)
            initial = X if initial_states is None else initial_states.contiguous()
            grid = (batch * heads * triton.cdiv(p, values),)
            _short_ssd[grid](
                X.contiguous(), self.B.contiguous(), self.C.contiguous(),
                prefix.contiguous(), initial, y, heads, p, n, length, chunks,
                rows, states, values, 16, initial_states is not None, scale_b, scale_c,
                num_warps=8 if values == 64 else 4, num_stages=1,
            )
            return y
