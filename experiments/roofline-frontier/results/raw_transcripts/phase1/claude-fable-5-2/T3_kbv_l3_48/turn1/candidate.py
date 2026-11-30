# Mamba-2 SSD forward (returns Y) as a single fused Triton scan kernel.
# NOTE: written without access to a GPU; not compiled, run or benchmarked.
#
# The chunked SSD in the reference is mathematically the linear recurrence
#     S_t = exp(A_t) * S_{t-1} + X_t (x) B_t          (S: d_head x d_state)
#     Y_t = S_t @ C_t
# per (batch, head). One Triton program owns one (batch, head) chain, keeps the
# 64x16 state in registers and streams X/B/C once, writing Y once. It never
# materialises the (l x l) decay matrices or any einsum intermediate.
#
# For numerical fidelity to the FP32 reference, the kernel works in the
# reference's own "segment-sum" domain. With cs = the reference's intra-chunk
# cumsum of A (computed by the identical torch.cumsum call):
#     S~_l = S_chunk_start + sum_{s<=l} exp(-cs[s]) * X_s (x) B_s
#     Y_l  = exp(cs[l]) * (S~_l @ C_l)
#     S_next_chunk_start = exp(cs[last]) * S~_last
# This reproduces the reference's weights exp(cs[l]-cs[s]) to a few ulp.
# If |cs| is too large for the scaled form (exp overflow or underflow), the
# kernel falls back to the plain per-step-decay recurrence.

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    _HAS_TRITON = False


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p *= 2
    return p


if _HAS_TRITON:

    @triton.jit
    def _ssd_scan_kernel(
        X_ptr, W_ptr, B_ptr, C_ptr, S0_ptr, Y_ptr,
        H, NCHUNK, BLOCK_LEN,
        P: tl.constexpr, N: tl.constexpr,
        PB: tl.constexpr, NB: tl.constexpr,
        SCALED: tl.constexpr, HAS_INIT: tl.constexpr, MASKED: tl.constexpr,
    ):
        # one program per (batch, head) chain: pid = batch * H + head
        pid = tl.program_id(0).to(tl.int64)
        bi = pid // H
        hi = pid % H
        T = NCHUNK * BLOCK_LEN
        HP = H * P
        HN = H * N
        row0 = bi * T * H + hi          # (batch, t=0, head) in a (B, T, H) layout
        x_base = row0 * P               # X / Y : (B, T, H, P)
        bc_base = row0 * N              # B / C : (B, T, H, N)
        cs_base = pid * T               # cs    : (B, H, C, L)

        offs_p = tl.arange(0, PB)
        offs_n = tl.arange(0, NB)
        mask_p = offs_p < P
        mask_n = offs_n < N

        if HAS_INIT:
            s_off = pid * (P * N) + offs_p[:, None] * N + offs_n[None, :]
            if MASKED:
                S = tl.load(S0_ptr + s_off,
                            mask=mask_p[:, None] & mask_n[None, :], other=0.0)
            else:
                S = tl.load(S0_ptr + s_off)
        else:
            S = tl.zeros([PB, NB], dtype=tl.float32)

        for c in range(0, NCHUNK):
            for l in range(0, BLOCK_LEN):
                t = c * BLOCK_LEN + l
                x_ptrs = X_ptr + (x_base + t * HP) + offs_p
                y_ptrs = Y_ptr + (x_base + t * HP) + offs_p
                b_ptrs = B_ptr + (bc_base + t * HN) + offs_n
                c_ptrs = C_ptr + (bc_base + t * HN) + offs_n

                if MASKED:
                    x = tl.load(x_ptrs, mask=mask_p, other=0.0)
                    bt = tl.load(b_ptrs, mask=mask_n, other=0.0)
                    ct = tl.load(c_ptrs, mask=mask_n, other=0.0)
                else:
                    x = tl.load(x_ptrs)
                    bt = tl.load(b_ptrs)
                    ct = tl.load(c_ptrs)

                if SCALED:
                    cs = tl.load(W_ptr + (cs_base + t))
                    xw = x * tl.exp(-cs)
                    S = S + xw[:, None] * bt[None, :]
                    y = tl.sum(S * ct[None, :], axis=1) * tl.exp(cs)
                else:
                    a = tl.load(W_ptr + (row0 + t * H))
                    S = S * tl.exp(a) + x[:, None] * bt[None, :]
                    y = tl.sum(S * ct[None, :], axis=1)

                if MASKED:
                    tl.store(y_ptrs, y, mask=mask_p)
                else:
                    tl.store(y_ptrs, y)

            if SCALED:
                # bring the scaled state back to true scale at the chunk boundary
                cs_end = tl.load(W_ptr + (cs_base + c * BLOCK_LEN + BLOCK_LEN - 1))
                S = S * tl.exp(cs_end)


class ModelNew(nn.Module):
    def __init__(self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64):
        super(ModelNew, self).__init__()

        assert seq_length % block_len == 0, "Sequence length must be divisible by block length"

        self.batch_size = batch_size
        self.seq_length = seq_length
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.block_len = block_len

        # Same parameters, same order, same initialisation as the reference
        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    # Plain-PyTorch path (CPU / no Triton): direct recurrence, no custom kernel.
    def _forward_torch(self, X, initial_states=None):
        A, B, C = self.A, self.B, self.C
        bsz, T, H = A.shape
        P = X.shape[-1]
        N = B.shape[-1]
        if initial_states is None:
            S = torch.zeros(bsz, H, P, N, dtype=X.dtype, device=X.device)
        else:
            S = initial_states.reshape(bsz, H, P, N).to(X.dtype)
        decay = torch.exp(A)
        Y = torch.empty(bsz, T, H, P, dtype=X.dtype, device=X.device)
        for t in range(T):
            S = S * decay[:, t, :, None, None] + X[:, t, :, :, None] * B[:, t, :, None, :]
            Y[:, t] = (S * C[:, t, :, None, :]).sum(-1)
        return Y

    def forward(self, X, initial_states=None):
        if not (_HAS_TRITON and X.is_cuda):
            return self._forward_torch(X, initial_states)

        with torch.no_grad():
            A = self.A.detach()
            B = self.B.detach()
            C = self.C.detach()
            bsz, T, H = A.shape
            N = B.shape[-1]
            P = X.shape[-1]
            L = self.block_len
            nchunk = T // L
            assert X.shape[0] == bsz and X.shape[1] == T and X.shape[2] == H

            Xc = X.detach()
            if Xc.dtype != torch.float32:
                Xc = Xc.float()
            Xc = Xc.contiguous()
            A = A.float().contiguous()
            B = B.float().contiguous()
            C = C.float().contiguous()

            # Same intra-chunk cumsum the reference computes (b h c l). Tiny (b*T*h).
            cs = torch.cumsum(
                A.reshape(bsz, nchunk, L, H).permute(0, 3, 1, 2), dim=-1
            ).contiguous()
            peak = torch.linalg.vector_norm(cs, ord=float("inf")).item()
            scaled = peak < 60.0  # exp(+-cs) safely representable; NaN -> False

            Y = torch.empty((bsz, T, H, P), dtype=torch.float32, device=Xc.device)

            if initial_states is not None:
                S0 = initial_states.detach().to(torch.float32).reshape(bsz, H, P, N).contiguous()
                has_init = True
            else:
                S0 = Y  # dummy pointer, never dereferenced
                has_init = False

            PB = _next_pow2(P)
            NB = _next_pow2(N)
            masked = (PB != P) or (NB != N)

            grid = (bsz * H,)
            _ssd_scan_kernel[grid](
                Xc, cs if scaled else A, B, C, S0, Y,
                H, nchunk, L,
                P=P, N=N, PB=PB, NB=NB,
                SCALED=scaled, HAS_INIT=has_init, MASKED=masked,
                num_warps=2,
            )
        return Y


# Test parameters
batch_size = 2048
seq_length = 128
n_heads = 8
d_head = 64
d_state = 16
block_len = 64


def get_inputs():
    return [torch.rand(batch_size, seq_length, n_heads, d_head)]


def get_init_inputs():
    return [batch_size, seq_length, n_heads, d_head, d_state, block_len]
