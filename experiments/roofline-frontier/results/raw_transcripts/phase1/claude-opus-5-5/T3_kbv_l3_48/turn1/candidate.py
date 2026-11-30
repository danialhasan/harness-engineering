import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# ----------------------------------------------------------------------------
# Fused Mamba-2 SSD forward kernel.
# One program per (batch, head). It walks the chunks sequentially and keeps
# the inter-chunk state S (d_state x d_head) in registers. Each input is read
# from HBM exactly once and Y is written exactly once.
# ----------------------------------------------------------------------------
@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=4, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=2),
    ],
    key=["NCHUNK", "BL", "P", "N"],
)
@triton.jit
def _ssd_fwd_kernel(
    X, A, B, C, Y,
    sxb, sxt, sxh, sxp,
    sab, sat, sah,
    sbb, sbt, sbh, sbn,
    scb, sct, sch, scn,
    syb, syt, syh, syp,
    H, NCHUNK,
    BL: tl.constexpr, P: tl.constexpr, N: tl.constexpr,
    PREC: tl.constexpr,
):
    pid = tl.program_id(0)
    b = (pid // H).to(tl.int64)
    h = (pid % H).to(tl.int64)

    offs_l = tl.arange(0, BL)
    offs_p = tl.arange(0, P)
    offs_n = tl.arange(0, N)

    Xb = X + b * sxb + h * sxh
    Ab = A + b * sab + h * sah
    Bb = B + b * sbb + h * sbh
    Cb = C + b * scb + h * sch
    Yb = Y + b * syb + h * syh

    causal = offs_l[:, None] >= offs_l[None, :]
    S = tl.zeros((N, P), dtype=tl.float32)  # state entering current chunk (n, p)

    for c in range(NCHUNK):
        t = (c * BL + offs_l).to(tl.int64)

        a = tl.load(Ab + t * sat)
        acum = tl.cumsum(a, 0)                                   # (BL,)
        cm = tl.load(Cb + t[:, None] * sct + offs_n[None, :] * scn)  # (BL, N)
        bm = tl.load(Bb + t[:, None] * sbt + offs_n[None, :] * sbn)  # (BL, N)
        xm = tl.load(Xb + t[:, None] * sxt + offs_p[None, :] * sxp)  # (BL, P)

        # ---- diagonal (intra-chunk) term ----
        cb = tl.dot(cm, tl.trans(bm), input_precision=PREC)     # (BL, BL)
        seg = acum[:, None] - acum[None, :]
        Lm = tl.where(causal, tl.exp(seg), 0.0)
        y = tl.dot(cb * Lm, xm, input_precision=PREC)           # (BL, P)

        # ---- off-diagonal (state -> output) term ----
        yoff = tl.dot(cm, S, input_precision=PREC)              # (BL, P)
        y += yoff * tl.exp(acum)[:, None]

        tl.store(Yb + t[:, None] * syt + offs_p[None, :] * syp, y)

        # ---- chunk state + inter-chunk recurrence ----
        alast = tl.sum(tl.where(offs_l == BL - 1, acum, 0.0), 0)
        decay = tl.exp(alast - acum)                            # (BL,)
        bd = bm * decay[:, None]                                # (BL, N)
        S = S * tl.exp(alast) + tl.dot(tl.trans(bd), xm, input_precision=PREC)


_PREC_CANDIDATES = ["tf32x3", "ieee"]
_prec_state = {"idx": 0}


def _is_pow2(v):
    return v >= 16 and (v & (v - 1)) == 0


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

        self.A = nn.Parameter(torch.randn(batch_size, seq_length, n_heads))
        self.B = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))
        self.C = nn.Parameter(torch.randn(batch_size, seq_length, n_heads, d_state))

    # Fallback for shapes not supported by tl.dot (own chunked implementation).
    def _torch_forward(self, X):
        b, T, h, p = X.shape
        l = self.block_len
        c = T // l
        Xc = X.reshape(b, c, l, h, p).float()
        Ac = self.A.reshape(b, c, l, h).permute(0, 3, 1, 2).float()  # b h c l
        Bc = self.B.reshape(b, c, l, h, -1).float()
        Cc = self.C.reshape(b, c, l, h, -1).float()
        acum = torch.cumsum(Ac, dim=-1)
        seg = acum[..., :, None] - acum[..., None, :]
        mask = torch.tril(torch.ones(l, l, device=X.device, dtype=torch.bool))
        Lm = torch.exp(seg.masked_fill(~mask, float("-inf")))
        Ydiag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", Cc, Bc, Lm, Xc)
        decay = torch.exp(acum[..., -1:] - acum)
        st = torch.einsum("bclhn,bhcl,bclhp->bchpn", Bc, decay, Xc)
        S = torch.zeros_like(st[:, 0])
        outs = []
        for ci in range(c):
            outs.append(S)
            S = S * torch.exp(acum[:, :, ci, -1])[:, :, None, None] + st[:, ci]
        Sall = torch.stack(outs, dim=1)
        Yoff = torch.einsum("bclhn,bchpn,bhcl->bclhp", Cc, Sall, torch.exp(acum))
        return (Ydiag + Yoff).reshape(b, T, h, p)

    def forward(self, X, initial_states=None):
        b, T, h, p = X.shape
        n = self.d_state
        bl = self.block_len
        if (initial_states is not None or not X.is_cuda
                or not (_is_pow2(bl) and _is_pow2(p) and _is_pow2(n))):
            return self._torch_forward(X)

        Xc = X.contiguous()
        if Xc.dtype != torch.float32:
            Xc = Xc.float()
        A = self.A.detach()
        Bp = self.B.detach()
        Cp = self.C.detach()
        Y = torch.empty((b, T, h, p), device=X.device, dtype=torch.float32)

        nchunk = T // bl
        grid = (b * h,)

        while True:
            prec = _PREC_CANDIDATES[_prec_state["idx"]]
            try:
                _ssd_fwd_kernel[grid](
                    Xc, A, Bp, Cp, Y,
                    Xc.stride(0), Xc.stride(1), Xc.stride(2), Xc.stride(3),
                    A.stride(0), A.stride(1), A.stride(2),
                    Bp.stride(0), Bp.stride(1), Bp.stride(2), Bp.stride(3),
                    Cp.stride(0), Cp.stride(1), Cp.stride(2), Cp.stride(3),
                    Y.stride(0), Y.stride(1), Y.stride(2), Y.stride(3),
                    h, nchunk,
                    BL=bl, P=p, N=n, PREC=prec,
                )
                return Y
            except Exception:
                if _prec_state["idx"] + 1 < len(_PREC_CANDIDATES):
                    _prec_state["idx"] += 1
                    continue
                return self._torch_forward(X)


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
