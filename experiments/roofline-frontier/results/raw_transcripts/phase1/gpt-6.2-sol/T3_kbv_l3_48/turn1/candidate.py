import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.backends import opt_einsum

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _apply_causal_decay(
    Scores,
    Prefix,
    HEADS: tl.constexpr,
    CHUNKS: tl.constexpr,
    LENGTH: tl.constexpr,
    SCORE_STRIDES: tl.constexpr,
    PREFIX_STRIDES: tl.constexpr,
    TILE: tl.constexpr,
):
    group = tl.program_id(0)
    head = group % HEADS
    chunk = (group // HEADS) % CHUNKS
    batch = (group // (HEADS * CHUNKS)).to(tl.int64)

    time = tl.arange(0, TILE)
    prefix_base = (
        batch * PREFIX_STRIDES[0]
        + head * PREFIX_STRIDES[1]
        + chunk * PREFIX_STRIDES[2]
    )
    prefix = tl.load(
        Prefix + prefix_base + time * PREFIX_STRIDES[3],
        mask=time < LENGTH,
        other=0.0,
    )

    row = time[:, None]
    col = time[None, :]
    delta = prefix[:, None] - prefix[None, :]
    decay = libdevice.exp(tl.where(row >= col, delta, -float("inf")))

    score_base = (
        batch * SCORE_STRIDES[0]
        + chunk * SCORE_STRIDES[1]
        + head * SCORE_STRIDES[2]
    )
    offsets = score_base + row * SCORE_STRIDES[3] + col * SCORE_STRIDES[4]
    valid = (row < LENGTH) & (col < LENGTH)
    scores = tl.load(Scores + offsets, mask=valid, other=0.0)
    tl.store(Scores + offsets, scores * decay, mask=valid)


@triton.jit
def _add_and_pack(
    Diagonal,
    OffDiagonal,
    Output,
    HEADS: tl.constexpr,
    CHUNKS: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    DIAG_STRIDES: tl.constexpr,
    OFF_STRIDES: tl.constexpr,
    TILE_L: tl.constexpr,
    TILE_P: tl.constexpr,
):
    group = tl.program_id(0)
    head = group % HEADS
    chunk = (group // HEADS) % CHUNKS
    batch = (group // (HEADS * CHUNKS)).to(tl.int64)

    time = tl.arange(0, TILE_L)[:, None]
    feature = tl.arange(0, TILE_P)[None, :]
    valid = (time < LENGTH) & (feature < WIDTH)

    diag_offsets = (
        batch * DIAG_STRIDES[0]
        + chunk * DIAG_STRIDES[1]
        + time * DIAG_STRIDES[2]
        + head * DIAG_STRIDES[3]
        + feature * DIAG_STRIDES[4]
    )
    off_offsets = (
        batch * OFF_STRIDES[0]
        + chunk * OFF_STRIDES[1]
        + time * OFF_STRIDES[2]
        + head * OFF_STRIDES[3]
        + feature * OFF_STRIDES[4]
    )
    diag = tl.load(Diagonal + diag_offsets, mask=valid, other=0.0)
    off = tl.load(OffDiagonal + off_offsets, mask=valid, other=0.0)

    output_offsets = (
        ((batch * CHUNKS + chunk) * LENGTH + time) * HEADS + head
    ) * WIDTH + feature
    tl.store(Output + output_offsets, diag + off, mask=valid)


def _causal_exp(prefix):
    time = torch.arange(prefix.size(-1), device=prefix.device)
    segments = prefix[..., :, None] - prefix[..., None, :]
    return segments.masked_fill(time[:, None] < time[None, :], -torch.inf).exp()


class ModelNew(nn.Module):
    def __init__(
        self, batch_size, seq_length, n_heads, d_head, d_state, block_len=64
    ):
        super().__init__()
        assert seq_length % block_len == 0, (
            "Sequence length must be divisible by block length"
        )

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
        length = self.block_len
        chunks = X.shape[1] // length
        split = (chunks, length)
        x = X.unflatten(1, split)
        a = self.A.unflatten(1, split).permute(0, 3, 1, 2)
        b = self.B.unflatten(1, split)
        c = self.C.unflatten(1, split)
        prefix = torch.cumsum(a, dim=-1)
        last = prefix[..., -1:]

        fast = (
            X.is_cuda
            and X.dtype == self.A.dtype == self.B.dtype == self.C.dtype == torch.float32
            and length == 64
            and X.shape[-1] == 64
            and chunks > 0
            and X.shape[0] > 0
            and X.shape[2] > 0
            and opt_einsum.is_available()
            and opt_einsum.enabled
        )

        if fast:
            batch, _, heads, width = X.shape
            grid = (batch * chunks * heads,)

            # Keep the FP32 contraction order and apply the causal decay directly
            # to the score workspace, without materializing a dense decay tensor.
            scores = torch.einsum("bclhn,bcshn->bchls", c, b)
            _apply_causal_decay[grid](
                scores,
                prefix,
                heads,
                chunks,
                length,
                scores.stride(),
                prefix.stride(),
                TILE=64,
                num_warps=8,
            )
            diagonal = torch.einsum("bcshp,bchls->bclhp", x, scores)
            del scores
        else:
            diagonal = torch.einsum(
                "bclhn,bcshn,bhcls,bcshp->bclhp", c, b, _causal_exp(prefix), x
            )

        states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, (last - prefix).exp(), x)

        if initial_states is None:
            initial_states = torch.zeros_like(states[:, :1])
        chunk_prefix = torch.cumsum(F.pad(last.squeeze(-1), (1, 0)), dim=-1)
        incoming = torch.einsum(
            "bhzc,bchpn->bzhpn",
            _causal_exp(chunk_prefix)[..., :-1, :],
            torch.cat((initial_states, states), dim=1),
        )
        off_diagonal = torch.einsum(
            "bclhn,bchpn,bhcl->bclhp", c, incoming, prefix.exp()
        )

        if fast:
            output = torch.empty(X.shape, device=X.device, dtype=torch.float32)
            _add_and_pack[grid](
                diagonal,
                off_diagonal,
                output,
                heads,
                chunks,
                length,
                width,
                diagonal.stride(),
                off_diagonal.stride(),
                TILE_L=64,
                TILE_P=64,
                num_warps=8,
            )
            return output

        return (diagonal + off_diagonal).flatten(1, 2).float()
