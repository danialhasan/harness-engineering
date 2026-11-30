import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_spec_verify_kernel(
    S0, Q, K, V, G, Beta, AcceptedLen, Outs, SFinal,
    TILE_V: tl.constexpr,
):
    bh = tl.program_id(0)
    batch = bh // 8
    head = bh % 8

    rows = tl.arange(0, 64)
    cols = tl.program_id(1) * TILE_V + tl.arange(0, TILE_V)
    state_offsets = bh * 4096 + rows[:, None] * 64 + cols[None, :]
    state = tl.load(S0 + state_offsets)
    length = tl.load(AcceptedLen + batch)

    for t in range(16):
        step = (batch * 16 + t) * 8 + head
        if t < length:
            q = tl.load(Q + step * 64 + rows)
            k = tl.load(K + step * 64 + rows)
            q = tl.div_rn(q, tl.maximum(tl.sqrt_rn(tl.sum(q * q, 0)), 1e-12))
            k = tl.div_rn(k, tl.maximum(tl.sqrt_rn(tl.sum(k * k, 0)), 1e-12))

            v = tl.load(V + step * 64 + cols)
            decay = tl.exp(tl.load(G + step))
            beta = tl.load(Beta + step)
            p = decay * state
            prediction = tl.sum(p * k[:, None], 0)
            delta = beta * (v - prediction)
            state = p + k[:, None] * delta[None, :]
            out = tl.sum(state * q[:, None], 0) * 0.125
        else:
            out = tl.full((TILE_V,), 0.0, tl.float32)
        tl.store(Outs + step * 64 + cols, out)

    tl.store(SFinal + state_offsets, state)


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    outs = torch.empty_like(v)
    S_final = torch.empty_like(S0)
    with torch.cuda.device(S0.device):
        _deltanet_spec_verify_kernel[(128, 8)](
            S0, q, k, v, g, beta, accepted_len, outs, S_final,
            TILE_V=8, num_warps=4, enable_fp_fusion=False,
        )
    return outs, S_final
