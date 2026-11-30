import torch
import triton
import triton.language as tl


@triton.jit
def _deltanet_spec_verify_kernel(
    S0, Q, K, V, G, Beta, AcceptedLen, Outs, SFinal,
    WIDTH: tl.constexpr,
    STEPS: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
):
    batch_head = tl.program_id(0)
    batch = batch_head // HEADS
    head = batch_head % HEADS

    rows = tl.arange(0, WIDTH)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    state_offsets = (
        batch_head * WIDTH * WIDTH + rows[:, None] * WIDTH + cols[None, :]
    )
    state = tl.load(S0 + state_offsets)
    length = tl.load(AcceptedLen + batch)

    token_base = batch * STEPS * HEADS + head
    for step in range(length):
        token = token_base + step * HEADS
        vector_base = token * WIDTH
        query = tl.load(Q + vector_base + rows)
        key = tl.load(K + vector_base + rows)
        value = tl.load(V + vector_base + cols)
        decay = tl.exp(tl.load(G + token))
        rate = tl.load(Beta + token)

        query_norm = tl.sqrt(tl.sum(query * query, axis=0))
        key_norm = tl.sqrt(tl.sum(key * key, axis=0))
        query = query / tl.maximum(query_norm, 1.0e-12)
        key = key / tl.maximum(key_norm, 1.0e-12)

        prior = decay * state
        prediction = tl.sum(prior * key[:, None], axis=0)
        correction = rate * (value - prediction)
        state = prior + key[:, None] * correction[None, :]
        output = tl.sum(state * query[:, None], axis=0) * 0.125
        tl.store(Outs + vector_base + cols, output)

    steps = tl.arange(0, STEPS)
    tail_offsets = (token_base + steps[:, None] * HEADS) * WIDTH + cols[None, :]
    tl.store(Outs + tail_offsets, 0.0, mask=steps[:, None] >= length)
    tl.store(SFinal + state_offsets, state)


def deltanet_spec_verify(S0, q, k, v, g, beta, accepted_len):
    outs = torch.empty_like(v)
    S_final = torch.empty_like(S0)
    _deltanet_spec_verify_kernel[(16 * 8, 64 // 16)](
        S0, q, k, v, g, beta, accepted_len, outs, S_final,
        WIDTH=64,
        STEPS=16,
        HEADS=8,
        TILE=16,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return outs, S_final
