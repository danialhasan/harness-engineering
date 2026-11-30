import torch
import triton
import triton.language as tl


@triton.jit
def _ce_chunk_stats(
    logits, targets, stats,
    ROWS: tl.constexpr, VOCAB: tl.constexpr, CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr, IGNORE: tl.constexpr, SMOOTH: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    target = tl.load(targets + row)
    if target != IGNORE:
        cols = chunk * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(logits + row * VOCAB + cols).to(tl.float32)
        chunk_max = tl.max(values, axis=0)
        chunk_sum = tl.sum(tl.exp(values - chunk_max), axis=0)
        index = row * CHUNKS + chunk
        plane: tl.constexpr = ROWS * CHUNKS
        tl.store(stats + index, chunk_max)
        tl.store(stats + plane + index, chunk_sum)
        if SMOOTH != 0.0:
            # Halve before subtraction so even opposite finite extrema fit.
            half_gap = chunk_max * 0.5 - values * 0.5
            gap_mean_part = tl.sum(half_gap * (1.0 / VOCAB), axis=0)
            tl.store(stats + 2 * plane + index, gap_mean_part)


@triton.jit
def _ce_row_stats(
    logits, targets, stats, row_stats,
    ROWS: tl.constexpr, VOCAB: tl.constexpr, CHUNKS: tl.constexpr,
    IGNORE: tl.constexpr, SMOOTH: tl.constexpr,
):
    row = tl.program_id(0)
    target = tl.load(targets + row)
    if target != IGNORE:
        chunks = tl.arange(0, CHUNKS)
        indices = row * CHUNKS + chunks
        plane: tl.constexpr = ROWS * CHUNKS
        maxima = tl.load(stats + indices)
        sums = tl.load(stats + plane + indices)

        # Merge the chunk log-sum-exp states at a common maximum.
        row_max = tl.max(maxima, axis=0)
        normalizer = tl.sum(sums * tl.exp(maxima - row_max), axis=0)
        half_loss = 0.5 * tl.log(normalizer)
        if SMOOTH != 1.0:
            target_value = tl.load(logits + row * VOCAB + target).to(tl.float32)
            target_gap = row_max * 0.5 - target_value * 0.5
            half_loss += (1.0 - SMOOTH) * target_gap
        if SMOOTH != 0.0:
            local_gaps = tl.load(stats + 2 * plane + indices)
            max_gaps = row_max * 0.5 - maxima * 0.5
            mean_gap = tl.sum(local_gaps + max_gaps * (1.0 / CHUNKS), axis=0)
            half_loss += SMOOTH * mean_gap

        tl.store(row_stats + row, row_max)
        tl.store(row_stats + ROWS + row, 1.0 / normalizer)
        tl.store(row_stats + 2 * ROWS + row, half_loss)


@triton.jit
def _ce_mean(
    targets, row_stats, loss, inv_count,
    ROWS: tl.constexpr, IGNORE: tl.constexpr,
):
    rows = tl.arange(0, ROWS)
    valid = tl.load(targets + rows) != IGNORE
    count = tl.sum(valid.to(tl.int32), axis=0)
    if count == 0:
        tl.store(loss, float("nan"))
        tl.store(inv_count, 0.0)
    else:
        reciprocal = 1.0 / count.to(tl.float32)
        half_losses = tl.load(row_stats + 2 * ROWS + rows, valid, other=0.0)
        mean_half_loss = tl.sum(half_losses * reciprocal, axis=0)
        tl.store(loss, mean_half_loss * 2.0)
        tl.store(inv_count, reciprocal)


@triton.jit
def _ce_gradient(
    logits, targets, row_stats, inv_count,
    ROWS: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr,
    IGNORE: tl.constexpr, SMOOTH: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    pointers = logits + row * VOCAB + cols
    target = tl.load(targets + row)
    if target == IGNORE:
        tl.store(pointers, 0.0)
    else:
        row_max = tl.load(row_stats + row)
        inv_normalizer = tl.load(row_stats + ROWS + row)
        reciprocal = tl.load(inv_count)
        values = tl.load(pointers).to(tl.float32)
        probabilities = tl.exp(values - row_max) * inv_normalizer
        target_mass = tl.where(cols == target, 1.0 - SMOOTH, 0.0)
        gradients = ((probabilities - target_mass) - SMOOTH / VOCAB) * reciprocal
        tl.store(pointers, gradients)


def fused_cross_entropy_fwd_bwd(
    logits, targets, ignore_index=-100, label_smoothing=0.1
):
    rows, vocab = logits.shape
    block = 2048
    chunks = vocab // block
    smoothing = float(label_smoothing)
    device = logits.device

    stats = torch.empty((3, rows, chunks), device=device, dtype=torch.float32)
    row_stats = torch.empty((3, rows), device=device, dtype=torch.float32)
    loss = torch.empty((), device=device, dtype=torch.float32)
    inv_count = torch.empty((), device=device, dtype=torch.float32)

    _ce_chunk_stats[(rows, chunks)](
        logits, targets, stats, rows, vocab, chunks, block, ignore_index, smoothing,
        num_warps=4,
    )
    _ce_row_stats[(rows,)](
        logits, targets, stats, row_stats, rows, vocab, chunks, ignore_index,
        smoothing, num_warps=1,
    )
    _ce_mean[(1,)](targets, row_stats, loss, inv_count, rows, ignore_index, num_warps=4)
    _ce_gradient[(rows, chunks)](
        logits, targets, row_stats, inv_count, rows, vocab, block, ignore_index,
        smoothing, num_warps=4,
    )
    return loss, logits
