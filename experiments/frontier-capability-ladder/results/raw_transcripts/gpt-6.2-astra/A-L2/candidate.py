import torch
import triton
import triton.language as tl


@triton.jit
def _ce_chunk_stats(X, Stats, V: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
    chunk = tl.program_id(0)
    row = tl.program_id(1)
    start = row * V + chunk * B
    x = tl.load(X + start + tl.arange(0, B)).to(tl.float32)
    m = tl.max(x, axis=0)
    z = x - m
    s = tl.sum(tl.exp(z), axis=0)
    avg = tl.sum(z * (1.0 / B), axis=0)
    base = row * (3 * C) + chunk
    tl.store(Stats + base, m)
    tl.store(Stats + base + C, s)
    tl.store(Stats + base + 2 * C, avg)


@triton.jit
def _ce_merge(X, T, Stats, Rows, IGNORE: tl.constexpr, EPS: tl.constexpr,
              V: tl.constexpr, C: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    base = row * (3 * C) + tl.arange(0, C)
    cm = tl.load(Stats + base)
    cs = tl.load(Stats + base + C)
    m = tl.max(cm, axis=0)
    delta = cm - m
    # Merge the online log-sum-exp states in parallel.
    s = tl.sum(cs * tl.exp(delta), axis=0)
    log_s = tl.log(s)
    target = tl.load(T + row)
    valid = target != IGNORE
    loss = tl.full((), 0, tl.float32)
    if EPS != 1.0:
        xt = tl.load(X + row * V + tl.where(valid, target, 0)).to(tl.float32)
        loss = (1.0 - EPS) * (log_s - (xt - m))
    if EPS != 0.0:
        avg = tl.load(Stats + base + 2 * C)
        smooth = tl.sum(((-avg) * (1.0 / C)) - delta * (1.0 / C), axis=0)
        loss += EPS * (log_s + smooth)
    tl.store(Rows + row, m)
    tl.store(Rows + N + row, 1.0 / s)
    tl.store(Rows + 2 * N + row, tl.where(valid, loss, 0.0))


@triton.jit
def _ce_mean(T, Rows, Inv, Loss, IGNORE: tl.constexpr, N: tl.constexpr):
    i = tl.arange(0, N)
    count = tl.sum((tl.load(T + i) != IGNORE).to(tl.int32), axis=0)
    inv = 1.0 / tl.maximum(count, 1).to(tl.float32)
    losses = tl.load(Rows + 2 * N + i)
    mean = tl.sum(losses * inv, axis=0)
    tl.store(Inv, inv)
    tl.store(Loss, tl.where(count != 0, mean, float("nan")))


@triton.jit
def _ce_gradient(X, T, Rows, Inv, IGNORE: tl.constexpr, EPS: tl.constexpr,
                 N: tl.constexpr, V: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    ptr = X + row * V + j
    target = tl.load(T + row)
    x = tl.load(ptr).to(tl.float32)
    m = tl.load(Rows + row)
    reciprocal_sum = tl.load(Rows + N + row)
    p = tl.exp(x - m) * reciprocal_sum
    g = (p - EPS / V - tl.where(j == target, 1.0 - EPS, 0.0)) * tl.load(Inv)
    tl.store(ptr, tl.where(target == IGNORE, 0.0, g))


def fused_cross_entropy_fwd_bwd(logits, targets, ignore_index=-100, label_smoothing=0.1):
    n, v = logits.shape
    block = 1024
    chunks = v // block
    opts = dict(device=logits.device, dtype=torch.float32)
    stats = torch.empty((n, 3, chunks), **opts)
    rows = torch.empty((3, n), **opts)
    inv = torch.empty((), **opts)
    loss = torch.empty((), **opts)
    with torch.cuda.device(logits.device):
        _ce_chunk_stats[(chunks, n)](logits, stats, v, chunks, block)
        _ce_merge[(n,)](logits, targets, stats, rows, ignore_index, label_smoothing,
                        v, chunks, n, num_warps=1)
        _ce_mean[(1,)](targets, rows, inv, loss, ignore_index, n)
        _ce_gradient[(v // 2048, n)](logits, targets, rows, inv, ignore_index,
                                     label_smoothing, n, v, 2048)
    return loss, logits
