import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_ce_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    inv_n_ptr,
    V,
    ignore_index,
    confidence,
    smoothing,
    smooth_over_v,
    inv_v,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tgt = tl.load(targets_ptr + row)
    base = logits_ptr + row.to(tl.int64) * V
    offs = tl.arange(0, BLOCK)

    if tgt != ignore_index:
        # ---- pass 1: online log-sum-exp + shifted sum, chunk by chunk (fp32) ----
        mask0 = offs < V
        x0 = tl.load(base + offs, mask=mask0, other=float("-inf")).to(tl.float32)
        m = tl.max(x0, axis=0)
        ref = m
        s = tl.sum(tl.exp(x0 - m), axis=0)
        d_acc = tl.where(mask0, x0 - ref, 0.0)

        for start in range(BLOCK, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
            cm = tl.max(x, axis=0)
            m_new = tl.maximum(m, cm)
            s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new
            d_acc += tl.where(mask, x - ref, 0.0)

        t_logit = tl.load(base + tgt).to(tl.float32)
        mean_rel = tl.sum(d_acc, axis=0) * inv_v + (ref - m)  # mean(x) - max
        loss = tl.log(s) - confidence * (t_logit - m) - smoothing * mean_rel
        tl.store(loss_ptr + row, loss)

        # ---- pass 2: gradient written in place ----
        inv_n = tl.load(inv_n_ptr)
        inv_s = 1.0 / s
        tgt32 = tgt.to(tl.int32)
        for start in range(0, V, BLOCK):
            cols = start + offs
            mask = cols < V
            x = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
            g = tl.exp(x - m) * inv_s - smooth_over_v
            g = tl.where(cols == tgt32, g - confidence, g)
            g = g * inv_n
            tl.store(base + cols, g, mask=mask)
    else:
        tl.store(loss_ptr + row, 0.0)
        zero = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, V, BLOCK):
            cols = start + offs
            mask = cols < V
            tl.store(base + cols, zero, mask=mask)


def fused_cross_entropy_fwd_bwd(logits, targets, ignore_index=-100, label_smoothing=0.1):
    N, V = logits.shape
    smoothing = float(label_smoothing)
    confidence = 1.0 - smoothing

    loss_rows = torch.empty(N, dtype=torch.float32, device=logits.device)
    n_valid = (targets != ignore_index).sum().to(torch.float32)
    inv_n = (1.0 / n_valid).reshape(1).contiguous()

    BLOCK = 1024
    _fused_ce_kernel[(N,)](
        logits,
        targets,
        loss_rows,
        inv_n,
        V,
        int(ignore_index),
        confidence,
        smoothing,
        smoothing / V,
        1.0 / V,
        BLOCK=BLOCK,
        num_warps=4,
    )

    loss = loss_rows.sum() / n_valid  # 0/0 -> NaN when every row is ignored
    return loss, logits
