import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    row_loss_ptr,
    n_valid_ptr,
    stride_row,
    V,
    ignore_index,
    smoothing,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * stride_row
    tgt = tl.load(targets_ptr + row)
    valid = tgt != ignore_index
    offs = tl.arange(0, BLOCK)

    if valid:
        inv_V = 1.0 / V.to(tl.float32)
        m = -float("inf")
        s = 0.0
        mean_acc = 0.0
        t_logit = 0.0
        # Pass 1: online log-sum-exp, scaled mean, target logit.
        for start in range(0, V, BLOCK):
            idx = start + offs
            mask = idx < V
            x = tl.load(base + idx, mask=mask, other=-float("inf")).to(tl.float32)
            c_max = tl.max(x, axis=0)
            m_new = tl.maximum(m, c_max)
            e = tl.where(mask, tl.exp(x - m_new), 0.0)
            s = s * tl.exp(m - m_new) + tl.sum(e, axis=0)
            m = m_new
            xs = tl.where(mask, x * inv_V, 0.0)
            mean_acc += tl.sum(xs, axis=0)
            t_logit += tl.sum(tl.where(idx == tgt, x, 0.0), axis=0)
        lse = m + tl.log(s)
        loss = lse - (1.0 - smoothing) * t_logit - smoothing * mean_acc
        tl.store(row_loss_ptr + row, loss)

        n_valid = tl.load(n_valid_ptr)
        inv_n = 1.0 / n_valid
        smooth_term = smoothing * inv_V
        hot = 1.0 - smoothing
        # Pass 2: write gradient in place.
        for start in range(0, V, BLOCK):
            idx = start + offs
            mask = idx < V
            x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
            p = tl.exp(x - lse)
            g = p - smooth_term - tl.where(idx == tgt, hot, 0.0)
            g = g * inv_n
            tl.store(base + idx, g.to(logits_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(row_loss_ptr + row, 0.0)
        zeros = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, V, BLOCK):
            idx = start + offs
            mask = idx < V
            tl.store(base + idx, zeros.to(logits_ptr.dtype.element_ty), mask=mask)


def fused_cross_entropy_fwd_bwd(logits, targets, ignore_index=-100, label_smoothing=0.1):
    assert logits.is_cuda and logits.dim() == 2
    if not logits.is_contiguous():
        raise ValueError("logits must be contiguous")
    N, V = logits.shape
    targets = targets.contiguous()

    n_valid = (targets != ignore_index).sum().to(torch.float32)
    row_loss = torch.empty(N, dtype=torch.float32, device=logits.device)

    BLOCK = 4096 if V >= 4096 else triton.next_power_of_2(V)
    num_warps = 8 if BLOCK >= 4096 else 4

    _ce_fwd_bwd_kernel[(N,)](
        logits,
        targets,
        row_loss,
        n_valid,
        logits.stride(0),
        V,
        int(ignore_index),
        float(label_smoothing),
        BLOCK=BLOCK,
        num_warps=num_warps,
    )

    loss = row_loss.sum() / n_valid
    return loss, logits
