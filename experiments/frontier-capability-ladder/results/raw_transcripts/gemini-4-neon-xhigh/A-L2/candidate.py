import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_V": 2048}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_V": 4096}, num_warps=8, num_stages=1),
        triton.Config({"BLOCK_V": 1024}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_V": 2048}, num_warps=4, num_stages=1),
    ],
    key=["V", "IS_BF16"],
)
@triton.jit
def _fused_ce_fwd_bwd_kernel(
    logits_ptr,
    targets_ptr,
    row_losses_ptr,
    inv_n_valid_ptr,
    V,
    stride_row,
    ignore_index,
    label_smoothing,
    IS_BF16: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    target = tl.load(targets_ptr + row).to(tl.int64)
    offs_base = tl.arange(0, BLOCK_V)

    if target == ignore_index:
        tl.store(row_losses_ptr + row, tl.zeros([], dtype=tl.float32))
        if IS_BF16:
            zeros = tl.zeros([BLOCK_V], dtype=tl.bfloat16)
        else:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32)
        for start_v in range(0, V, BLOCK_V):
            offs_v = start_v + offs_base
            tl.store(row_ptr + offs_v, zeros, mask=offs_v < V)
        return

    inv_V = 1.0 / V
    m = tl.full([], float("-inf"), dtype=tl.float32)
    d = tl.zeros([], dtype=tl.float32)
    s = tl.zeros([], dtype=tl.float32)

    # Pass 1: online log-sum-exp and shift-invariant shifted mean in float32
    for start_v in range(0, V, BLOCK_V):
        offs_v = start_v + offs_base
        v_mask = offs_v < V
        z = tl.load(row_ptr + offs_v, mask=v_mask, other=float("-inf")).to(tl.float32)
        m_blk = tl.max(z, axis=0)
        m_new = tl.maximum(m, m_blk)
        is_first = start_v == 0
        m_diff = tl.where(is_first, 0.0, m - m_new)
        d_prev = tl.where(is_first, 0.0, d * tl.exp(m_diff))
        d_cur = tl.sum(tl.where(v_mask, tl.exp(z - m_new), 0.0), axis=0)
        d = d_prev + d_cur
        s_cur = tl.sum(tl.where(v_mask, (z - m_new) * inv_V, 0.0), axis=0)
        s = s + (start_v * inv_V) * m_diff + s_cur
        m = m_new

    logd = tl.log(d)
    z_y = tl.load(row_ptr + target).to(tl.float32)
    one_minus_eps = 1.0 - label_smoothing
    smooth_term = tl.where(label_smoothing != 0.0, label_smoothing * s, 0.0)
    loss_row = logd - one_minus_eps * (z_y - m) - smooth_term
    tl.store(row_losses_ptr + row, loss_row)

    # Pass 2: compute gradients and overwrite logits in-place (row remains L2-hot)
    inv_n = tl.load(inv_n_valid_ptr).to(tl.float32)
    eps_over_V = label_smoothing * inv_V
    target_i32 = target.to(tl.int32)
    for start_v in range(0, V, BLOCK_V):
        offs_v = start_v + offs_base
        v_mask = offs_v < V
        z = tl.load(row_ptr + offs_v, mask=v_mask, other=0.0).to(tl.float32)
        p = tl.exp(z - m - logd)
        grad = p - eps_over_V - tl.where(offs_v == target_i32, one_minus_eps, 0.0)
        grad = grad * inv_n
        if IS_BF16:
            tl.store(row_ptr + offs_v, grad.to(tl.bfloat16), mask=v_mask)
        else:
            tl.store(row_ptr + offs_v, grad, mask=v_mask)


def fused_cross_entropy_fwd_bwd(logits, targets, ignore_index=-100, label_smoothing=0.1):
    assert logits.ndim == 2 and targets.ndim == 1
    assert logits.shape[0] == targets.shape[0]
    assert logits.is_cuda and targets.is_cuda
    assert logits.is_contiguous() and targets.is_contiguous()
    assert logits.dtype in (torch.float32, torch.bfloat16)

    N, V = logits.shape
    if N == 0:
        return torch.tensor(float("nan"), device=logits.device, dtype=torch.float32), logits

    valid_mask = targets != ignore_index
    n_valid = valid_mask.sum().to(torch.float32)
    inv_n_valid = torch.where(n_valid > 0.0, 1.0 / n_valid, torch.zeros_like(n_valid))
    row_losses = torch.empty((N,), device=logits.device, dtype=torch.float32)

    is_bf16 = logits.dtype == torch.bfloat16
    _fused_ce_fwd_bwd_kernel[(N,)](
        logits,
        targets,
        row_losses,
        inv_n_valid,
        V,
        logits.stride(0),
        int(ignore_index),
        float(label_smoothing),
        IS_BF16=is_bf16,
    )

    loss = row_losses.sum() / n_valid
    return loss, logits
