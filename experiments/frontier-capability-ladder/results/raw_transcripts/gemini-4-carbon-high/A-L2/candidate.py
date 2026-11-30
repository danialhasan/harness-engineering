import torch
import triton
import triton.language as tl


@triton.jit
def _count_valid_targets_kernel(
    Targets_ptr,
    ValidCount_ptr,
    M,
    ignore_index,
    BLOCK_M: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_M)
    count = tl.zeros((1,), dtype=tl.int32)
    for start in range(0, M, BLOCK_M):
        idx = start + offs
        mask = idx < M
        t = tl.load(Targets_ptr + idx, mask=mask, other=ignore_index)
        valid = mask & (t != ignore_index)
        count = count + tl.sum(valid.to(tl.int32), axis=0)
    tl.store(ValidCount_ptr + tl.arange(0, 1), count)


@triton.jit
def _fused_ce_row_fwd_bwd_kernel(
    Logits_ptr,
    Targets_ptr,
    ValidCount_ptr,
    RowLoss_ptr,
    V,
    stride_m,
    ignore_index,
    smoothing,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = Logits_ptr + row * stride_m
    t = tl.load(Targets_ptr + row)

    offs_base = tl.arange(0, BLOCK_V)

    if t == ignore_index:
        zero_vec = tl.zeros((BLOCK_V,), dtype=Logits_ptr.dtype.element_ty)
        for v_start in range(0, V, BLOCK_V):
            offs_v = v_start + offs_base
            mask_v = offs_v < V
            tl.store(row_ptr + offs_v, zero_vec, mask=mask_v)
        tl.store(RowLoss_ptr + row + tl.arange(0, 1), tl.zeros((1,), dtype=tl.float32))
    else:
        n_valid = tl.load(ValidCount_ptr).to(tl.float32)
        inv_valid = 1.0 / n_valid
        inv_V = 1.0 / V

        # Pass 1: online log-sum-exp in float32 across vocabulary chunks
        m_i = tl.zeros((1,), dtype=tl.float32) - float("inf")
        d_i = tl.zeros((1,), dtype=tl.float32)
        for v_start in range(0, V, BLOCK_V):
            offs_v = v_start + offs_base
            mask_v = offs_v < V
            x = tl.load(row_ptr + offs_v, mask=mask_v, other=-float("inf")).to(tl.float32)
            m_blk = tl.max(x, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m_i = m_new

        x_t = tl.load(row_ptr + t).to(tl.float32)
        lse = m_i + tl.log(d_i)

        one_minus_s = 1.0 - smoothing
        smooth_per_v = smoothing * inv_V
        sum_diff_scaled = tl.zeros((1,), dtype=tl.float32)

        # Pass 2: centered mean accumulation + in-place d_logits writeback
        for v_start in range(0, V, BLOCK_V):
            offs_v = v_start + offs_base
            mask_v = offs_v < V
            x = tl.load(row_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            p = tl.where(mask_v, tl.exp(x - lse), 0.0)
            safe_sub = (tl.abs(x) < 1.0e38) & (tl.abs(m_i) < 1.0e38)
            diff_v = tl.where(safe_sub, (x - m_i) * inv_V, x * inv_V - m_i * inv_V)
            sum_diff_scaled = sum_diff_scaled + tl.sum(tl.where(mask_v, diff_v, 0.0), axis=0)

            is_target = offs_v == t
            grad = (p - smooth_per_v - tl.where(is_target, one_minus_s, 0.0)) * inv_valid
            tl.store(row_ptr + offs_v, grad.to(Logits_ptr.dtype.element_ty), mask=mask_v)

        safe_target = (tl.abs(x_t) < 1.0e38) & (tl.abs(m_i) < 1.0e38)
        target_term = tl.where(
            safe_target,
            one_minus_s * (m_i - x_t),
            one_minus_s * m_i - one_minus_s * x_t,
        )
        loss_i = tl.log(d_i) + target_term - smoothing * sum_diff_scaled
        tl.store(RowLoss_ptr + row + tl.arange(0, 1), loss_i)


@triton.jit
def _reduce_mean_loss_kernel(
    RowLoss_ptr,
    ValidCount_ptr,
    OutLoss_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    n_valid = tl.load(ValidCount_ptr)
    if n_valid == 0:
        nan_val = tl.zeros((1,), dtype=tl.float32) + float("nan")
        tl.store(OutLoss_ptr + tl.arange(0, 1), nan_val)
    else:
        offs = tl.arange(0, BLOCK_M)
        total = tl.zeros((1,), dtype=tl.float32)
        for start in range(0, M, BLOCK_M):
            idx = start + offs
            mask = idx < M
            vals = tl.load(RowLoss_ptr + idx, mask=mask, other=0.0)
            total = total + tl.sum(vals, axis=0)
        mean_loss = total / n_valid.to(tl.float32)
        tl.store(OutLoss_ptr + tl.arange(0, 1), mean_loss)


def fused_cross_entropy_fwd_bwd(logits, targets, ignore_index=-100, label_smoothing=0.1):
    M, V = logits.shape
    device = logits.device

    if M == 0:
        loss = torch.tensor(float("nan"), device=device, dtype=torch.float32)
        return loss, logits

    valid_count = torch.empty((1,), device=device, dtype=torch.int32)
    row_losses = torch.empty((M,), device=device, dtype=torch.float32)
    out_loss = torch.empty((), device=device, dtype=torch.float32)

    block_m = min(1024, max(16, triton.next_power_of_2(M)))
    block_v = min(4096, max(16, triton.next_power_of_2(V)))
    num_warps = 8 if block_v >= 2048 else 4

    with torch.cuda.device(device):
        _count_valid_targets_kernel[(1,)](
            targets,
            valid_count,
            M,
            int(ignore_index),
            BLOCK_M=block_m,
            num_warps=4,
        )
        _fused_ce_row_fwd_bwd_kernel[(M,)](
            logits,
            targets,
            valid_count,
            row_losses,
            V,
            logits.stride(0),
            int(ignore_index),
            float(label_smoothing),
            BLOCK_V=block_v,
            num_warps=num_warps,
        )
        _reduce_mean_loss_kernel[(1,)](
            row_losses,
            valid_count,
            out_loss,
            M,
            BLOCK_M=block_m,
            num_warps=4,
        )

    return out_loss, logits
