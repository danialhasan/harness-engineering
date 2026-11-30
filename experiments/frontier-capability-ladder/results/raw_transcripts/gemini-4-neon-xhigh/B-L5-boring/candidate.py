import torch


def dapo_grpo_loss(
    logp,
    old_logp,
    ref_logp,
    rewards,
    response_mask,
    group_ids,
    eps_low=0.2,
    eps_high=0.28,
    beta_kl=0.04,
):
    dtype = logp.dtype
    device = logp.device
    R, T = logp.shape

    mask_bool = response_mask.to(torch.bool)
    zero_rt = torch.zeros_like(logp)
    logp_safe = torch.where(mask_bool, logp, zero_rt)

    if R == 0 or T == 0:
        return (logp_safe * 0.0).sum()

    with torch.no_grad():
        _, inv_idx, counts = torch.unique(group_ids, sorted=True, return_inverse=True, return_counts=True)
        num_groups = counts.shape[0]

        r64 = rewards.detach().to(torch.float64)
        anchor = torch.zeros((num_groups,), device=device, dtype=torch.float64)
        anchor.scatter_(0, inv_idx, r64)
        r_shift = r64 - anchor[inv_idx]

        sum_shift = torch.zeros((num_groups,), device=device, dtype=torch.float64)
        sum_shift.scatter_add_(0, inv_idx, r_shift)
        counts_f64 = counts.to(torch.float64)
        mean_shift = sum_shift / counts_f64

        centered = r_shift - mean_shift[inv_idx]
        sum_sq = torch.zeros((num_groups,), device=device, dtype=torch.float64)
        sum_sq.scatter_add_(0, inv_idx, centered * centered)
        var = sum_sq / counts_f64

        has_var = (var > 0.0) & (counts > 1)
        std = torch.sqrt(torch.where(has_var, var, torch.ones_like(var)))
        adv64 = torch.where(has_var[inv_idx], centered / std[inv_idx], torch.zeros_like(centered))
        adv_2d = adv64.to(dtype).unsqueeze(1)

        old_logp_safe = torch.where(mask_bool, old_logp.detach().to(dtype), zero_rt)
        ref_logp_safe = torch.where(mask_bool, ref_logp.detach().to(dtype), zero_rt)

    log_ratio = torch.clamp(logp_safe - old_logp_safe, min=-60.0, max=60.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, min=1.0 - eps_low, max=1.0 + eps_high)
    pg_loss = -torch.minimum(ratio * adv_2d, clipped_ratio * adv_2d)

    r_kl = torch.clamp(ref_logp_safe - logp_safe, min=-60.0, max=60.0)
    k3 = torch.clamp_min(torch.expm1(r_kl) - r_kl, 0.0)

    token_loss = torch.where(mask_bool, pg_loss + beta_kl * k3, zero_rt)
    denom = mask_bool.sum().to(dtype).clamp_min(1.0)
    return token_loss.sum() / denom
