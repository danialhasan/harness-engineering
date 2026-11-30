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
    R, T = logp.shape
    out_dtype = logp.dtype
    device = logp.device

    zeros_lp = torch.zeros_like(logp)
    clean_logp = torch.where(response_mask, logp, zeros_lp)

    if R == 0 or T == 0:
        return clean_logp.sum() * 0.0

    with torch.no_grad():
        unique_groups, inv_idx = torch.unique(group_ids.detach(), return_inverse=True)
        G = unique_groups.numel()

        r64 = rewards.detach().to(torch.float64)
        counts = torch.zeros((G,), device=device, dtype=torch.float64)
        counts.scatter_add_(0, inv_idx, torch.ones_like(r64))

        # Two-pass centered float64 reduction with compensated residual refinement
        sum_r = torch.zeros((G,), device=device, dtype=torch.float64)
        sum_r.scatter_add_(0, inv_idx, r64)
        mean_g = sum_r / counts

        diff1 = r64 - mean_g[inv_idx]
        corr_sum = torch.zeros((G,), device=device, dtype=torch.float64)
        corr_sum.scatter_add_(0, inv_idx, diff1)
        diff = diff1 - (corr_sum / counts)[inv_idx]

        sq_sum = torch.zeros((G,), device=device, dtype=torch.float64)
        sq_sum.scatter_add_(0, inv_idx, diff * diff)
        std_g = torch.sqrt(sq_sum / counts)

        std_resp = std_g[inv_idx]
        adv64 = torch.where(std_resp > 0.0, diff / std_resp, torch.zeros_like(diff)).unsqueeze(1)

        clean_old64 = torch.where(
            response_mask,
            old_logp.detach().to(torch.float64),
            torch.zeros((R, T), device=device, dtype=torch.float64),
        )
        clean_ref64 = torch.where(
            response_mask,
            ref_logp.detach().to(torch.float64),
            torch.zeros((R, T), device=device, dtype=torch.float64),
        )

    clean_logp64 = clean_logp.to(torch.float64)
    log_ratio = torch.clamp(clean_logp64 - clean_old64, -60.0, 60.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(eps_low), 1.0 + float(eps_high))

    pg_loss = -torch.minimum(ratio * adv64, clipped_ratio * adv64)

    r_kl = torch.clamp(clean_ref64 - clean_logp64, -60.0, 60.0)
    k3 = torch.clamp(torch.expm1(r_kl) - r_kl, min=0.0)

    token_loss = pg_loss + float(beta_kl) * k3
    masked_loss = torch.where(response_mask, token_loss, torch.zeros_like(token_loss))

    valid_count = response_mask.sum()
    denom = valid_count.clamp_min(1).to(torch.float64)
    loss64 = masked_loss.sum() / denom + clean_logp64.sum() * 0.0
    return loss64.to(out_dtype)
