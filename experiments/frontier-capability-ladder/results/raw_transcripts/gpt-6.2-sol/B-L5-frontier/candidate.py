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
    with torch.no_grad():
        rewards64 = rewards.detach().to(torch.float64)
        _, groups, counts = torch.unique(
            group_ids, return_inverse=True, return_counts=True
        )
        zeros = rewards64.new_zeros(counts.shape)

        # Halve groups where subtracting the group minimum could overflow.
        max_abs = zeros.scatter_reduce(
            0, groups, rewards64.abs(), reduce="amax", include_self=False
        )
        halve = max_abs > torch.finfo(torch.float64).max / 2
        scaled = rewards64 * torch.where(halve[groups], 0.5, 1.0)

        # Subtract a group anchor before computing the mean to retain small
        # differences between rewards with a large common offset.
        anchors = zeros.scatter_reduce(
            0, groups, scaled, reduce="amin", include_self=False
        )
        shifted = scaled - anchors[groups]
        spans = zeros.scatter_reduce(
            0, groups, shifted, reduce="amax", include_self=False
        )
        safe_spans = torch.where(spans > 0, spans, 1.0)
        shifted = shifted / safe_spans[groups]

        means = zeros.scatter_add(0, groups, shifted) / counts
        centered = shifted - means[groups]
        variances = zeros.scatter_add(0, groups, centered.square()) / counts
        stds = variances.sqrt()
        safe_stds = torch.where(stds > 0, stds, 1.0)
        advantages = centered / safe_stds[groups]

    rows, tokens = response_mask.nonzero(as_tuple=True)
    current = logp[rows, tokens].to(torch.float64)
    previous = old_logp.detach()[rows, tokens].to(torch.float64)
    reference = ref_logp.detach()[rows, tokens].to(torch.float64)

    ratio = (current - previous).clamp(-60.0, 60.0).exp()
    clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    advantage = advantages[rows]
    policy_loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)

    r = (reference - current).clamp(-60.0, 60.0)
    kl = (torch.expm1(r) - r).clamp_min(0.0)

    return (policy_loss + beta_kl * kl).sum() / max(current.numel(), 1)
