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
        groups, inverse, counts = torch.unique(
            group_ids, return_inverse=True, return_counts=True
        )
        values = rewards.to(dtype=torch.float64)
        group_zeros = values.new_zeros(groups.numel())

        # Shift each group before computing its mean to preserve small differences.
        anchors = torch.full_like(group_zeros, -torch.inf)
        anchors.scatter_reduce_(0, inverse, values, reduce="amax")
        shifted = values - anchors[inverse]
        means = group_zeros.scatter_add(0, inverse, shifted) / counts
        centered = shifted - means[inverse]

        variances = group_zeros.scatter_add(0, inverse, centered.square()) / counts
        stds = variances.sqrt()
        safe_stds = torch.where(stds > 0, stds, 1.0)
        advantages = torch.where(
            stds[inverse] > 0, centered / safe_stds[inverse], 0.0
        )

    current = logp.masked_fill(~response_mask, 0.0).to(dtype=torch.float64)
    old = old_logp.detach().masked_fill(~response_mask, 0.0).to(dtype=torch.float64)
    reference = ref_logp.detach().masked_fill(~response_mask, 0.0).to(
        dtype=torch.float64
    )

    ratio = (current - old).clamp(-60.0, 60.0).exp()
    clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    advantages = advantages[:, None]
    policy_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages)

    r = (reference - current).clamp(-60.0, 60.0)
    kl = (torch.expm1(r) - r).clamp_min(0.0)

    token_loss = (policy_loss + beta_kl * kl).masked_fill(~response_mask, 0.0)
    return token_loss.sum() / response_mask.sum().clamp_min(1)
