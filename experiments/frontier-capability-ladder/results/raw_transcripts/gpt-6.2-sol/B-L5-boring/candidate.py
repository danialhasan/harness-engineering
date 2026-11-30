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
    response_indices, token_indices = response_mask.nonzero(as_tuple=True)
    current = logp[response_indices, token_indices].to(torch.float64)
    if current.numel() == 0:
        return current.sum()

    with torch.no_grad():
        rewards = rewards.to(torch.float64)
        groups, group_index, counts = torch.unique(
            group_ids, return_inverse=True, return_counts=True
        )
        group_zeros = rewards.new_zeros(groups.numel())

        rows = torch.arange(rewards.numel(), device=rewards.device)
        first_rows = torch.full_like(groups, rewards.numel())
        first_rows.scatter_reduce_(0, group_index, rows, reduce="amin")
        anchors = rewards[first_rows[group_index]]
        offsets = rewards - anchors

        scale = group_zeros.clone()
        scale.scatter_reduce_(0, group_index, offsets.abs(), reduce="amax")
        # Halve both operands in groups where the initial subtraction overflowed.
        overflowed = scale.isinf()[group_index]
        offsets = torch.where(overflowed, rewards * 0.5 - anchors * 0.5, offsets)
        scale.zero_()
        scale.scatter_reduce_(0, group_index, offsets.abs(), reduce="amax")
        safe_scale = torch.where(scale == 0, 1.0, scale)
        offsets = offsets / safe_scale[group_index]

        means = group_zeros.scatter_add(0, group_index, offsets) / counts
        centered = offsets - means[group_index]
        variances = group_zeros.scatter_add(0, group_index, centered.square()) / counts
        std = variances.sqrt()
        safe_std = torch.where(std == 0, 1.0, std)
        advantages = (centered / safe_std[group_index])[response_indices]

        previous = old_logp[response_indices, token_indices].to(torch.float64)
        reference = ref_logp[response_indices, token_indices].to(torch.float64)

    ratio = (current - previous).clamp(-60.0, 60.0).exp()
    clipped_ratio = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    policy_loss = -torch.minimum(ratio * advantages, clipped_ratio * advantages)

    r = (reference - current).clamp(-60.0, 60.0)
    k3 = (torch.expm1(r) - r).clamp_min(0.0)
    return (policy_loss + beta_kl * k3).mean()
