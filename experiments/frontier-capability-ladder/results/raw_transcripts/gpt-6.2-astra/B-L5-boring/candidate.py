import torch


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    rows, cols = response_mask.nonzero(as_tuple=True)
    current = logp[rows, cols].to(torch.float64)
    if current.numel() == 0:
        return current.sum()

    with torch.no_grad():
        _, group, counts = torch.unique(
            group_ids, return_inverse=True, return_counts=True
        )
        reward = rewards.to(torch.float64)
        first = torch.full_like(counts, reward.numel())
        first.scatter_reduce_(
            0, group, torch.arange(reward.numel(), device=group.device),
            reduce="amin", include_self=True,
        )
        shifted = reward - reward[first][group]
        total = reward.new_zeros(counts.shape)
        total.scatter_add_(0, group, shifted)
        centered = shifted - (total / counts)[group]

        sum_sq = torch.zeros_like(total)
        sum_sq.scatter_add_(0, group, centered.square())
        std = (sum_sq / counts).sqrt()
        advantage = (centered / torch.where(std == 0, 1.0, std)[group])[rows]

        old = old_logp[rows, cols].to(torch.float64)
        ref = ref_logp[rows, cols].to(torch.float64)

    ratio = (current - old).clamp(-60.0, 60.0).exp()
    clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage)
    r = (ref - current).clamp(-60.0, 60.0)
    k3 = (torch.expm1(r) - r).clamp_min(0.0)
    return (policy_loss + beta_kl * k3).mean()
