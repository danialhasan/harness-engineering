import torch


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    with torch.no_grad():
        values = rewards.to(device=logp.device, dtype=torch.float64)
        labels, inverse, counts = torch.unique(
            group_ids.to(logp.device), return_inverse=True, return_counts=True
        )
        anchors = torch.full_like(labels, float("inf"), dtype=torch.float64)
        anchors.scatter_reduce_(0, inverse, values, reduce="amin")

        offsets = values - anchors[inverse]
        totals = torch.zeros_like(anchors).scatter_add_(0, inverse, offsets)
        centered = offsets - (totals / counts)[inverse]
        squared_sums = torch.zeros_like(anchors).scatter_add_(
            0, inverse, centered.square()
        )
        std = (squared_sums / counts).sqrt()
        safe_std = torch.where(std == 0, 1.0, std)
        advantage = centered / safe_std[inverse]

    mask = response_mask.to(logp.device)
    rows, cols = mask.nonzero(as_tuple=True)
    current = logp[rows, cols].to(torch.float64)
    if current.numel() == 0:
        return current.sum()

    previous = old_logp.detach()[rows, cols].to(torch.float64)
    reference = ref_logp.detach()[rows, cols].to(torch.float64)
    ratio = (current - previous).clamp(-60.0, 60.0).exp()
    clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    a = advantage[rows]
    policy_loss = -torch.minimum(ratio * a, clipped * a)

    r = (reference - current).clamp(-60.0, 60.0)
    k3 = (torch.expm1(r) - r).clamp_min(0.0)
    return (policy_loss + float(beta_kl) * k3).mean()
