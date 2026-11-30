import math

import torch


def _group_advantages(rewards, group_ids):
    """Group-normalised advantages in float64 (population std, no epsilon)."""
    r = rewards.detach().reshape(-1).to(torch.float64)
    n = r.numel()
    if n == 0:
        return r
    gids = group_ids.detach().reshape(-1).to(device=r.device, dtype=torch.int64)
    uniq, inv = torch.unique(gids, sorted=False, return_inverse=True)
    inv = inv.reshape(-1)
    g = uniq.numel()

    counts = torch.zeros(g, dtype=torch.float64, device=r.device)
    counts.scatter_add_(0, inv, torch.ones_like(r))

    # Shift each group by its own minimum so high-offset rewards are centred
    # exactly, and identical rewards give exactly zero deviation.
    gmin = torch.full((g,), math.inf, dtype=torch.float64, device=r.device)
    gmin.scatter_reduce_(0, inv, r, reduce="amin", include_self=True)
    d = r - gmin[inv]

    mean = torch.zeros(g, dtype=torch.float64, device=r.device)
    mean.scatter_add_(0, inv, d)
    mean = mean / counts
    c = d - mean[inv]

    # Second centring pass to remove the residual rounding error of the mean.
    resid = torch.zeros(g, dtype=torch.float64, device=r.device)
    resid.scatter_add_(0, inv, c)
    resid = resid / counts
    c = c - resid[inv]

    var = torch.zeros(g, dtype=torch.float64, device=r.device)
    var.scatter_add_(0, inv, c * c)
    var = var / counts

    # A group is zero-variance when all its shifted rewards are exactly zero.
    gmax_dev = torch.zeros(g, dtype=torch.float64, device=r.device)
    gmax_dev.scatter_reduce_(0, inv, d, reduce="amax", include_self=True)
    valid = (var > 0) & (gmax_dev > 0)

    std = torch.sqrt(torch.where(valid, var, torch.ones_like(var)))
    adv = torch.where(valid[inv], c / std[inv], torch.zeros_like(c))
    return adv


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
    out_dtype = logp.dtype if logp.dtype.is_floating_point else torch.float32
    device = logp.device
    mask = response_mask.to(device=device, dtype=torch.bool)

    # Mask before any arithmetic so NaN/inf outside the mask never propagate
    # and masked tokens receive an exact zero gradient.
    lp = logp.to(torch.float64)
    zeros = torch.zeros((), dtype=torch.float64, device=device)
    lp = torch.where(mask, lp, zeros)
    olp = torch.where(mask, old_logp.detach().to(device=device, dtype=torch.float64), zeros)
    rlp = torch.where(mask, ref_logp.detach().to(device=device, dtype=torch.float64), zeros)

    adv = _group_advantages(rewards.to(device), group_ids).unsqueeze(-1)  # [R, 1]

    ratio = torch.exp(torch.clamp(lp - olp, -60.0, 60.0))
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg = -torch.minimum(ratio * adv, clipped * adv)

    r = torch.clamp(rlp - lp, -60.0, 60.0)
    k3 = torch.clamp(torch.expm1(r) - r, min=0.0)

    per_tok = pg + beta_kl * k3
    per_tok = torch.where(mask, per_tok, zeros)

    count = mask.sum().to(torch.float64).clamp(min=1.0)
    loss = per_tok.sum() / count  # empty mask -> differentiable zero
    return loss.to(out_dtype)
