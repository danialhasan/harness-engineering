import math
import torch


def _group_advantages(rewards, group_ids):
    r = rewards.detach().to(torch.float64).reshape(-1)
    n = r.shape[0]
    if n == 0:
        return r
    gids = group_ids.reshape(-1).to(torch.int64)
    _, inv = torch.unique(gids, sorted=False, return_inverse=True)
    G = int(inv.max().item()) + 1 if inv.numel() > 0 else 0
    device = r.device

    gmin = torch.zeros(G, dtype=torch.float64, device=device).scatter_reduce(
        0, inv, r, reduce="amin", include_self=False)
    gmax = torch.zeros(G, dtype=torch.float64, device=device).scatter_reduce(
        0, inv, r, reduce="amax", include_self=False)
    counts = torch.zeros(G, dtype=torch.float64, device=device).scatter_add(
        0, inv, torch.ones_like(r))

    # Shifted (stable) mean
    shifted = r - gmin[inv]
    ssum = torch.zeros(G, dtype=torch.float64, device=device).scatter_add(0, inv, shifted)
    mean = gmin + ssum / counts
    centered = r - mean[inv]
    sq = torch.zeros(G, dtype=torch.float64, device=device).scatter_add(
        0, inv, centered * centered)
    var = sq / counts
    std = torch.sqrt(var)

    zero_var = (gmax == gmin) | (std <= 0) | (counts <= 1)
    safe_std = torch.where(zero_var, torch.ones_like(std), std)
    adv = centered / safe_std[inv]
    adv = torch.where(zero_var[inv], torch.zeros_like(adv), adv)
    return adv


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    dtype = logp.dtype
    device = logp.device
    mask = response_mask.to(torch.bool).to(device)

    adv = _group_advantages(rewards.to(device), group_ids.to(device)).to(dtype)

    zeros = torch.zeros((), dtype=dtype, device=device)
    lp = torch.where(mask, logp, zeros)
    olp = torch.where(mask, old_logp.detach().to(dtype), zeros)
    rlp = torch.where(mask, ref_logp.detach().to(dtype), zeros)

    A = adv.reshape(-1, 1)

    log_ratio = torch.clamp(lp - olp, -60.0, 60.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg = -torch.minimum(ratio * A, clipped * A)

    rr = torch.clamp(rlp - lp, -60.0, 60.0)
    k3 = torch.clamp_min(torch.expm1(rr) - rr, 0.0)

    per_tok = pg + beta_kl * k3
    per_tok = torch.where(mask, per_tok, zeros)

    count = mask.sum()
    denom = torch.clamp(count, min=1).to(dtype)
    return per_tok.sum() / denom
