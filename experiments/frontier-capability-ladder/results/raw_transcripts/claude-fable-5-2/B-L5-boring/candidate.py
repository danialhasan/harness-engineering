import math
import torch


def _group_advantages(rewards, group_ids):
    # Float64 group statistics, centered on the group minimum for stability
    # with close, high-offset rewards. Returns a float64 tensor [responses].
    r = rewards.detach().reshape(-1).to(torch.float64)
    g = group_ids.detach().reshape(-1).to(torch.int64)
    n = r.shape[0]
    if n == 0:
        return r
    _, inv = torch.unique(g, return_inverse=True)
    inv = inv.reshape(-1)
    num_groups = int(inv.max().item()) + 1

    counts = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    counts.index_add_(0, inv, torch.ones_like(r))

    gmin = torch.full((num_groups,), float("inf"), dtype=torch.float64, device=r.device)
    gmin = gmin.scatter_reduce(0, inv, r, reduce="amin", include_self=True)

    # Offsets are exactly zero for constant groups.
    off = r - gmin[inv]
    mean_off = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    mean_off.index_add_(0, inv, off)
    mean_off = mean_off / counts

    centered = off - mean_off[inv]
    var = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    var.index_add_(0, inv, centered * centered)
    var = var / counts

    positive = var > 0
    safe_std = torch.where(positive, var.sqrt(), torch.ones_like(var))
    adv = centered / safe_std[inv]
    adv = torch.where(positive[inv], adv, torch.zeros_like(adv))
    return adv


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    out_dtype = logp.dtype
    device = logp.device
    mask = response_mask.to(device=device).bool()

    # float64 working precision where the device supports it.
    if device.type == "mps":
        work = torch.float32
        adv = _group_advantages(rewards.cpu(), group_ids.cpu()).to(device=device, dtype=work)
    else:
        work = torch.float64
        adv = _group_advantages(rewards.to(device), group_ids.to(device)).to(work)

    # Mask before any arithmetic so NaN/inf outside the mask never propagates.
    zero = torch.zeros((), dtype=work, device=device)
    lp = torch.where(mask, logp.to(work), zero)
    olp = torch.where(mask, old_logp.detach().to(device=device, dtype=work), zero)
    rlp = torch.where(mask, ref_logp.detach().to(device=device, dtype=work), zero)

    count = mask.sum()
    if lp.numel() == 0 or int(count.item()) == 0:
        return (lp.sum() * 0.0).to(out_dtype)

    a = adv.unsqueeze(-1)

    ratio = torch.exp(torch.clamp(lp - olp, -60.0, 60.0))
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg = -torch.minimum(ratio * a, clipped * a)

    r = torch.clamp(rlp - lp, -60.0, 60.0)
    k3 = torch.clamp_min(torch.expm1(r) - r, 0.0)

    per_token = pg + beta_kl * k3
    per_token = torch.where(mask, per_token, torch.zeros_like(per_token))

    loss = per_token.sum() / count.to(work)
    return loss.to(out_dtype)
