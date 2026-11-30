import math
import torch


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    device = logp.device
    out_dtype = logp.dtype
    cdtype = torch.float64

    mask = response_mask.to(device=device, dtype=torch.bool)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    mask = mask.expand_as(logp)

    # ---------------- group-normalized advantages (float64, centered) ----------------
    r = rewards.detach().to(device=device, dtype=cdtype).reshape(-1)
    gids = group_ids.to(device=device).reshape(-1).long()
    R = r.shape[0]

    if R > 0:
        _, inv = torch.unique(gids, sorted=True, return_inverse=True)
        G = int(inv.max().item()) + 1
        counts = torch.bincount(inv, minlength=G).to(cdtype)
        sums = torch.zeros(G, dtype=cdtype, device=device).index_add_(0, inv, r)
        mean = sums / counts
        dev = r - mean[inv]
        sq = torch.zeros(G, dtype=cdtype, device=device).index_add_(0, inv, dev * dev)
        var = sq / counts
        std = torch.sqrt(var)

        gmin = torch.full((G,), float("inf"), dtype=cdtype, device=device)
        gmax = torch.full((G,), float("-inf"), dtype=cdtype, device=device)
        gmin = gmin.scatter_reduce(0, inv, r, reduce="amin", include_self=True)
        gmax = gmax.scatter_reduce(0, inv, r, reduce="amax", include_self=True)
        const = (gmin == gmax) | (std == 0) | (counts <= 1)

        safe_std = torch.where(const, torch.ones_like(std), std)
        adv = dev / safe_std[inv]
        adv = torch.where(const[inv], torch.zeros_like(adv), adv)
    else:
        adv = torch.zeros(0, dtype=cdtype, device=device)

    A = adv.unsqueeze(1)  # [R,1]

    # ---------------- per-token loss (mask before arithmetic) ----------------
    zero_l = torch.zeros((), dtype=logp.dtype, device=device)
    lp = torch.where(mask, logp, zero_l).to(cdtype)
    old = torch.where(mask, old_logp.detach().to(device), torch.zeros((), dtype=old_logp.dtype, device=device)).to(cdtype)
    ref = torch.where(mask, ref_logp.detach().to(device), torch.zeros((), dtype=ref_logp.dtype, device=device)).to(cdtype)

    log_ratio = torch.clamp(lp - old, -60.0, 60.0)
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg = -torch.minimum(ratio * A, clipped * A)

    rk = torch.clamp(ref - lp, -60.0, 60.0)
    k3 = torch.clamp_min(torch.expm1(rk) - rk, 0.0)

    tok = pg + beta_kl * k3
    tok = torch.where(mask, tok, torch.zeros((), dtype=cdtype, device=device))

    n_valid = mask.sum().to(cdtype)
    denom = torch.clamp_min(n_valid, 1.0)
    loss = tok.sum() / denom
    return loss.to(out_dtype)
