import torch


def _group_advantages(rewards, group_ids):
    r = rewards.detach().to(torch.float64).reshape(-1)
    g = group_ids.reshape(-1).to(device=r.device, dtype=torch.long)
    n = r.numel()
    if n == 0:
        return r
    _, inv = torch.unique(g, sorted=True, return_inverse=True)
    num_groups = int(inv.max().item()) + 1 if inv.numel() > 0 else 0

    counts = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    counts.index_add_(0, inv, torch.ones_like(r))

    sums = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    sums.index_add_(0, inv, r)
    mean = sums / counts

    centered = r - mean[inv]
    sq = torch.zeros(num_groups, dtype=torch.float64, device=r.device)
    sq.index_add_(0, inv, centered * centered)
    var = sq / counts
    std = torch.sqrt(var)

    # Exact zero-variance detection: all rewards identical within group.
    gmin = torch.full((num_groups,), float("inf"), dtype=torch.float64, device=r.device)
    gmax = torch.full((num_groups,), float("-inf"), dtype=torch.float64, device=r.device)
    gmin = gmin.scatter_reduce(0, inv, r, reduce="amin", include_self=True)
    gmax = gmax.scatter_reduce(0, inv, r, reduce="amax", include_self=True)
    constant = (gmax == gmin) | (std == 0)

    std_tok = std[inv]
    const_tok = constant[inv]
    safe_std = torch.where(const_tok, torch.ones_like(std_tok), std_tok)
    adv = torch.where(const_tok, torch.zeros_like(centered), centered / safe_std)
    return adv


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    out_dtype = logp.dtype
    device = logp.device
    mask = response_mask.to(device=device).bool()

    adv = _group_advantages(rewards.to(device), group_ids.to(device))  # float64 [R]

    zeros_c = torch.zeros((), dtype=torch.float64, device=device)
    lp = torch.where(mask, logp.to(torch.float64), zeros_c)
    olp = torch.where(mask, old_logp.detach().to(device=device, dtype=torch.float64), zeros_c)
    rlp = torch.where(mask, ref_logp.detach().to(device=device, dtype=torch.float64), zeros_c)

    A = adv.reshape(-1, 1)
    if A.shape[0] != lp.shape[0]:
        A = A.reshape(lp.shape[0], 1)

    ratio = torch.exp(torch.clamp(lp - olp, -60.0, 60.0))
    clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    pg = -torch.minimum(ratio * A, clipped * A)

    r = torch.clamp(rlp - lp, -60.0, 60.0)
    k3 = torch.clamp_min(torch.expm1(r) - r, 0.0)

    tok = pg + beta_kl * k3
    tok = torch.where(mask, tok, zeros_c)

    n_valid = mask.sum()
    denom = torch.clamp_min(n_valid, 1).to(torch.float64)
    loss = tok.sum() / denom
    return loss.to(out_dtype)
