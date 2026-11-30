import math
import torch


def dapo_grpo_loss(logp, old_logp, ref_logp, rewards, response_mask,
                   group_ids, eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    out_dtype = logp.dtype if logp.is_floating_point() else torch.float32
    device = logp.device
    mask = response_mask.to(device=device, dtype=torch.bool)

    # ---- group-normalized advantages (float64, centered, no epsilon) ----
    with torch.no_grad():
        r = rewards.detach().to(device=device, dtype=torch.float64).reshape(-1)
        gid = group_ids.detach().to(device=device).reshape(-1).to(torch.int64)
        n = r.shape[0]
        if n > 0:
            _, inv = torch.unique(gid, return_inverse=True)
            inv = inv.reshape(-1)
            g = int(inv.max().item()) + 1
            cnt = torch.zeros(g, dtype=torch.float64, device=device)
            cnt.scatter_add_(0, inv, torch.ones_like(r))
            # shift by the group minimum: exact zeros for constant groups,
            # and removes large common offsets before taking moments
            gmin = torch.zeros(g, dtype=torch.float64, device=device)
            gmin = gmin.scatter_reduce(0, inv, r, reduce="amin",
                                       include_self=False)
            d = r - gmin[inv]
            s = torch.zeros(g, dtype=torch.float64, device=device)
            s.scatter_add_(0, inv, d)
            dev = d - (s / cnt)[inv]
            # one refinement pass on the residual mean
            s2 = torch.zeros(g, dtype=torch.float64, device=device)
            s2.scatter_add_(0, inv, dev)
            dev = dev - (s2 / cnt)[inv]
            ss = torch.zeros(g, dtype=torch.float64, device=device)
            ss.scatter_add_(0, inv, dev * dev)
            var = ss / cnt
            std = torch.sqrt(var)
            ok = (var > 0) & torch.isfinite(std)
            safe_std = torch.where(ok, std, torch.ones_like(std))
            adv = torch.where(ok[inv], dev / safe_std[inv],
                              torch.zeros_like(dev))
        else:
            adv = r
        adv = adv.unsqueeze(-1)  # [R, 1]

    # ---- mask before any arithmetic ----
    lp = logp.to(torch.float64)
    zero = torch.zeros((), dtype=torch.float64, device=device)
    lp = torch.where(mask, lp, zero)
    olp = torch.where(mask, old_logp.detach().to(device=device,
                                                 dtype=torch.float64), zero)
    rlp = torch.where(mask, ref_logp.detach().to(device=device,
                                                 dtype=torch.float64), zero)

    ratio = torch.exp(torch.clamp(lp - olp, -60.0, 60.0))
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
    pg = -torch.minimum(surr1, surr2)

    rr = torch.clamp(rlp - lp, -60.0, 60.0)
    k3 = torch.clamp_min(torch.expm1(rr) - rr, 0.0)

    tok = pg + beta_kl * k3
    tok = torch.where(mask, tok, zero)

    count = int(mask.sum().item())
    total = tok.sum()
    loss = total / max(count, 1)
    return loss.to(out_dtype)
