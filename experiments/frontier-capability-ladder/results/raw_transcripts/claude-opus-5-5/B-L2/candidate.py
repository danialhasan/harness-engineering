import math
import torch


def compute_vtrace_loss(rewards, values, bootstrap_values, target_logp,
                        behavior_logp, terminated, truncated, mask,
                        gamma=0.99, rho_bar=1.0, c_bar=1.0):
    T, B = values.shape
    dtype = values.dtype
    device = values.device

    mask = mask.to(torch.bool)
    terminated = terminated.to(torch.bool) & mask
    truncated = truncated.to(torch.bool) & mask

    zero = torch.zeros((), dtype=dtype, device=device)

    # Sanitize differentiable inputs; torch.where routes exactly zero gradient
    # to unselected (invalid) entries, even if they hold NaN.
    values_safe = torch.where(mask, values, zero.to(values.dtype))
    tlp_safe = torch.where(mask, target_logp, torch.zeros((), dtype=target_logp.dtype, device=device))

    with torch.no_grad():
        r = torch.where(mask, rewards.detach().to(dtype), zero)
        v = torch.where(mask, values.detach().to(dtype), zero)
        boot = torch.where(mask & ~terminated, bootstrap_values.detach().to(dtype), zero)
        tl = torch.where(mask, target_logp.detach().to(dtype), zero)
        bl = torch.where(mask, behavior_logp.detach().to(dtype), zero)
        raw = torch.where(mask, tl - bl, zero)

        def clipped_ratio(cap):
            cap = float(cap)
            if cap <= 0.0:
                return torch.zeros_like(raw)
            lr = torch.clamp(raw, max=math.log(cap))
            return torch.exp(lr)

        rho = torch.where(mask, clipped_ratio(rho_bar), zero)
        c = torch.where(mask, clipped_ratio(c_bar), zero)

        g = float(gamma)
        delta = torch.where(mask, rho * (r + g * boot - v), zero)

        # cont[t]: trace continues from t to t+1
        cont = torch.zeros((T, B), dtype=torch.bool, device=device)
        if T > 1:
            cont[:-1] = mask[:-1] & mask[1:] & ~terminated[:-1] & ~truncated[:-1]

        e = torch.zeros((T, B), dtype=dtype, device=device)
        adv = torch.zeros((T, B), dtype=dtype, device=device)
        e_next = torch.zeros((B,), dtype=dtype, device=device)
        for t in range(T - 1, -1, -1):
            ct = cont[t]
            e_next_used = torch.where(ct, e_next, zero)
            e_t = delta[t] + g * c[t] * e_next_used
            e_t = torch.where(mask[t], e_t, zero)
            a_t = rho[t] * (r[t] + g * (boot[t] + e_next_used) - v[t])
            a_t = torch.where(mask[t], a_t, zero)
            e[t] = e_t
            adv[t] = a_t
            e_next = e_t

        v_target = torch.where(mask, v + e, zero)
        count = mask.sum().to(dtype)
        denom = torch.clamp(count, min=1.0)

    pol_terms = torch.where(mask, -tlp_safe.to(dtype) * adv, zero)
    diff = values_safe.to(dtype) - v_target
    crit_terms = torch.where(mask, diff * diff, zero)

    policy_loss = pol_terms.sum() / denom
    critic_loss = crit_terms.sum() / denom
    return policy_loss + 0.5 * critic_loss
