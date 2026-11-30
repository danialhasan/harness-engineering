import math
import torch


def _log_cap(cap):
    cap = float(cap)
    if cap <= 0.0:
        return float("-inf")
    return math.log(cap)


def compute_vtrace_loss(
    rewards,
    values,
    bootstrap_values,
    target_logp,
    behavior_logp,
    terminated,
    truncated,
    mask,
    gamma=0.99,
    rho_bar=1.0,
    c_bar=1.0,
):
    dtype = torch.promote_types(values.dtype, target_logp.dtype)
    if not dtype.is_floating_point:
        dtype = torch.get_default_dtype()

    valid = mask.bool()
    term = terminated.bool()
    trunc = truncated.bool()

    zero = torch.zeros((), dtype=dtype, device=values.device)

    # Sanitize before any arithmetic so invalid (possibly NaN) entries get
    # exactly zero gradient and never contaminate the computation.
    values_s = torch.where(valid, values.to(dtype), zero)
    target_logp_s = torch.where(valid, target_logp.to(dtype), zero)

    T = values.shape[0]

    with torch.no_grad():
        v_d = values_s.detach()
        tl_d = target_logp_s.detach()
        r_d = torch.where(valid, rewards.detach().to(dtype), zero)
        bl_d = torch.where(valid, behavior_logp.detach().to(dtype), zero)
        b_d = torch.where(
            valid & ~term, bootstrap_values.detach().to(dtype), zero
        )

        log_ratio = tl_d - bl_d
        rho = torch.exp(torch.clamp(log_ratio, max=_log_cap(rho_bar)))
        c = torch.exp(torch.clamp(log_ratio, max=_log_cap(c_bar)))
        rho = torch.where(valid, rho, zero)
        c = torch.where(valid, c, zero)

        delta = rho * (r_d + gamma * b_d - v_d)

        # Trace continues from t to t+1 only if both are valid and t neither
        # terminates nor truncates.
        cont = torch.zeros_like(valid)
        if T > 1:
            cont[:-1] = valid[:-1] & valid[1:] & ~term[:-1] & ~trunc[:-1]

        e = torch.zeros_like(delta)
        e_next_used = torch.zeros_like(delta)
        e_next = torch.zeros_like(delta[0]) if T > 0 else None
        for t in range(T - 1, -1, -1):
            carried = torch.where(cont[t], e_next, torch.zeros_like(e_next))
            e_next_used[t] = carried
            e_t = delta[t] + gamma * c[t] * carried
            e_t = torch.where(valid[t], e_t, torch.zeros_like(e_t))
            e[t] = e_t
            e_next = e_t

        v_target = torch.where(valid, v_d + e, zero)
        adv = rho * (r_d + gamma * (b_d + e_next_used) - v_d)
        adv = torch.where(valid, adv, zero)

        count = valid.sum().to(dtype).clamp(min=1.0)

    policy_loss = (-(target_logp_s * adv)).sum() / count
    critic_loss = ((values_s - v_target) ** 2).sum() / count

    return policy_loss + 0.5 * critic_loss
