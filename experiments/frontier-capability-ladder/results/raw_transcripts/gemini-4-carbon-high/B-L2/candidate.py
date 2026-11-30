import math
import torch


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
    T, B = values.shape
    dtype = values.dtype
    device = values.device

    zeros_v = torch.zeros_like(values)
    zeros_lp = torch.zeros_like(target_logp)

    # Sanitize live differentiable tensors via torch.where so invalid NaN positions
    # produce exact 0.0 forward values and exact 0.0 gradients.
    clean_values = torch.where(mask, values, zeros_v)
    clean_target_logp = torch.where(mask, target_logp, zeros_lp)

    if T == 0 or B == 0:
        return (clean_target_logp.sum() + clean_values.sum()) * 0.0

    with torch.no_grad():
        r = torch.where(mask, rewards.detach(), zeros_v).to(dtype)
        v_det = clean_values.detach()
        bv = torch.where(mask, bootstrap_values.detach(), zeros_v).to(dtype)
        tlp_det = clean_target_logp.detach().to(dtype)
        blp_det = torch.where(mask, behavior_logp.detach(), zeros_lp).to(dtype)

        log_ratio = tlp_det - blp_det

        if rho_bar <= 0.0:
            rho = torch.zeros_like(log_ratio)
        else:
            log_rho_bar = math.log(float(rho_bar))
            rho = torch.exp(torch.clamp(log_ratio, max=log_rho_bar))
        rho = torch.where(mask, rho, zeros_v)

        if c_bar <= 0.0:
            c = torch.zeros_like(log_ratio)
        else:
            log_c_bar = math.log(float(c_bar))
            c = torch.exp(torch.clamp(log_ratio, max=log_c_bar))
        c = torch.where(mask, c, zeros_v)

        b_val = torch.where(terminated, zeros_v, bv)
        b_val = torch.where(mask, b_val, zeros_v)

        deltas = torch.where(mask, rho * (r + gamma * b_val - v_det), zeros_v)

        e = torch.zeros_like(v_det)
        adv = torch.zeros_like(v_det)

        e_next = torch.zeros((B,), device=device, dtype=dtype)
        zero_b = torch.zeros((B,), device=device, dtype=dtype)

        for t in range(T - 1, -1, -1):
            m_t = mask[t]
            if t < T - 1:
                cont_t = m_t & mask[t + 1] & (~terminated[t]) & (~truncated[t])
            else:
                cont_t = torch.zeros((B,), device=device, dtype=torch.bool)

            e_bootstrap_add = torch.where(cont_t, e_next, zero_b)
            e_t = torch.where(m_t, deltas[t] + gamma * c[t] * e_bootstrap_add, zero_b)
            next_v_t = b_val[t] + e_bootstrap_add
            adv_t = torch.where(m_t, rho[t] * (r[t] + gamma * next_v_t - v_det[t]), zero_b)

            e[t] = e_t
            adv[t] = adv_t
            e_next = e_t

        v_target = torch.where(mask, v_det + e, zeros_v)

    valid_count = mask.sum()
    denom = valid_count.clamp_min(1).to(dtype)

    policy_terms = torch.where(mask, -clean_target_logp.to(dtype) * adv, zeros_v)
    critic_diffs = torch.where(mask, clean_values - v_target, zeros_v)
    critic_terms = critic_diffs * critic_diffs

    policy_loss = policy_terms.sum() / denom
    critic_loss = critic_terms.sum() / denom
    zero_anchor = (clean_target_logp.sum().to(dtype) + clean_values.sum()) * 0.0

    return policy_loss + 0.5 * critic_loss + zero_anchor
