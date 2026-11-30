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
    dtype = values.dtype
    device = values.device
    T, B = values.shape

    mask_bool = mask.to(torch.bool)
    term_bool = terminated.to(torch.bool)
    trunc_bool = truncated.to(torch.bool)

    zero_tb = torch.zeros_like(values)
    val_safe = torch.where(mask_bool, values, zero_tb)
    tlogp_safe = torch.where(mask_bool, target_logp, zero_tb)

    if T == 0 or B == 0:
        return (val_safe * 0.0 + tlogp_safe * 0.0).sum()

    with torch.no_grad():
        r_d = torch.where(mask_bool, rewards.detach().to(dtype), zero_tb)
        v_d = torch.where(mask_bool, values.detach().to(dtype), zero_tb)
        bv_d = torch.where(mask_bool & (~term_bool), bootstrap_values.detach().to(dtype), zero_tb)
        tlp_d = torch.where(mask_bool, target_logp.detach().to(dtype), zero_tb)
        blp_d = torch.where(mask_bool, behavior_logp.detach().to(dtype), zero_tb)

        raw_log_ratio = torch.where(mask_bool, tlp_d - blp_d, zero_tb)

        if rho_bar <= 0.0:
            rho = zero_tb
        else:
            log_rho_bar = math.log(float(rho_bar))
            rho = torch.where(mask_bool, torch.exp(torch.clamp(raw_log_ratio, max=log_rho_bar)), zero_tb)

        if c_bar <= 0.0:
            c = zero_tb
        else:
            log_c_bar = math.log(float(c_bar))
            c = torch.where(mask_bool, torch.exp(torch.clamp(raw_log_ratio, max=log_c_bar)), zero_tb)

        delta = torch.where(mask_bool, rho * (r_d + gamma * bv_d - v_d), zero_tb)

        v_target = torch.zeros_like(v_d)
        adv = torch.zeros_like(v_d)
        zero_b = torch.zeros((B,), device=device, dtype=dtype)
        false_b = torch.zeros((B,), device=device, dtype=torch.bool)
        e_next = zero_b

        for t in range(T - 1, -1, -1):
            m_t = mask_bool[t]
            if t == T - 1:
                cont = false_b
            else:
                cont = m_t & mask_bool[t + 1] & (~term_bool[t]) & (~trunc_bool[t])

            e_cont = torch.where(cont, e_next, zero_b)
            e_t = torch.where(m_t, delta[t] + gamma * c[t] * e_cont, zero_b)
            v_target[t] = torch.where(m_t, v_d[t] + e_t, zero_b)
            adv[t] = torch.where(
                m_t,
                rho[t] * (r_d[t] + gamma * (bv_d[t] + e_cont) - v_d[t]),
                zero_b,
            )
            e_next = e_t

    denom = mask_bool.to(dtype).sum().clamp_min(1.0)
    pg_terms = torch.where(mask_bool, -tlogp_safe * adv, zero_tb)
    vf_terms = torch.where(mask_bool, (val_safe - v_target) ** 2, zero_tb)

    policy_loss = pg_terms.sum() / denom
    critic_loss = vf_terms.sum() / denom
    return policy_loss + 0.5 * critic_loss
