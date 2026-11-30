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
    valid_values = torch.where(mask, values, 0)
    valid_target_logp = torch.where(mask, target_logp, 0)

    if values.numel() == 0:
        return valid_target_logp.sum() + 0.5 * valid_values.sum()

    with torch.no_grad():
        reward = torch.where(mask, rewards, 0)
        bootstrap = torch.where(mask & ~terminated, bootstrap_values, 0)
        log_ratio = valid_target_logp - torch.where(mask, behavior_logp, 0)

        def clipped_ratio(cap):
            if cap == 0:
                return torch.zeros_like(log_ratio)
            return log_ratio.clamp_max(math.log(cap)).exp()

        rho = clipped_ratio(rho_bar)
        c = clipped_ratio(c_bar)
        delta = rho * (reward + gamma * bootstrap - valid_values)

        next_valid = torch.cat((mask[1:], torch.zeros_like(mask[:1])), dim=0)
        continues = mask & next_valid & ~terminated & ~truncated

        corrections = torch.empty_like(delta)
        next_error = torch.zeros_like(delta[0])
        for t in range(values.shape[0] - 1, -1, -1):
            trace = torch.where(continues[t], gamma * c[t] * next_error, 0)
            next_error = delta[t] + trace
            corrections[t] = next_error

        following_error = torch.cat(
            (corrections[1:], torch.zeros_like(corrections[:1])), dim=0
        )
        following_error = torch.where(continues, following_error, 0)
        advantage = rho * (
            reward + gamma * (bootstrap + following_error) - valid_values
        )
        value_target = valid_values + corrections

    policy_terms = torch.where(mask, -valid_target_logp * advantage, 0)
    critic_terms = torch.where(mask, valid_values - value_target, 0).square()
    count = mask.sum().clamp_min(1)
    return policy_terms.sum() / count + 0.5 * (critic_terms.sum() / count)
