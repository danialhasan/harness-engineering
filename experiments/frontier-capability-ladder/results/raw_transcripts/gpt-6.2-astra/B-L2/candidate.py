import math

import torch


def compute_vtrace_loss(rewards, values, bootstrap_values, target_logp,
                        behavior_logp, terminated, truncated, mask,
                        gamma=0.99, rho_bar=1.0, c_bar=1.0):
    valid_values = torch.where(mask, values, 0.0)
    valid_logp = torch.where(mask, target_logp, 0.0)

    def clipped_ratio(log_ratio, cap):
        if cap == 0:
            return torch.zeros_like(log_ratio)
        return log_ratio.clamp_max(math.log(cap)).exp()

    with torch.no_grad():
        log_ratio = valid_logp - torch.where(mask, behavior_logp, 0.0)
        rho = clipped_ratio(log_ratio, rho_bar)
        c = clipped_ratio(log_ratio, c_bar)
        reward = torch.where(mask, rewards, 0.0)
        bootstrap = torch.where(mask & ~terminated, bootstrap_values, 0.0)
        delta = rho * (reward + gamma * bootstrap - valid_values)

        targets = torch.empty_like(delta)
        advantages = torch.empty_like(delta)
        next_error = delta.new_zeros(delta.shape[1:])
        next_valid = mask.new_zeros(mask.shape[1:])

        for t in range(delta.shape[0] - 1, -1, -1):
            continues = mask[t] & next_valid & ~terminated[t] & ~truncated[t]
            correction = torch.where(continues, next_error, 0.0)
            error = torch.where(
                continues, delta[t] + gamma * c[t] * correction, delta[t]
            )
            targets[t] = valid_values[t] + error
            advantages[t] = rho[t] * (
                reward[t] + gamma * (bootstrap[t] + correction) - valid_values[t]
            )
            next_error = error
            next_valid = mask[t]

    count = mask.sum().clamp_min(1)
    policy_loss = -(valid_logp * advantages).sum() / count
    critic_loss = (valid_values - targets).square().sum() / count
    return policy_loss + 0.5 * critic_loss
