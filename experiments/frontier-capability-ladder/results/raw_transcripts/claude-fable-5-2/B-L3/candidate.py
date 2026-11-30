import math

import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    std = torch.exp(log_std)
    z = (raw_action - mean) / std
    normal_logp = -0.5 * z * z - log_std - 0.5 * math.log(2.0 * math.pi)
    correction = 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
    return (normal_logp - correction).sum(dim=-1, keepdim=True)


def sac_update_step(
    actor,
    critic1,
    critic2,
    target1,
    target2,
    log_alpha,
    actor_opt,
    critic_opt,
    alpha_opt,
    batch,
    gamma=0.99,
    tau=0.005,
    target_entropy=None,
):
    obs, action, reward, next_obs, terminated = batch
    alpha = log_alpha.detach().exp()

    # Sample next actions first, then current actions (RNG order matters).
    with torch.no_grad():
        next_mean, next_log_std = actor(next_obs)
        next_log_std = torch.clamp(next_log_std, -20.0, 2.0)
        next_raw = next_mean + torch.exp(next_log_std) * torch.randn_like(next_mean)
        next_logp = tanh_gaussian_log_prob(next_mean, next_log_std, next_raw)
        next_action = torch.tanh(next_raw)

    mean, log_std = actor(obs)
    log_std = torch.clamp(log_std, -20.0, 2.0)
    raw = mean + torch.exp(log_std) * torch.randn_like(mean)
    logp = tanh_gaussian_log_prob(mean, log_std, raw)
    new_action = torch.tanh(raw)

    if target_entropy is None:
        target_entropy = -float(mean.shape[-1])

    # Critic update.
    with torch.no_grad():
        target_q = torch.min(
            target1(next_obs, next_action), target2(next_obs, next_action)
        )
        not_done = (~terminated.bool()).to(reward.dtype)
        y = reward + gamma * not_done * (target_q - alpha * next_logp)
    y = y.detach()

    q1 = critic1(obs, action)
    q2 = critic2(obs, action)
    critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()

    # Actor update with the updated critics, with no gradients into critic params.
    critic_params = list(critic1.parameters()) + list(critic2.parameters())
    flags = [p.requires_grad for p in critic_params]
    for p in critic_params:
        p.requires_grad_(False)
    try:
        q_pi = torch.min(critic1(obs, new_action), critic2(obs, new_action))
        actor_loss = (alpha * logp - q_pi).mean()
        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()
    finally:
        for p, f in zip(critic_params, flags):
            p.requires_grad_(f)

    # Temperature update.
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # Polyak update of the targets.
    with torch.no_grad():
        for tgt, src in ((target1, critic1), (target2, critic2)):
            for tp, sp in zip(tgt.parameters(), src.parameters()):
                tp.mul_(1.0 - tau).add_(sp.detach(), alpha=tau)

    return {
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "alpha_loss": alpha_loss.detach(),
    }
