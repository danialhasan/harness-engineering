import math

import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    z = (raw_action - mean) * torch.exp(-log_std)
    log_density = -0.5 * (z.square() + math.log(2.0 * math.pi)) - log_std
    log_jacobian = 2.0 * (
        math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action)
    )
    return (log_density - log_jacobian).sum(dim=-1, keepdim=True)


def sac_update_step(
    actor, critic1, critic2, target1, target2, log_alpha,
    actor_opt, critic_opt, alpha_opt, batch, gamma=0.99, tau=0.005,
    target_entropy=None,
):
    obs, action, reward, next_obs, terminated = batch
    if target_entropy is None:
        target_entropy = -action.shape[-1]

    def sample_action(state):
        mean, log_std = actor(state)
        log_std = log_std.clamp(-20.0, 2.0)
        raw = mean + log_std.exp() * torch.randn_like(mean)
        return raw.tanh(), tanh_gaussian_log_prob(mean, log_std, raw)

    with torch.no_grad():
        alpha = log_alpha.exp()
        next_action, next_logp = sample_action(next_obs)
        next_q = torch.minimum(
            target1(next_obs, next_action), target2(next_obs, next_action)
        )
        target = reward + gamma * (~terminated) * (next_q - alpha * next_logp)

    critic_opt.zero_grad(set_to_none=True)
    critic_loss = (
        F.mse_loss(critic1(obs, action), target)
        + F.mse_loss(critic2(obs, action), target)
    )
    critic_loss.backward()
    critic_opt.step()
    critic_opt.zero_grad(set_to_none=True)

    critic_flags = {
        p: p.requires_grad
        for critic in (critic1, critic2)
        for p in critic.parameters()
    }
    actor_opt.zero_grad(set_to_none=True)
    try:
        for p in critic_flags:
            p.requires_grad_(False)
        current_action, logp = sample_action(obs)
        current_q = torch.minimum(
            critic1(obs, current_action), critic2(obs, current_action)
        )
        actor_loss = (alpha * logp - current_q).mean()
        actor_loss.backward()
        actor_opt.step()
    finally:
        for p, requires_grad in critic_flags.items():
            p.requires_grad_(requires_grad)

    alpha_opt.zero_grad(set_to_none=True)
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_loss.backward()
    alpha_opt.step()

    with torch.no_grad():
        for critic, target_net in ((critic1, target1), (critic2, target2)):
            for p, target_p in zip(critic.parameters(), target_net.parameters()):
                target_p.lerp_(p, tau)

    return {
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "alpha_loss": alpha_loss.detach(),
    }
