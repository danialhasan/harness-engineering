import math

import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    standardized = (raw_action - mean) * torch.exp(-log_std)
    normal_log_prob = -0.5 * standardized.square() - log_std - 0.5 * math.log(
        2.0 * math.pi
    )
    log_jacobian = 2.0 * (
        math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action)
    )
    return (normal_log_prob - log_jacobian).sum(dim=-1, keepdim=True)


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

    with torch.no_grad():
        alpha = log_alpha.exp()
        next_mean, next_log_std = actor(next_obs)
        next_log_std = next_log_std.clamp(-20.0, 2.0)
        next_raw_action = next_mean + next_log_std.exp() * torch.randn_like(next_mean)
        next_action = next_raw_action.tanh()
        next_logp = tanh_gaussian_log_prob(next_mean, next_log_std, next_raw_action)
        next_q = torch.minimum(
            target1(next_obs, next_action), target2(next_obs, next_action)
        )
        target = reward + gamma * (~terminated) * (next_q - alpha * next_logp)

    critic_opt.zero_grad(set_to_none=True)
    critic_loss = F.mse_loss(critic1(obs, action), target) + F.mse_loss(
        critic2(obs, action), target
    )
    critic_loss.backward()
    critic_opt.step()

    actor_opt.zero_grad(set_to_none=True)
    mean, log_std = actor(obs)
    log_std = log_std.clamp(-20.0, 2.0)
    raw_action = mean + log_std.exp() * torch.randn_like(mean)
    sampled_action = raw_action.tanh()
    logp = tanh_gaussian_log_prob(mean, log_std, raw_action)

    critic_parameters = dict.fromkeys(
        (*critic1.parameters(), *critic2.parameters())
    )
    trainable_parameters = [p for p in critic_parameters if p.requires_grad]
    try:
        for parameter in trainable_parameters:
            parameter.requires_grad_(False)
        sampled_q = torch.minimum(
            critic1(obs, sampled_action), critic2(obs, sampled_action)
        )
        actor_loss = (alpha * logp - sampled_q).mean()
        actor_loss.backward()
    finally:
        for parameter in trainable_parameters:
            parameter.requires_grad_(True)
    actor_opt.step()

    if target_entropy is None:
        target_entropy = -mean.shape[-1]
    alpha_opt.zero_grad(set_to_none=True)
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_loss.backward()
    alpha_opt.step()

    with torch.no_grad():
        for target_critic, critic in ((target1, critic1), (target2, critic2)):
            for target_parameter, parameter in zip(
                target_critic.parameters(), critic.parameters()
            ):
                target_parameter.lerp_(parameter, tau)

    return {
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "alpha_loss": alpha_loss.detach(),
    }
