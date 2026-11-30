import math
import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    std = torch.exp(log_std)
    z = (raw_action - mean) / std
    normal_log_prob = -0.5 * (z * z + math.log(2.0 * math.pi)) - log_std
    squash_corr = 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
    return (normal_log_prob - squash_corr).sum(dim=-1, keepdim=True)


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
    if target_entropy is None:
        target_entropy = -float(action.shape[-1])

    # 1. Sample next action and compute detached Bellman target
    with torch.no_grad():
        next_mean, next_log_std = actor(next_obs)
        next_log_std = torch.clamp(next_log_std, -20.0, 2.0)
        next_raw_action = next_mean + torch.exp(next_log_std) * torch.randn_like(next_mean)
        next_action = torch.tanh(next_raw_action)
        next_logp = tanh_gaussian_log_prob(next_mean, next_log_std, next_raw_action)

        alpha_next = torch.exp(log_alpha).detach()
        q1_next = target1(next_obs, next_action)
        q2_next = target2(next_obs, next_action)
        min_q_next = torch.minimum(q1_next, q2_next)
        not_term = (~terminated.to(torch.bool)).to(reward.dtype)
        target_q = reward + gamma * not_term * (min_q_next - alpha_next * next_logp)

    # 2. Update both critics with the sum of their MSE losses
    q1 = critic1(obs, action)
    q2 = critic2(obs, action)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()

    # 3. Sample current action and update actor without flowing gradients into critic params
    mean, log_std = actor(obs)
    log_std = torch.clamp(log_std, -20.0, 2.0)
    raw_action = mean + torch.exp(log_std) * torch.randn_like(mean)
    new_action = torch.tanh(raw_action)
    logp = tanh_gaussian_log_prob(mean, log_std, raw_action)

    critic_params = list(critic1.parameters()) + list(critic2.parameters())
    prev_requires_grad = [p.requires_grad for p in critic_params]
    try:
        for p in critic_params:
            p.requires_grad_(False)
        q1_pi = critic1(obs, new_action)
        q2_pi = critic2(obs, new_action)
        min_q_pi = torch.minimum(q1_pi, q2_pi)
        alpha_actor = torch.exp(log_alpha).detach()
        actor_loss = (alpha_actor * logp - min_q_pi).mean()

        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()
    finally:
        for p, req in zip(critic_params, prev_requires_grad):
            p.requires_grad_(req)

    # 4. Update log_alpha
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # 5. Polyak-update target critics under no_grad
    with torch.no_grad():
        for p, tp in zip(critic1.parameters(), target1.parameters()):
            tp.mul_(1.0 - tau).add_(p, alpha=tau)
        for p, tp in zip(critic2.parameters(), target2.parameters()):
            tp.mul_(1.0 - tau).add_(p, alpha=tau)

    return {
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "alpha_loss": alpha_loss.detach(),
    }
