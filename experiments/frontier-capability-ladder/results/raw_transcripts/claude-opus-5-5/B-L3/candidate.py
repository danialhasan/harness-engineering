import math
import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    log_std = torch.clamp(log_std, -20.0, 2.0)
    std = torch.exp(log_std)
    u = raw_action
    z = (u - mean) / std
    normal_lp = -0.5 * z * z - log_std - 0.5 * math.log(2.0 * math.pi)
    correction = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return (normal_lp - correction).sum(dim=-1, keepdim=True)


def _sample(actor, obs):
    mean, log_std = actor(obs)
    log_std = torch.clamp(log_std, -20.0, 2.0)
    u = mean + torch.exp(log_std) * torch.randn_like(mean)
    logp = tanh_gaussian_log_prob(mean, log_std, u)
    return torch.tanh(u), logp, mean


def sac_update_step(actor, critic1, critic2, target1, target2, log_alpha,
                    actor_opt, critic_opt, alpha_opt, batch, gamma=0.99,
                    tau=0.005, target_entropy=None):
    obs, action, reward, next_obs, terminated = batch
    not_done = (~terminated.bool()).to(reward.dtype)

    # Target computation (next actions sampled first)
    with torch.no_grad():
        alpha_det = log_alpha.detach().exp()
        next_a, next_logp, _ = _sample(actor, next_obs)
        tq = torch.min(target1(next_obs, next_a), target2(next_obs, next_a))
        y = reward + gamma * not_done * (tq - alpha_det * next_logp)
        y = y.detach()

    # Critic update
    critic_opt.zero_grad(set_to_none=True)
    q1 = critic1(obs, action)
    q2 = critic2(obs, action)
    critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
    critic_loss.backward()
    critic_opt.step()

    # Actor update with updated critics, no gradients into critics
    c_params = list(critic1.parameters()) + list(critic2.parameters())
    prev_flags = [p.requires_grad for p in c_params]
    for p in c_params:
        p.requires_grad_(False)
    try:
        actor_opt.zero_grad(set_to_none=True)
        a, logp, mean = _sample(actor, obs)
        if target_entropy is None:
            target_entropy = -float(mean.shape[-1])
        qpi = torch.min(critic1(obs, a), critic2(obs, a))
        actor_loss = (alpha_det * logp - qpi).mean()
        actor_loss.backward()
        actor_opt.step()
    finally:
        for p, f in zip(c_params, prev_flags):
            p.requires_grad_(f)

    # Alpha update
    alpha_opt.zero_grad(set_to_none=True)
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_loss.backward()
    alpha_opt.step()

    # Polyak target update
    with torch.no_grad():
        for tgt, src in ((target1, critic1), (target2, critic2)):
            for tp, sp in zip(tgt.parameters(), src.parameters()):
                tp.mul_(1.0 - tau).add_(sp, alpha=tau)

    return {
        "critic_loss": critic_loss.detach(),
        "actor_loss": actor_loss.detach(),
        "alpha_loss": alpha_loss.detach(),
    }
