import math
import torch
import torch.nn.functional as F


def tanh_gaussian_log_prob(mean, log_std, raw_action):
    inv_std = torch.exp(-log_std)
    z = (raw_action - mean) * inv_std
    normal_logp = -0.5 * (z * z + math.log(2.0 * math.pi)) - log_std
    squash_corr = 2.0 * (math.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
    return (normal_logp - squash_corr).sum(dim=-1, keepdim=True)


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

    detached_alpha = log_alpha.detach().exp()

    # 1. Sample next raw action first and compute detached Bellman target
    with torch.no_grad():
        next_mean, next_log_std = actor(next_obs)
        next_log_std = torch.clamp(next_log_std, -20.0, 2.0)
        next_raw_action = next_mean + torch.exp(next_log_std) * torch.randn_like(next_mean)
        next_action = torch.tanh(next_raw_action)
        next_logp = tanh_gaussian_log_prob(next_mean, next_log_std, next_raw_action)

        q1_target = target1(next_obs, next_action)
        q2_target = target2(next_obs, next_action)
        min_q_target = torch.minimum(q1_target, q2_target)
        not_done = (~terminated).to(reward.dtype)
        target_q = reward + gamma * not_done * (min_q_target - detached_alpha * next_logp)

    # 2. Critic update (sum of both critics' MSEs)
    q1 = critic1(obs, action)
    q2 = critic2(obs, action)
    critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)

    critic_opt.zero_grad()
    critic_loss.backward()
    critic_opt.step()

    # 3. Actor update with updated critics and strict critic parameter gradient isolation
    curr_mean, curr_log_std = actor(obs)
    curr_log_std = torch.clamp(curr_log_std, -20.0, 2.0)
    curr_raw_action = curr_mean + torch.exp(curr_log_std) * torch.randn_like(curr_mean)
    curr_action = torch.tanh(curr_raw_action)
    logp = tanh_gaussian_log_prob(curr_mean, curr_log_std, curr_raw_action)

    saved_req = []
    for p in critic1.parameters():
        saved_req.append((p, p.requires_grad))
        p.requires_grad_(False)
    for p in critic2.parameters():
        saved_req.append((p, p.requires_grad))
        p.requires_grad_(False)

    try:
        q1_pi = critic1(obs, curr_action)
        q2_pi = critic2(obs, curr_action)
        min_q_pi = torch.minimum(q1_pi, q2_pi)
        actor_loss = (detached_alpha * logp - min_q_pi).mean()

        actor_opt.zero_grad()
        actor_loss.backward()
        actor_opt.step()
    finally:
        for p, req in saved_req:
            p.requires_grad_(req)

    # 4. Temperature (log_alpha) update
    alpha_loss = -(log_alpha * (logp + target_entropy).detach()).mean()
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()

    # 5. Polyak target network update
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
