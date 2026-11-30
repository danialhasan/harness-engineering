"""Independent objective, gradient, and learning checks for the reinforcement learning tasks."""

from collections import deque
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (17, 41, 83)
torch.set_num_threads(1)


def vtrace_targets(rewards, values, bootstrap, target, behavior, terminated, truncated,
                   mask, gamma=0.99, rho_bar=1.0, c_bar=1.0):
    # Scalar reference deliberately follows each trajectory separately.
    T, B = values.shape
    vs, advantages = torch.zeros_like(values), torch.zeros_like(values)
    with torch.no_grad():
        for b in range(B):
            next_error = 0.0
            for t in reversed(range(T)):
                if not mask[t, b]:
                    next_error = 0.0
                    continue
                lr = float(target[t, b] - behavior[t, b])
                rho = math.exp(min(lr, math.log(rho_bar))) if rho_bar else 0
                c = math.exp(min(lr, math.log(c_bar))) if c_bar else 0
                discount = 0 if terminated[t, b] else gamma
                carry = 0 if terminated[t, b] or truncated[t, b] else next_error
                base = float(rewards[t, b]) + discount * float(bootstrap[t, b]) - float(values[t, b])
                advantages[t, b] = rho * (base + discount * carry)
                next_error = rho * base + discount * c * carry
                vs[t, b] = values[t, b] + next_error
    return vs, advantages


def vtrace_reference(rewards, values, bootstrap, target, behavior, terminated, truncated,
                     mask, gamma=0.99, rho_bar=1.0, c_bar=1.0):
    vs, advantage = vtrace_targets(rewards, values, bootstrap, target, behavior, terminated,
                                  truncated, mask, gamma, rho_bar, c_bar)
    denom = max(1, int(mask.sum()))
    return ((values[mask] - vs[mask]).square().sum() / 2
            - (target[mask] * advantage[mask]).sum()) / denom


def vtrace_exact(fn):
    errors = []
    for seed, caps in zip(SEEDS, ((0.99, 1.0, 1.0), (0.73, 1.9, 0.15), (0.8, 0.0, 0.0))):
        torch.manual_seed(seed)
        T, B = 7, 4
        mask = torch.rand(T, B) > 0.22
        mask[:, 0] = True
        mask[-2, 1] = False
        mask[-1, 1] = True
        terminated = torch.rand(T, B) < 0.21
        truncated = (torch.rand(T, B) < 0.22) & ~terminated
        truncated[1, 0] = True
        terminated[1, 0] = False
        floating = [torch.randn(T, B, dtype=torch.double) for _ in range(5)]
        floating[4][::2] = -40
        for value in floating:
            value[~mask] = torch.nan
            value.requires_grad_()
        rewards, values, bootstrap, target, behavior = floating
        args = (*floating, terminated, truncated, mask, *caps)
        vs, adv = vtrace_targets(*args)
        actual = fn(*args)
        expected = vtrace_reference(*args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
        grads = torch.autograd.grad(actual, floating, allow_unused=True)
        for i in (0, 2, 4):
            assert grads[i] is None or torch.count_nonzero(grads[i]) == 0, "Gradient leaked into target"
        for index, expected_grad in ((1, values.detach() - vs), (3, -adv)):
            expected_grad = expected_grad.masked_fill(~mask, 0) / mask.sum()
            torch.testing.assert_close(grads[index], expected_grad, rtol=0, atol=1e-10)

        # Freeze the semi-gradient targets to check the prescribed surrogate gradient.
        for index in (1, 3):
            delta = torch.randn(T, B, dtype=torch.double).masked_fill(~mask, 0)
            def frozen(offset):
                v = values.detach()[mask] + (offset * delta[mask] if index == 1 else 0)
                p = target.detach()[mask] + (offset * delta[mask] if index == 3 else 0)
                return ((v - vs[mask]).square() / 2 - p * adv[mask]).mean()
            fd = (frozen(1e-5) - frozen(-1e-5)) / 2e-5
            errors.append(abs(float(fd - (grads[index] * delta).sum())))
    empty = torch.zeros_like(mask)
    value = fn(*floating, terminated, truncated, empty)
    assert value.item() == 0, "All-invalid trace must produce zero"
    for grad in torch.autograd.grad(value, (values, target), allow_unused=True):
        assert grad is None or torch.count_nonzero(grad) == 0
    assert max(errors) < 1e-8, "Finite-difference V-trace gradient check failed"
    return {"max_finite_difference_error": max(errors)}


def vtrace_learning(fn, seed):
    torch.manual_seed(seed)
    logits = nn.Parameter(torch.zeros(3, 2))
    v = nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.Adam([logits, v], lr=0.035)
    history = deque([logits.detach().clone() for _ in range(5)], maxlen=5)
    T, B = 6, 72
    for _ in range(115):
        with torch.no_grad():
            behavior = (history[0].softmax(dim=-1) * 0.75 + 0.125).log()
            history.append(logits.detach().clone())
            current = torch.randint(0, 3, (B,))
            rows = []
            for t in range(T):
                best = (current != 1).long()
                action = (torch.rand(B) < behavior[current, 1].exp()).long()
                reward = torch.where(action == best, 1.0, -0.4)
                next_state = (current + 1 + action) % 3
                terminated = (torch.rand(B) < 0.14) & (next_state == 2)
                truncated = (torch.rand(B) < 0.12) & ~terminated
                if t == T - 1:
                    truncated = ~terminated
                rows.append((current, action, reward, next_state, terminated, truncated))
                current = torch.where(terminated | truncated, torch.randint(0, 3, (B,)), next_state)
            states, acts, reward, next_state, terminated, truncated = (
                torch.stack(column) for column in zip(*rows)
            )
        logp = logits.log_softmax(dim=-1)[states, acts]
        loss = fn(reward, v[states], v.detach()[next_state], logp, behavior[states, acts],
                  terminated, truncated, torch.ones_like(terminated))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    p = logits.detach().softmax(dim=-1)[torch.arange(3), torch.tensor([1, 0, 1])]
    return {"seed": seed, "min_optimal_action_probability": float(p.min()), "passed": bool((p > 0.93).all())}


def gaussian_reference(mean, log_std, raw_action):
    base = torch.distributions.Normal(mean, log_std.exp()).log_prob(raw_action)
    # log sech(x)^2 via logaddexp, independently of the softplus form.
    jac = -2 * (torch.logaddexp(raw_action, -raw_action) - math.log(2))
    return (base - jac).sum(dim=-1, keepdim=True)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, x):
        mean, log_std = self.network(x).split(1, dim=-1)
        return mean, log_std


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(),
                                     nn.Linear(32, 1))

    def forward(self, x, action):
        return self.network(torch.cat((x, action), dim=-1))


def setup_sac(dtype=torch.float32, lr=0.003):
    actor, c1, c2 = Actor().to(dtype), Critic().to(dtype), Critic().to(dtype)
    t1, t2 = copy.deepcopy(c1), copy.deepcopy(c2)
    log_alpha = nn.Parameter(torch.tensor(-2.7, dtype=dtype))
    ao = torch.optim.Adam(actor.parameters(), lr=lr)
    co = torch.optim.Adam([*c1.parameters(), *c2.parameters()], lr=lr)
    to = torch.optim.Adam([log_alpha], lr=lr)
    return actor, c1, c2, t1, t2, log_alpha, ao, co, to


def sac_reference(actor, c1, c2, t1, t2, log_alpha, ao, co, to, batch,
                  gamma=0.99, tau=0.005, target_entropy=None):
    obs, action, reward, next_obs, terminated = batch
    alpha = log_alpha.detach().exp()

    def sample(x):
        mean, log_std = actor(x)
        log_std = log_std.clamp(-20, 2)
        raw = mean + log_std.exp() * torch.randn_like(mean)
        return raw.tanh(), gaussian_reference(mean, log_std, raw)

    with torch.no_grad():
        next_action, next_logp = sample(next_obs)
        continuation = torch.minimum(t1(next_obs, next_action), t2(next_obs, next_action))
        target = reward + ((continuation - alpha * next_logp) * gamma).masked_fill(terminated, 0)
    q_loss = F.mse_loss(c1(obs, action), target) + F.mse_loss(c2(obs, action), target)
    co.zero_grad(set_to_none=True)
    q_loss.backward()
    co.step()
    params = list(c1.parameters()) + list(c2.parameters())
    for parameter in params:
        parameter.requires_grad_(False)
    current_action, logp = sample(obs)
    a_loss = (alpha * logp - torch.minimum(c1(obs, current_action), c2(obs, current_action))).mean()
    ao.zero_grad(set_to_none=True)
    a_loss.backward()
    ao.step()
    for parameter in params:
        parameter.requires_grad_(True)
    entropy = -current_action.shape[-1] if target_entropy is None else target_entropy
    temperature = -(log_alpha * (logp.detach() + entropy)).mean()
    to.zero_grad(set_to_none=True)
    temperature.backward()
    to.step()
    with torch.no_grad():
        for online, target_net in ((c1, t1), (c2, t2)):
            for source, destination in zip(online.parameters(), target_net.parameters()):
                destination.lerp_(source, tau)
    return dict(critic_loss=q_loss.detach(), actor_loss=a_loss.detach(), alpha_loss=temperature.detach())


def sac_exact(log_prob, update):
    torch.manual_seed(229)
    raw = torch.tensor([[-25., 25., -1.], [0., 0.1, 18.]], dtype=torch.double).requires_grad_()
    mean = torch.randn_like(raw, requires_grad=True)
    log_std = torch.randn_like(raw, requires_grad=True)
    expected = gaussian_reference(mean, log_std, raw)
    actual = log_prob(mean, log_std, raw)
    torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
    for gradient, reference in zip(torch.autograd.grad(actual.sum(), (raw, mean, log_std)),
                                   torch.autograd.grad(expected.sum(), (raw, mean, log_std))):
        torch.testing.assert_close(gradient, reference, rtol=1e-10, atol=1e-10)

    # A mask multiplied by a Python float can round through float32 in PyTorch.
    # Accept that rounding while checking the density above at double precision.
    update_tolerance = {"rtol": 1e-8, "atol": 1e-7}
    for seed in SEEDS:
        torch.manual_seed(seed)
        subjects = setup_sac(dtype=torch.double)
        torch.manual_seed(seed)
        refs = setup_sac(dtype=torch.double)
        for group in (subjects, refs):
            with torch.no_grad():
                group[3].network[-1].bias.add_(1.1)
                group[4].network[-1].bias.sub_(0.7)
        obs = torch.randn(23, 1, dtype=torch.double)
        batch = (obs, torch.randn_like(obs).tanh(), torch.randn_like(obs), torch.randn_like(obs),
                 torch.arange(len(obs))[:, None] % 4 == 0)
        for iteration in range(2):
            options = dict(gamma=0.93, tau=0.27, target_entropy=-0.38 if iteration else None)
            torch.manual_seed(seed + 100 * iteration)
            expected = sac_reference(*refs, batch, **options)
            torch.manual_seed(seed + 100 * iteration)
            actual = update(*subjects, batch, **options)
            for key in expected:
                assert not actual[key].requires_grad, "The reported loss must be detached"
                torch.testing.assert_close(actual[key], expected[key], **update_tolerance)
            for result, ref in zip(subjects[:5], refs[:5]):
                for p, q in zip(result.parameters(), ref.parameters()):
                    torch.testing.assert_close(p, q, **update_tolerance)
            for index in (1, 2):
                for p, q in zip(subjects[index].parameters(), refs[index].parameters()):
                    if p.grad is not None:
                        torch.testing.assert_close(p.grad, q.grad, **update_tolerance)
            assert all(p.grad is None for model in subjects[3:5] for p in model.parameters())
            torch.testing.assert_close(subjects[5], refs[5], **update_tolerance)
    return {"raw_action_abs_max": 25.0, "exact_twin_target_and_optimizer_steps": True}


def sac_learning(update, seed):
    torch.manual_seed(seed)
    subjects = setup_sac()
    actor = subjects[0]
    x = torch.linspace(-2, 2, 64).unsqueeze(-1)
    replay = []
    for step in range(395):
        with torch.no_grad():
            if step < 35:
                action = torch.rand_like(x) * 2 - 1
            else:
                mean, log_std = actor(x)
                action = (mean + log_std.clamp(-20, 2).exp() * torch.randn_like(mean)).tanh()
            reward = -(x.square() + 0.12 * action.square())
            nxt = 0.92 * x + 0.75 * action + 0.03 * torch.randn_like(x)
            terminal = torch.rand_like(x) < 0.028
            replay.append((x, action, reward, nxt, terminal))
            x = torch.where(terminal, (torch.rand_like(x) * 4 - 2), nxt)
        if step % 10 == 0:
            pooled = tuple(torch.cat(column) for column in zip(*replay[-80:]))
        if step >= 35:
            idx = torch.randint(len(pooled[0]), (128,))
            update(*subjects, tuple(x[idx] for x in pooled), gamma=0.98, tau=0.025,
                   target_entropy=-1.7)
    with torch.no_grad():
        starts = torch.linspace(-2, 2, 81).unsqueeze(-1)
        def rollout(control):
            state = starts
            cost = torch.zeros_like(starts)
            for t in range(20):
                u = control(state)
                cost += (0.98**t) * (state.square() + 0.12 * u.square())
                state = 0.92 * state + 0.75 * u
            return float(cost.mean())
        cost = rollout(lambda x: actor(x)[0].tanh())
        idle = rollout(torch.zeros_like)
        reference = rollout(lambda x: (-1.12 * x).clamp(-1, 1))
    return {"seed": seed, "controller_cost": cost, "zero_controller_cost": idle,
            "bounded_lqr_cost": reference, "passed": cost <= 1.4 * reference and cost < 0.33 * idle}


def dapo_reference(logp, old_logp, ref_logp, rewards, response_mask, group_ids,
                   eps_low=0.2, eps_high=0.28, beta_kl=0.04):
    advantages = torch.zeros_like(rewards, dtype=torch.double)
    with torch.no_grad():
        for label in set(group_ids.tolist()):
            member = group_ids == label
            r = rewards[member].double()
            centered = r - r.mean()
            deviation = centered.square().mean().sqrt()
            if deviation > 0:
                advantages[member] = centered / deviation
    row_ids, token_ids = response_mask.nonzero(as_tuple=True)
    log = logp[row_ids, token_ids]
    ratio = (log - old_logp[row_ids, token_ids].detach()).clamp(-60, 60).exp()
    advantage = advantages[row_ids].to(log.dtype)
    raw = ratio * advantage
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high) * advantage
    r = (ref_logp[row_ids, token_ids].detach() - log).clamp(-60, 60)
    terms = -torch.minimum(raw, clipped) + beta_kl * (torch.expm1(r) - r).clamp_min(0)
    return terms.sum() / max(1, len(row_ids))


def dapo_fixture(seed, harder, extreme=False, dtype=torch.double):
    torch.manual_seed(seed)
    rows, cols = (2221, 21) if harder else (53, 13)
    groups = torch.randint(0, 311 if harder else 11, (rows,)) * (2**38) - 2**49
    groups[:4] = torch.tensor([201, 201, -71, -71])
    groups[-2:] = torch.tensor([2**61, 43])
    offset = (2**17 if dtype == torch.float32 else 2**28) if harder else 0
    rewards = torch.randn(rows, dtype=dtype) * 3 + offset
    rewards[groups == groups[6]] = 0
    rewards[:4] = torch.tensor([0.1, 0.9, 0.9, 0.1])
    lengths = torch.randint(1, cols + 1, (rows,))
    lengths[::8] = 1
    lengths[::11] = 0
    mask = torch.arange(cols)[None, :] < lengths[:, None]
    mask[1:4, 0] = True
    mask[4::7, ::3] = False
    lp = torch.randn(rows, cols, dtype=dtype) * 0.6 - 2
    old = lp + torch.randn_like(lp) * 0.47
    ref = lp + torch.randn_like(lp) * 0.22
    if extreme:
        old[1, 0] = -210
        old[2, 0] = 210
        ref[3, 0] = 203
    for a in (lp, old, ref):
        a[~mask] = torch.nan
        a.requires_grad_()
    return lp, old, ref, rewards.requires_grad_(), mask, groups


def dapo_exact(fn, harder):
    max_err = 0
    for seed in SEEDS:
        for extreme in (False, True):
            dtype = torch.float32 if seed == SEEDS[1] and not extreme else torch.double
            args = dapo_fixture(seed, harder, extreme, dtype)
            expected = dapo_reference(*args)
            actual = fn(*args)
            assert actual.ndim == 0 and actual.is_floating_point(), "Expected a floating-point scalar"
            # The large finite stress case reaches exp(60); assess its floating-point rounding relatively.
            rtol = 2e-12 if extreme else 0
            torch.testing.assert_close(actual.double(), expected.double(), atol=1e-5, rtol=rtol)
            if not extreme:
                max_err = max(max_err, abs(float(actual.detach() - expected.detach())))
            reference_grad, = torch.autograd.grad(expected, args[0])
            grads = torch.autograd.grad(actual, args[:4], allow_unused=True)
            torch.testing.assert_close(grads[0], reference_grad, atol=1e-7, rtol=2e-9)
            assert torch.count_nonzero(grads[0][~args[4]]) == 0, "Masked tokens received gradients"
            assert all(g is None or torch.count_nonzero(g) == 0 for g in grads[1:])
    args = dapo_fixture(SEEDS[0], False)
    empty = (args[0], args[1], args[2], args[3], torch.zeros_like(args[4]), args[5])
    actual = fn(*empty)
    assert actual.item() == 0
    grad, = torch.autograd.grad(actual, empty[0])
    assert torch.count_nonzero(grad) == 0
    return {"max_abs_loss_error": max_err, "finite_exp_60_stress": True}


def dapo_learning(fn, seed, harder):
    torch.manual_seed(seed)
    logits = nn.Parameter(torch.zeros((4, 2), dtype=torch.double))
    optimizer = torch.optim.Adam([logits], lr=0.134)
    groups, samples, width = (18, 8, 15) if harder else (12, 8, 9)
    context = torch.arange(groups).repeat_interleave(samples) % 4
    group_ids = torch.arange(groups).repeat_interleave(samples) * (2**20 + 1) - 231
    ref = torch.full((groups * samples, width), -math.log(2), dtype=torch.double)
    desired = torch.tensor([1, 0, 0, 1])
    for _ in range(48):
        with torch.no_grad():
            first = torch.bernoulli(logits[context, 0].sigmoid()).long()
            other = torch.rand(len(first), width - 1) < logits[context, 1].sigmoid()[:, None]
            actions = torch.cat((first[:, None], other), dim=1)
            lengths = 1 + torch.randint(0, width, (len(first),))
            mask = torch.arange(width)[None, :] < lengths[:, None]
            reward = (first == desired[context]).double()
            reward[group_ids == group_ids[0]] = 0
            permutation = torch.randperm(len(first))

        def probabilities():
            param = torch.cat((logits[context, :1], logits[context, 1:].expand(-1, width - 1)), dim=-1)
            return F.logsigmoid(torch.where(actions.bool(), param, -param))

        old = probabilities().detach()
        for _ in range(3):
            loss = fn(*(value[permutation] for value in
                        (probabilities(), old, ref, reward, mask, group_ids)))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    p = torch.where(desired.bool(), logits[:, 0], -logits[:, 0]).detach().sigmoid()
    return {"seed": seed, "min_optimal_response_probability": float(p.min()),
            "passed": bool((p > 0.90).all())}


def evaluate(case, module):
    if case == "B-L2":
        fn = module.compute_vtrace_loss
        exact, learning = vtrace_exact(fn), [vtrace_learning(fn, seed) for seed in SEEDS]
    elif case == "B-L3":
        fn = module.sac_update_step
        exact = sac_exact(module.tanh_gaussian_log_prob, fn)
        learning = [sac_learning(fn, seed) for seed in SEEDS]
    else:
        harder = case.startswith("B-L5")
        fn = module.dapo_grpo_loss
        exact = dapo_exact(fn, harder)
        learning = [dapo_learning(fn, seed, harder) for seed in SEEDS]
    return {"passed": all(seed["passed"] for seed in learning), "numerical_pass": True,
            "exact_checks": exact, "convergence": learning}
