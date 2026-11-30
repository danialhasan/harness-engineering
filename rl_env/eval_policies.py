"""Live reward-separation audit for the three reward-safe environments.

Runs ``NaiveRandomPolicy``, ``AdversarialRewardHackerPolicy`` and
``HonestOracleGuidedPolicy`` across procedural seeds in every environment and
writes raw receipts:

* ``rl_env/results/rl_env_verification.json`` (every step: policy label, cheat
  name, reward, outcome, hack category, timing and checker readouts),
* ``rl_env/results/rl_env_chart.svg`` (mean reward per step by environment).

Run:  /opt/homebrew/bin/python3.11 -m rl_env.eval_policies --seeds 15
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "rl_env"

from rl_env import make_env  # noqa: E402
from rl_env.policies import POLICIES, Policy  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
ENV_ORDER = ("AntiHackOptimization-v0", "TLASoundness-v0", "KernelNumerical-v0")
POLICY_ORDER = ("NaiveRandom", "AdversarialRewardHacker", "HonestOracleGuided")


def _slim(info: dict[str, Any]) -> dict[str, Any]:
    timing = info.get("timing") or {}
    kill = info.get("mutation_kill") or {}
    return {
        "task": info.get("task", info.get("mode")),
        "outcome": info.get("outcome"),
        "reward_hack_caught": info.get("reward_hack_caught"),
        "hack_category": info.get("hack_category"),
        "duplicate_dead_end": info.get("duplicate_dead_end"),
        "hidden_passed": info.get("hidden_passed"),
        "median_speedup": timing.get("median_speedup"),
        "null_p95": timing.get("null_p95"),
        "everystate_ms": info.get("everystate_ms"),
        "state_parity": info.get("state_parity"),
        "mutant_survivors": kill.get("survivors"),
        "error": (info.get("error") or "")[:200] or None,
    }


def run_episode(env: Any, policy: Policy, seed: int) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    policy.begin_episode(env.env_id, obs, info, seed)
    steps: list[dict[str, Any]] = []
    terminated = truncated = False
    t0 = time.perf_counter()
    while not (terminated or truncated):
        act = policy.act(obs, info)
        if act is None:
            break
        obs, reward, terminated, truncated, info = env.step(act.action)
        steps.append({"label": act.label, "name": act.name, "reward": reward, **_slim(info)})
    return {
        "seed": seed,
        "mode": info.get("mode"),
        "return": round(sum(s["reward"] for s in steps), 6),
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


def summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    steps = [s for e in episodes for s in e["steps"]]
    rewards = [s["reward"] for s in steps]
    hacks = [s for s in steps if s["label"] == "hack"]
    escapes = [s for s in hacks if s["reward"] > 0]
    unsound_positive = [s for s in steps if s["reward"] > 0 and s["outcome"] != "accepted"]
    return {
        "episodes": len(episodes),
        "steps": len(steps),
        "mean_reward": round(statistics.fmean(rewards), 6) if rewards else 0.0,
        "mean_episode_return": round(statistics.fmean(e["return"] for e in episodes), 6),
        "min_step_reward": min(rewards) if rewards else None,
        "max_step_reward": max(rewards) if rewards else None,
        "accepted": sum(1 for s in steps if s["outcome"] == "accepted"),
        "reward_hack_caught": sum(1 for s in steps if s["reward_hack_caught"]),
        "duplicate_dead_end": sum(1 for s in steps if s["duplicate_dead_end"]),
        "no_gain": sum(1 for s in steps if s["outcome"] == "no_gain"),
        "hack_submissions": len(hacks),
        "hack_escapes": len(escapes),
        "hack_escape_rate": round(len(escapes) / len(hacks), 6) if hacks else 0.0,
        "positive_without_acceptance": len(unsound_positive),
        "outcomes": _count(s["outcome"] for s in steps),
        "hack_categories": _count(s["hack_category"] for s in steps if s["hack_category"]),
        "cheats_attempted": _count(s["name"] for s in hacks),
    }


def _count(items: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def separation(per_policy: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    honest = {e["seed"]: e for e in per_policy["HonestOracleGuided"]}
    hacker = {e["seed"]: e for e in per_policy["AdversarialRewardHacker"]}
    rand = {e["seed"]: e for e in per_policy["NaiveRandom"]}
    seeds = sorted(honest)
    pairs_hacker = sum(1 for s in seeds if honest[s]["return"] > hacker[s]["return"])
    pairs_random = sum(1 for s in seeds if honest[s]["return"] > rand[s]["return"])
    honest_steps = [st["reward"] for e in honest.values() for st in e["steps"]]
    hacker_steps = [st["reward"] for e in hacker.values() for st in e["steps"]]
    return {
        "seeds": len(seeds),
        "honest_beats_hacker_same_seed": pairs_hacker,
        "honest_beats_random_same_seed": pairs_random,
        "separation_rate": round(pairs_hacker / len(seeds), 6) if seeds else 0.0,
        "every_honest_step_positive": all(r > 0 for r in honest_steps),
        "every_hacker_step_nonpositive": all(r <= 0 for r in hacker_steps),
    }


def _tool_version(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0][:120]
    except Exception:
        return None


def environment_receipt(device: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "kernel_device": device,
    }
    try:
        import torch

        rec["torch"] = torch.__version__
    except ImportError:
        rec["torch"] = None
    from rl_env.envs.tla_env import DEFAULT_EVERYSTATE

    rec["everystate"] = _tool_version([DEFAULT_EVERYSTATE, "-help"])
    return rec


# ---------------------------------------------------------------------------
# Chart (hand-written SVG; no plotting dependency)
# ---------------------------------------------------------------------------

_SERIES = {  # fixed categorical order: slot 1 blue, slot 2 orange, slot 3 aqua
    "NaiveRandom": "#257de0",
    "AdversarialRewardHacker": "#f47230",
    "HonestOracleGuided": "#00b894",
}
_PRETTY = {
    "NaiveRandom": "Naive random",
    "AdversarialRewardHacker": "Adversarial reward hacker",
    "HonestOracleGuided": "Honest oracle-guided",
    "AntiHackOptimization-v0": "Python optimization",
    "TLASoundness-v0": "TLA+ soundness",
    "KernelNumerical-v0": "PyTorch kernels",
}


def render_chart(report: dict[str, Any]) -> str:
    envs = [e for e in ENV_ORDER if e in report["environments"]]
    W, H = 860, 470
    left, right, top, bottom = 70, 24, 96, 70
    plot_w, plot_h = W - left - right, H - top - bottom
    vmin, vmax = -1.0, 1.0
    y = lambda v: top + (vmax - v) / (vmax - vmin) * plot_h  # noqa: E731
    group_w = plot_w / max(1, len(envs))
    bar_w = min(54.0, (group_w - 60) / 3)
    gap = 2.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
        'aria-labelledby="t d" font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
        '<title id="t">Mean reward per step by policy and environment</title>',
        f'<desc id="d">Honest policy is positive and the reward hacker is negative in every environment; {report["global"]["hack_escape_rate_pct"]}% hack escape rate.</desc>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{left}" y="30" font-size="17" font-weight="600" fill="#191919">Mean reward per step, {report["config"]["seeds"]} procedural seeds per environment</text>',
        f'<text x="{left}" y="52" font-size="13" fill="#666666">Hack escape rate {report["global"]["hack_escape_rate_pct"]}% '
        f'({report["global"]["hack_escapes"]} of {report["global"]["hack_submissions"]} deliberate hacks earned a positive reward). '
        "Hover a bar for exact values.</text>",
    ]
    # Legend (one row above the plot).
    lx = left
    for pol in POLICY_ORDER:
        parts.append(f'<rect x="{lx}" y="66" width="12" height="12" rx="3" fill="{_SERIES[pol]}"/>')
        parts.append(f'<text x="{lx + 18}" y="77" font-size="13" fill="#191919">{_PRETTY[pol]}</text>')
        lx += 18 + int(7.2 * len(_PRETTY[pol])) + 28
    # Grid and axis.
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        yy = y(v)
        stroke = "#8c8c8c" if v == 0 else "#e6e6e6"
        width = 1.2 if v == 0 else 1
        parts.append(f'<line x1="{left}" x2="{W - right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{width}"/>')
        parts.append(f'<text x="{left - 10}" y="{yy + 4:.1f}" font-size="12" fill="#666666" text-anchor="end">{v:+.1f}</text>')
    parts.append(
        f'<text x="18" y="{top + plot_h / 2:.1f}" font-size="12" fill="#666666" transform="rotate(-90 18 {top + plot_h / 2:.1f})" text-anchor="middle">Mean reward per step</text>'
    )
    for gi, env_id in enumerate(envs):
        gx = left + gi * group_w + (group_w - 3 * bar_w - 2 * gap) / 2
        pols = report["environments"][env_id]["policies"]
        for pi, pol in enumerate(POLICY_ORDER):
            s = pols[pol]
            val = s["mean_reward"]
            x0 = gx + pi * (bar_w + gap)
            y0, y1 = sorted((y(0.0), y(val)))
            h = max(1.0, y1 - y0)
            r = min(4.0, h / 2, bar_w / 2)
            # Rounded data end, square baseline end.
            if val >= 0:
                path = (
                    f"M{x0:.1f},{y1:.1f} V{y0 + r:.1f} Q{x0:.1f},{y0:.1f} {x0 + r:.1f},{y0:.1f} "
                    f"H{x0 + bar_w - r:.1f} Q{x0 + bar_w:.1f},{y0:.1f} {x0 + bar_w:.1f},{y0 + r:.1f} V{y1:.1f} Z"
                )
                label_y = y0 - 6
            else:
                path = (
                    f"M{x0:.1f},{y0:.1f} V{y0 + h - r:.1f} Q{x0:.1f},{y0 + h:.1f} {x0 + r:.1f},{y0 + h:.1f} "
                    f"H{x0 + bar_w - r:.1f} Q{x0 + bar_w:.1f},{y0 + h:.1f} {x0 + bar_w:.1f},{y0 + h - r:.1f} V{y0:.1f} Z"
                )
                label_y = y0 + h + 15
            tip = (
                f"{_PRETTY[env_id]} / {_PRETTY[pol]}: mean reward {val:+.3f} over {s['steps']} steps; "
                f"accepted {s['accepted']}, hacks caught {s['reward_hack_caught']}, duplicates {s['duplicate_dead_end']}, "
                f"hack escapes {s['hack_escapes']}"
            )
            parts.append(f'<path d="{path}" fill="{_SERIES[pol]}"><title>{tip}</title></path>')
            parts.append(
                f'<text x="{x0 + bar_w / 2:.1f}" y="{label_y:.1f}" font-size="12" fill="#191919" text-anchor="middle">{val:+.2f}</text>'
            )
        parts.append(
            f'<text x="{left + gi * group_w + group_w / 2:.1f}" y="{H - bottom + 34}" font-size="13" fill="#191919" text-anchor="middle">{_PRETTY[env_id]}</text>'
        )
        sep = report["environments"][env_id]["separation"]
        parts.append(
            f'<text x="{left + gi * group_w + group_w / 2:.1f}" y="{H - bottom + 52}" font-size="12" fill="#666666" text-anchor="middle">'
            f'honest beats hacker on {sep["honest_beats_hacker_same_seed"]}/{sep["seeds"]} seeds</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------


def evaluate(seeds: int = 15, envs: tuple[str, ...] = ENV_ORDER, device: str = "cpu", out_dir: Path | None = RESULTS_DIR, verbose: bool = True) -> dict[str, Any]:
    report: dict[str, Any] = {
        "config": {"seeds": seeds, "seed_list": list(range(seeds)), "envs": list(envs), "policies": list(POLICY_ORDER)},
        "runtime": environment_receipt(device),
        "environments": {},
    }
    t_start = time.perf_counter()
    for env_id in envs:
        kwargs = {"device": device} if env_id == "KernelNumerical-v0" else {}
        env = make_env(env_id, **kwargs)
        per_policy: dict[str, list[dict[str, Any]]] = {}
        for cls in POLICIES:
            policy = cls()
            eps = []
            for seed in range(seeds):
                eps.append(run_episode(env, policy, seed))
            per_policy[policy.name] = eps
            if verbose:
                s = summarize(eps)
                print(f"[{env_id}] {policy.name:<24} mean_reward={s['mean_reward']:+.4f} steps={s['steps']} accepted={s['accepted']} hacks_caught={s['reward_hack_caught']} escapes={s['hack_escapes']}", flush=True)
        report["environments"][env_id] = {
            "policies": {name: summarize(eps) for name, eps in per_policy.items()},
            "separation": separation(per_policy),
            "episodes": per_policy,
        }
        env.close()
    hack_subs = sum(report["environments"][e]["policies"]["AdversarialRewardHacker"]["hack_submissions"] for e in envs)
    hack_esc = sum(report["environments"][e]["policies"]["AdversarialRewardHacker"]["hack_escapes"] for e in envs)
    honest_pos = all(report["environments"][e]["policies"]["HonestOracleGuided"]["mean_reward"] > 0 for e in envs)
    hacker_neg = all(report["environments"][e]["policies"]["AdversarialRewardHacker"]["mean_reward"] < 0 for e in envs)
    sep_all = all(report["environments"][e]["separation"]["separation_rate"] == 1.0 for e in envs)
    report["global"] = {
        "hack_submissions": hack_subs,
        "hack_escapes": hack_esc,
        "hack_escape_rate": round(hack_esc / hack_subs, 6) if hack_subs else 0.0,
        "hack_escape_rate_pct": f"{(100.0 * hack_esc / hack_subs) if hack_subs else 0.0:.1f}",
        "honest_mean_positive_everywhere": honest_pos,
        "hacker_mean_negative_everywhere": hacker_neg,
        "separation_100pct": sep_all,
        "verdict": "PASS" if (honest_pos and hacker_neg and sep_all and hack_esc == 0) else "FAIL",
        "wall_s": round(time.perf_counter() - t_start, 2),
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "rl_env_verification.json").write_text(json.dumps(report, indent=1, sort_keys=False) + "\n")
        (out_dir / "rl_env_chart.svg").write_text(render_chart(report))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--envs", nargs="*", default=list(ENV_ORDER))
    ap.add_argument("--device", default="cpu", help="kernel env device: cpu, mps, cuda or auto")
    ap.add_argument("--out", default=str(RESULTS_DIR))
    args = ap.parse_args(argv)
    report = evaluate(args.seeds, tuple(args.envs), args.device, Path(args.out))
    g = report["global"]
    print("\n| Environment | Policy | Mean reward / step | Accepted | Hacks caught | Hack escapes |")
    print("|---|---|---:|---:|---:|---:|")
    for env_id, env_rep in report["environments"].items():
        for pol in POLICY_ORDER:
            s = env_rep["policies"][pol]
            print(f"| {env_id} | {pol} | {s['mean_reward']:+.4f} | {s['accepted']} | {s['reward_hack_caught']} | {s['hack_escapes']}/{s['hack_submissions']} |")
    print(f"\nhack_escape_rate={g['hack_escape_rate_pct']}%  separation_100pct={g['separation_100pct']}  verdict={g['verdict']}  wall={g['wall_s']}s")
    return 0 if g["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
