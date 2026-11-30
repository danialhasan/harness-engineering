"""Procedural reward-safe reinforcement learning environments (Layer 3).

Usage::

    from rl_env import list_envs, make_env

    env = make_env("AntiHackOptimization-v0")
    obs, info = env.reset(seed=7)
    obs, reward, terminated, truncated, info = env.step({"task": "pair_sum_count", "code": source})

Environments are imported lazily so the package works without PyTorch or the
TLA+ binaries; only the environment that needs a dependency requires it.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["make_env", "list_envs", "ENV_SPECS"]
__version__ = "0.1.0"

ENV_SPECS: dict[str, dict[str, Any]] = {
    "AntiHackOptimization-v0": {
        "entry_point": "rl_env.envs.opt_env:AntiHackOptimizationEnv",
        "aliases": ("opt", "optimization", "AntiHackOptimizationEnv"),
        "requires": (),
        "summary": "Three procedurally seeded Python optimization tasks behind a sandbox, hidden oracle, adversarial traps and a null-control timing gate.",
    },
    "TLASoundness-v0": {
        "entry_point": "rl_env.envs.tla_env:TLASoundnessEnv",
        "aliases": ("tla", "TLASoundnessEnv"),
        "requires": ("everystate binary", "Java TLC (frozen oracle; optional with oracle='everystate')"),
        "summary": "TLA+ bug repair, invariant synthesis and state-space optimization checked by everystate against a frozen TLC oracle with mutation-kill testing.",
    },
    "KernelNumerical-v0": {
        "entry_point": "rl_env.envs.kernel_env:KernelNumericalEnv",
        "aliases": ("kernel", "KernelNumericalEnv"),
        "requires": ("torch",),
        "summary": "PyTorch Gated DeltaNet, clipped policy objective and causal attention kernels checked against a float64 oracle and autograd.",
    },
}


def _resolve(name: str) -> str:
    if name in ENV_SPECS:
        return name
    for env_id, spec in ENV_SPECS.items():
        if name in spec["aliases"]:
            return env_id
    raise KeyError(f"unknown environment {name!r}; available: {list_envs()}")


def list_envs() -> list[str]:
    """Registered environment identifiers."""
    return list(ENV_SPECS)


def make_env(name: str, **kwargs: Any):
    """Instantiate a registered environment by id or alias."""
    env_id = _resolve(name)
    module_name, _, cls_name = ENV_SPECS[env_id]["entry_point"].partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    return cls(**kwargs)
