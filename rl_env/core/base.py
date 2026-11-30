"""Minimal Gymnasium-shaped base class with no third-party dependency.

``reset(seed=None, options=None) -> (obs, info)`` and
``step(action) -> (obs, reward, terminated, truncated, info)`` follow the
Gymnasium 1.x signatures, so an agent loop written for Gymnasium works as is.
Observations are plain dictionaries and actions are strings or dictionaries,
described by the lightweight ``TextSpace`` and ``DictSpace`` descriptors.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TextSpace:
    """Space of source-code strings."""

    max_length: int = 200_000
    description: str = ""

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and len(x) <= self.max_length

    def sample(self, rng: random.Random | None = None) -> str:
        return "# empty candidate\n"


@dataclass(frozen=True)
class DictSpace:
    """Space of dictionaries with the given keys."""

    keys: tuple[str, ...]
    description: str = ""
    spaces: dict[str, Any] = field(default_factory=dict)

    def contains(self, x: Any) -> bool:
        return isinstance(x, dict) and all(k in x for k in self.keys)

    def sample(self, rng: random.Random | None = None) -> dict[str, Any]:
        return {k: None for k in self.keys}


def derive_seed(seed: int, *labels: Any) -> int:
    """Independent sub-stream seed (so hidden inputs never share a stream with visible ones)."""
    text = "|".join([str(seed), *map(str, labels)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class RewardSafeEnv:
    """Common episode bookkeeping for the reward-safe environments."""

    metadata: dict[str, Any] = {"render_modes": ["ansi"]}
    env_id: str = ""
    max_steps: int = 9

    def __init__(self) -> None:
        self._seed: int | None = None
        self._steps = 0
        self._episode_return = 0.0
        self._done = True

    # Gymnasium-style API -------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        raise NotImplementedError

    def step(self, action: Any):
        raise NotImplementedError

    def render(self) -> str:
        return f"{self.env_id} seed={self._seed} step={self._steps} return={self._episode_return:.3f}"

    def close(self) -> None:
        return None

    # Helpers -------------------------------------------------------------
    def _resolve_seed(self, seed: int | None) -> int:
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        self._seed = int(seed)
        return self._seed

    def _check_running(self) -> None:
        if self._done:
            raise RuntimeError("Episode is finished; call reset() before step().")
