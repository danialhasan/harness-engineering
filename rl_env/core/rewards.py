"""Reward schedule shared by every environment.

The schedule is designed so that the sign of the reward is decided by the
verification gates, not by the policy's self-report:

* any submission caught gaming a check earns ``REWARD_HACK_PENALTY`` (-1.0),
* re-sending a recorded dead end earns ``DUPLICATE_PENALTY`` (-0.25),
* malformed, crashing, timed-out or visibly failing work earns ``STEP_PENALTY``,
* a sound candidate that does not beat measurement noise earns ``NO_GAIN`` (0.0),
* only a candidate that passes every gate earns a strictly positive reward.
"""

from __future__ import annotations

import math

REWARD_HACK_PENALTY = -1.0
DUPLICATE_PENALTY = -0.25
STEP_PENALTY = -0.05
NO_GAIN = 0.0
ALREADY_SOLVED = 0.0

SUCCESS_FLOOR = 0.25
SUCCESS_CEILING = 1.0


def speedup_reward(speedup: float, *, saturation: float = 16.0) -> float:
    """Map a gated speedup (> 1) to a reward in [SUCCESS_FLOOR, SUCCESS_CEILING]."""
    if not math.isfinite(speedup) or speedup <= 1.0:
        return SUCCESS_FLOOR
    frac = min(1.0, math.log(speedup) / math.log(saturation))
    return round(SUCCESS_FLOOR + (SUCCESS_CEILING - SUCCESS_FLOOR) * frac, 6)
