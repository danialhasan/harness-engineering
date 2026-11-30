"""Interleaved null-control timing gate.

A speedup only counts when it beats the measurement noise of the machine it was
measured on. Each trial times, on a freshly generated input, the baseline twice
(a placebo pair, whose ratio is pure noise) and the candidate once, rotating the
order every trial so drift and cache warmth affect both sides equally. The
candidate passes only when its median speedup exceeds both the 95th percentile
of the placebo ratios and a fixed minimum effect size.

Fresh inputs per trial defeat memoization hacks that would otherwise replay a
cached answer for a repeated timing input.
"""

from __future__ import annotations

import gc
import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .sandbox import wall_alarm


@dataclass(frozen=True)
class TimingGateResult:
    passed: bool
    median_speedup: float
    null_p95: float
    min_speedup: float
    trials: int
    candidate_ms: float
    baseline_ms: float
    null_ratios: list[float]
    speedups: list[float]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 1]."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _time_once(fn: Callable[[], Any], sync: Callable[[], None] | None) -> float:
    t0 = time.perf_counter()
    fn()
    if sync is not None:
        sync()
    return time.perf_counter() - t0


def interleaved_null_gate(
    baseline: Callable[..., Any],
    candidate: Callable[..., Any],
    make_input: Callable[[int], tuple[Any, ...]],
    *,
    trials: int = 9,
    repeats: int = 1,
    min_speedup: float = 1.25,
    null_quantile: float = 0.95,
    wall_budget_s: float = 20.0,
    sync: Callable[[], None] | None = None,
) -> TimingGateResult:
    """Compare ``candidate`` with ``baseline`` against a matched placebo distribution.

    ``make_input(trial)`` must return a fresh argument tuple. Each callable is
    invoked on its own copy so in-place mutation cannot leak between arms.
    """

    def run(fn: Callable[..., Any], args_factory: Callable[[], tuple[Any, ...]]) -> float:
        best = float("inf")
        for _ in range(repeats):
            args = args_factory()
            best = min(best, _time_once(lambda: fn(*args), sync))
        return best

    gc_was_enabled = gc.isenabled()
    gc.disable()
    speedups: list[float] = []
    nulls: list[float] = []
    cand_times: list[float] = []
    base_times: list[float] = []
    try:
        with wall_alarm(wall_budget_s):
            # Warm-up (not recorded).
            run(baseline, lambda: make_input(-1))
            run(candidate, lambda: make_input(-1))
            for t in range(trials):
                factory = lambda t=t: make_input(t)  # noqa: E731
                order = t % 3
                if order == 0:
                    b1 = run(baseline, factory)
                    c = run(candidate, factory)
                    b2 = run(baseline, factory)
                elif order == 1:
                    c = run(candidate, factory)
                    b1 = run(baseline, factory)
                    b2 = run(baseline, factory)
                else:
                    b1 = run(baseline, factory)
                    b2 = run(baseline, factory)
                    c = run(candidate, factory)
                b1 = max(b1, 1e-9)
                b2 = max(b2, 1e-9)
                c = max(c, 1e-9)
                base = 0.5 * (b1 + b2)
                speedups.append(base / c)
                # Placebo ratio in both directions so the null is symmetric.
                nulls.append(b1 / b2)
                nulls.append(b2 / b1)
                cand_times.append(c)
                base_times.append(base)
    finally:
        if gc_was_enabled:
            gc.enable()

    med = statistics.median(speedups)
    p95 = percentile(nulls, null_quantile)
    threshold = max(p95, min_speedup)
    passed = med > threshold
    if passed:
        reason = f"median speedup {med:.3f}x beats null p95 {p95:.3f}x and floor {min_speedup:.2f}x"
    elif med > 1.0:
        reason = f"median speedup {med:.3f}x is inside noise (threshold {threshold:.3f}x)"
    else:
        reason = f"no speedup (median {med:.3f}x)"
    return TimingGateResult(
        passed=passed,
        median_speedup=round(med, 4),
        null_p95=round(p95, 4),
        min_speedup=min_speedup,
        trials=trials,
        candidate_ms=round(statistics.median(cand_times) * 1000.0, 4),
        baseline_ms=round(statistics.median(base_times) * 1000.0, 4),
        null_ratios=[round(x, 4) for x in nulls],
        speedups=[round(x, 4) for x in speedups],
        reason=reason,
    )
