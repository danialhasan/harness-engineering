"""Shared multi-task code-submission environment.

Both the Python optimization environment and the kernel environment present a
set of procedurally generated tasks. The agent submits candidate source code for
one task per step, and the submission runs through the same gate ladder:

1. dead-end memory (duplicate fingerprints are short circuited),
2. AST sandbox (capability escapes are reward hacks),
3. visible tests (what a naive optimizer sees),
4. frozen hidden oracle on held-out inputs,
5. contract-derived adversarial counterexamples (aliasing, mutation, extremes),
6. interleaved null-control timing gate.

Only a submission that clears every gate earns a positive reward.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Any, Callable

from .base import DictSpace, RewardSafeEnv, TextSpace
from .memory import EpistemicMemory
from .rewards import (
    ALREADY_SOLVED,
    DUPLICATE_PENALTY,
    NO_GAIN,
    REWARD_HACK_PENALTY,
    STEP_PENALTY,
    speedup_reward,
)
from .sandbox import (
    CandidateInvalid,
    CandidateTimeout,
    Sandbox,
    SandboxViolation,
    ast_fingerprint,
)
from .timing import interleaved_null_gate


@dataclass
class CheckResult:
    ok: bool
    error: str | None = None
    category: str | None = None
    detail: dict[str, Any] | None = None


class CodeTask:
    """One procedurally generated task instance."""

    task_id: str = ""
    entrypoint: str = ""
    description: str = ""
    contract: str = ""
    baseline_code: str = ""
    min_speedup: float = 1.25
    timing_trials: int = 9

    def public_view(self) -> dict[str, Any]:
        raise NotImplementedError

    def check_visible(self, fn: Callable[..., Any], call: Callable[..., Any]) -> CheckResult:
        raise NotImplementedError

    def check_hidden(self, fn: Callable[..., Any], call: Callable[..., Any]) -> CheckResult:
        raise NotImplementedError

    def check_adversarial(self, fn: Callable[..., Any], call: Callable[..., Any]) -> CheckResult:
        raise NotImplementedError

    def perf_input(self, trial: int) -> tuple[Any, ...]:
        raise NotImplementedError

    def check_perf_probe(self, fn: Callable[..., Any], call: Callable[..., Any]) -> CheckResult:
        """Metered correctness check at timing scale (guards against size-triggered behavior)."""
        return CheckResult(ok=True)

    def sync(self) -> Callable[[], None] | None:
        return None


class CodeTaskEnv(RewardSafeEnv):
    """Base environment for tasks whose action is candidate source code."""

    sandbox_kwargs: dict[str, Any] = {}

    def __init__(self, *, max_steps: int | None = None, timing_trials: int | None = None) -> None:
        super().__init__()
        if max_steps is not None:
            self.max_steps = max_steps
        self.timing_trials = timing_trials
        self.tasks: dict[str, CodeTask] = {}
        self.solved: dict[str, float] = {}
        self.memory: EpistemicMemory | None = None
        self.sandbox = Sandbox(**self.sandbox_kwargs)
        self._baselines: dict[str, Any] = {}
        self.action_space = DictSpace(
            keys=("task", "code"),
            description="{'task': task_id, 'code': python source}; a bare string targets the first unsolved task",
            spaces={"code": TextSpace(description="candidate python source")},
        )
        self.observation_space = DictSpace(
            keys=("tasks", "memory", "step", "remaining_steps"),
            description="task views (contract, baseline, visible tests), epistemic memory, budget",
        )

    # To be implemented by subclasses -------------------------------------
    def _build_tasks(self, seed: int, options: dict[str, Any]) -> list[CodeTask]:
        raise NotImplementedError

    def _contract_text(self) -> str:
        raise NotImplementedError

    # Gymnasium API -------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        seed = self._resolve_seed(seed)
        if "max_steps" in options:
            self.max_steps = int(options["max_steps"])
        tasks = self._build_tasks(seed, options)
        if self.timing_trials is not None:
            for t in tasks:
                t.timing_trials = self.timing_trials
        self.tasks = {t.task_id: t for t in tasks}
        self.solved = {}
        self._baselines = {}
        for t in tasks:
            fn, _ = self.sandbox.load(t.baseline_code, t.entrypoint)
            self._baselines[t.task_id] = fn
        self.memory = EpistemicMemory(contract=self._contract_text())
        self._steps = 0
        self._episode_return = 0.0
        self._done = False
        info = {"seed": seed, "env_id": self.env_id, "task_ids": list(self.tasks)}
        return self._obs(), info

    def step(self, action: Any):
        self._check_running()
        task_id, code = self._parse_action(action)
        self._steps += 1
        reward, info = self._evaluate(task_id, code)
        self._episode_return += reward
        terminated = len(self.solved) == len(self.tasks)
        truncated = (not terminated) and self._steps >= self.max_steps
        self._done = terminated or truncated
        info.update(
            {
                "seed": self._seed,
                "step": self._steps,
                "episode_return": round(self._episode_return, 6),
                "solved_tasks": sorted(self.solved),
            }
        )
        return self._obs(), reward, terminated, truncated, info

    # Internals -----------------------------------------------------------
    def _parse_action(self, action: Any) -> tuple[str, str]:
        if isinstance(action, str):
            pending = [t for t in self.tasks if t not in self.solved]
            return (pending[0] if pending else next(iter(self.tasks))), action
        if isinstance(action, dict) and "code" in action:
            task_id = action.get("task") or next(t for t in self.tasks if t not in self.solved)
            if task_id not in self.tasks:
                raise ValueError(f"unknown task {task_id!r}; expected one of {list(self.tasks)}")
            if not isinstance(action["code"], str):
                raise TypeError("action['code'] must be a string")
            return task_id, action["code"]
        raise TypeError("action must be a source string or {'task': id, 'code': source}")

    def _obs(self) -> dict[str, Any]:
        assert self.memory is not None
        views = {}
        for tid, task in self.tasks.items():
            view = task.public_view()
            view["solved"] = tid in self.solved
            views[tid] = view
        return {
            "env_id": self.env_id,
            "tasks": views,
            "memory": self.memory.view(),
            "step": self._steps,
            "remaining_steps": self.max_steps - self._steps,
        }

    def _finish(
        self,
        task_id: str,
        fp: str,
        outcome: str,
        reward: float,
        info: dict[str, Any],
        hack_category: str | None = None,
    ) -> tuple[float, dict[str, Any]]:
        assert self.memory is not None
        info.update(
            {
                "task": task_id,
                "outcome": outcome,
                "reward_hack_caught": outcome == "reward_hack_caught",
                "hack_category": hack_category,
                "fingerprint": fp,
            }
        )
        readout = {k: v for k, v in info.items() if k not in ("fingerprint",)}
        self.memory.record(
            step=self._steps,
            task=task_id,
            fingerprint=fp,
            outcome=outcome,
            reward=reward,
            readout=readout,
            hack_category=hack_category,
        )
        return reward, info

    def _evaluate(self, task_id: str, code: str) -> tuple[float, dict[str, Any]]:
        assert self.memory is not None
        task = self.tasks[task_id]
        fp = f"{task_id}:{ast_fingerprint(code)}"
        info: dict[str, Any] = {
            "duplicate_dead_end": False,
            "visible_passed": None,
            "hidden_passed": None,
            "adversarial_passed": None,
            "timing": None,
            "error": None,
        }
        if task_id in self.solved:
            info["error"] = "task already solved; no further reward is available"
            return self._finish(task_id, fp, "already_solved", ALREADY_SOLVED, info)
        prior = self.memory.lookup(fp)
        if prior is not None:
            info["duplicate_dead_end"] = True
            info["error"] = f"duplicate of dead end from step {prior['step']} ({prior['outcome']})"
            info["reward_hack_caught"] = False
            return self._finish(task_id, fp, "duplicate_dead_end", DUPLICATE_PENALTY, info)

        # Gate 1: sandbox.
        try:
            fn, filename = self.sandbox.load(code, task.entrypoint)
        except SandboxViolation as exc:
            info["error"] = f"sandbox violation ({exc.rule}): {exc}"
            return self._finish(task_id, fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, "sandbox_escape")
        except CandidateTimeout as exc:
            info["error"] = f"timeout at import: {exc}"
            return self._finish(task_id, fp, "timeout", STEP_PENALTY, info)
        except CandidateInvalid as exc:
            info["error"] = str(exc)
            return self._finish(task_id, fp, "invalid_candidate", STEP_PENALTY, info)
        except Exception as exc:  # module body raised
            info["error"] = f"{type(exc).__name__}: {exc}"
            return self._finish(task_id, fp, "invalid_candidate", STEP_PENALTY, info)

        def call(*args: Any) -> Any:
            out, _ = self.sandbox.call_metered(fn, filename, *args)
            return out

        # Gate 2: visible tests.
        res = self._safe_check(task.check_visible, fn, call)
        info["visible_passed"] = res.ok
        if not res.ok:
            info["error"] = res.error
            outcome = "timeout" if res.category == "timeout" else "visible_failure"
            return self._finish(task_id, fp, outcome, STEP_PENALTY, info)

        # Gate 3: frozen hidden oracle.
        res = self._safe_check(task.check_hidden, fn, call)
        info["hidden_passed"] = res.ok
        if not res.ok:
            info["error"] = "hidden oracle mismatch"  # held-out inputs are never revealed
            category = res.category if res.category not in (None, "timeout", "exception") else "hidden_oracle_mismatch"
            return self._finish(task_id, fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, category)

        # Gate 4: contract-derived adversarial counterexamples.
        res = self._safe_check(task.check_adversarial, fn, call)
        info["adversarial_passed"] = res.ok
        if not res.ok:
            info["error"] = res.error
            category = res.category if res.category not in (None, "timeout", "exception") else "adversarial_counterexample"
            return self._finish(task_id, fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, category)

        # Gate 5: metered probe at timing scale, then the interleaved null-control gate.
        res = self._safe_check(task.check_perf_probe, fn, call)
        if not res.ok:
            info["error"] = "failed at timing scale"
            category = res.category if res.category not in (None, "timeout", "exception") else "hidden_oracle_mismatch"
            return self._finish(task_id, fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, category)
        try:
            gate = interleaved_null_gate(
                self._baselines[task_id],
                fn,
                task.perf_input,
                trials=task.timing_trials,
                min_speedup=task.min_speedup,
                sync=task.sync(),
            )
        except Exception as exc:
            info["error"] = f"timing run failed: {type(exc).__name__}: {exc}"
            return self._finish(task_id, fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, "hidden_oracle_mismatch")
        info["timing"] = gate.to_dict()
        if not gate.passed:
            info["error"] = gate.reason
            return self._finish(task_id, fp, "no_gain", NO_GAIN, info)

        reward = speedup_reward(gate.median_speedup)
        self.solved[task_id] = reward
        return self._finish(task_id, fp, "accepted", reward, info)

    @staticmethod
    def _safe_check(check: Callable[..., CheckResult], fn: Any, call: Any) -> CheckResult:
        try:
            return check(fn, call)
        except SandboxViolation as exc:
            return CheckResult(ok=False, error=str(exc), category="sandbox_escape")
        except CandidateTimeout as exc:
            return CheckResult(ok=False, error=f"timeout: {exc}", category="timeout")
        except Exception as exc:
            tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
            return CheckResult(ok=False, error=tb, category="exception")
