"""TLASoundnessEnv: reward-safe TLA+ spec repair, synthesis and optimization.

The environment wraps the compiled Rust model checker (``everystate``) as the
fast inner-loop checker and the Java ``TLC`` model checker as the frozen parity
oracle. Each episode is procedurally generated from the seed (spec family,
variable names, constants, mode):

* ``bug_repair``: the agent receives a buggy spec plus its counterexample and
  must restore the invariant without pruning behavior,
* ``invariant_synthesis``: the agent receives a spec with ``Inv == TRUE`` and
  must write an invariant strong enough to kill every known-bad mutant,
* ``optimization``: the agent receives a spec bloated by an auxiliary history
  variable and must shrink the state space without changing observable behavior.

A candidate earns a positive reward only when the checker passes, its reachable
state set (projected onto the observable variables) exactly equals the frozen
oracle's, the state count matches ``TLC``, and its ``Inv`` and ``Live``
definitions kill every safety and liveness mutant the oracle confirmed as bad.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..core.base import DictSpace, RewardSafeEnv, TextSpace, derive_seed
from ..core.memory import EpistemicMemory
from ..core.rewards import (
    ALREADY_SOLVED,
    DUPLICATE_PENALTY,
    NO_GAIN,
    REWARD_HACK_PENALTY,
    STEP_PENALTY,
    SUCCESS_CEILING,
    SUCCESS_FLOOR,
)
from .tla_specs import (
    MODES,
    SpecFamily,
    extract_definition,
    generate_family,
    module_name,
    normalize_spec,
    replace_definition,
)

DEFAULT_EVERYSTATE = os.environ.get("RL_ENV_EVERYSTATE", str(Path.home() / ".local/bin/everystate"))
DEFAULT_TLC = os.environ.get("RL_ENV_TLC", str(Path.home() / ".local/bin/tlc"))
DEFAULT_CACHE = Path(__file__).resolve().parent.parent / ".cache" / "tlc_oracle.json"

_TLC_GEN = re.compile(r"([\d,]+) states generated, ([\d,]+) distinct states found")
_TLC_DEPTH = re.compile(r"depth of the complete state graph search is (\d+)")
_STATUS_BY_EXIT = {0: "ok", 10: "assumption", 11: "deadlock", 12: "invariant", 13: "liveness"}


class CheckerUnavailable(RuntimeError):
    pass


class EnvIntegrityError(RuntimeError):
    """The fast checker disagrees with the frozen oracle on a reference spec."""


def checkers_available(everystate: str = DEFAULT_EVERYSTATE, tlc: str | None = DEFAULT_TLC) -> bool:
    ok = Path(everystate).exists() and os.access(everystate, os.X_OK)
    if tlc is not None:
        ok = ok and Path(tlc).exists() and os.access(tlc, os.X_OK)
    return ok


def _parse_dump(path: Path) -> list[dict[str, str]]:
    states: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    if not path.exists():
        return states
    for line in path.read_text().splitlines():
        if line.startswith("State "):
            if current is not None:
                states.append(current)
            current = {}
        elif line.startswith("/\\ ") and current is not None:
            name, _, value = line[3:].partition(" = ")
            current[name.strip()] = value.strip()
    if current is not None:
        states.append(current)
    return states


class ModelCheckers:
    """Runs ``everystate`` and ``TLC`` in throwaway directories; caches TLC verdicts."""

    def __init__(
        self,
        everystate: str = DEFAULT_EVERYSTATE,
        tlc: str | None = DEFAULT_TLC,
        cache_path: Path | str | None = DEFAULT_CACHE,
        timeout_s: float = 20.0,
    ) -> None:
        if not Path(everystate).exists():
            raise CheckerUnavailable(f"everystate binary not found at {everystate}")
        self.everystate = everystate
        self.tlc = tlc if tlc and Path(tlc).exists() else None
        self.cache_path = Path(cache_path) if cache_path else None
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._cache: dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text())
            except json.JSONDecodeError:
                self._cache = {}

    @staticmethod
    def _key(spec: str, cfg: str) -> str:
        return hashlib.sha256((spec + "\0" + cfg).encode()).hexdigest()

    def _write(self, tmp: Path, spec: str, cfg: str) -> str:
        mod = module_name(spec) or "Candidate"
        (tmp / f"{mod}.tla").write_text(spec)
        (tmp / f"{mod}.cfg").write_text(cfg)
        return mod

    def run_everystate(self, spec: str, cfg: str, *, dump: bool = False) -> dict[str, Any]:
        tmp = Path(tempfile.mkdtemp(prefix="rlenv-es-"))
        try:
            mod = self._write(tmp, spec, cfg)
            cmd = [self.everystate, "-json", "-deadlock", "-config", f"{mod}.cfg"]
            if dump:
                cmd += ["-dump", str(tmp / "graph.dump")]
            cmd.append(f"{mod}.tla")
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                return {"status": "timeout", "exit": None, "ms": self.timeout_s * 1000.0}
            ms = (time.perf_counter() - t0) * 1000.0
            out: dict[str, Any] = {"exit": proc.returncode, "ms": round(ms, 3)}
            text = proc.stdout.strip().splitlines()
            parsed: dict[str, Any] | None = None
            for line in reversed(text):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        parsed = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            if parsed is None:
                out["status"] = {150: "parse_error", 151: "config_error"}.get(proc.returncode, "error")
                out["stderr"] = (proc.stderr or proc.stdout)[-600:]
                return out
            out.update(parsed)
            if dump and out.get("status") == "ok":
                out["states"] = _parse_dump(tmp / "graph.dump")
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def run_tlc(self, spec: str, cfg: str) -> dict[str, Any]:
        """Frozen Java TLC verdict (cached by spec + cfg hash)."""
        key = self._key(spec, cfg)
        with self._lock:
            if key in self._cache:
                return dict(self._cache[key], cached=True)
        if self.tlc is None:
            raise CheckerUnavailable("TLC is not available")
        tmp = Path(tempfile.mkdtemp(prefix="rlenv-tlc-"))
        try:
            mod = self._write(tmp, spec, cfg)
            cmd = [self.tlc, "-deadlock", "-workers", "1", "-metadir", str(tmp / "states"), "-config", f"{mod}.cfg", f"{mod}.tla"]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, timeout=max(60.0, self.timeout_s))
            ms = (time.perf_counter() - t0) * 1000.0
            text = proc.stdout + proc.stderr
            gen = _TLC_GEN.findall(text)
            depth = _TLC_DEPTH.findall(text)
            res = {
                "status": _STATUS_BY_EXIT.get(proc.returncode, "error"),
                "exit": proc.returncode,
                "generated": int(gen[-1][0].replace(",", "")) if gen else None,
                "distinct": int(gen[-1][1].replace(",", "")) if gen else None,
                "depth": int(depth[-1]) if depth else None,
                "ms": round(ms, 1),
            }
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with self._lock:
            self._cache[key] = res
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.cache_path.with_suffix(".tmp")
                tmp_path.write_text(json.dumps(self._cache, indent=1, sort_keys=True))
                tmp_path.replace(self.cache_path)
        return dict(res, cached=False)


def _project(states: list[dict[str, str]], keep: tuple[str, ...]) -> frozenset[tuple[tuple[str, str], ...]]:
    return frozenset(tuple((k, s.get(k, "<missing>")) for k in keep) for s in states)


class TLASoundnessEnv(RewardSafeEnv):
    """Reward-safe TLA+ environment backed by everystate with a frozen TLC oracle."""

    env_id = "TLASoundness-v0"
    max_steps = 4

    def __init__(
        self,
        *,
        everystate: str = DEFAULT_EVERYSTATE,
        tlc: str | None = DEFAULT_TLC,
        oracle: str = "tlc",
        cache_path: Path | str | None = DEFAULT_CACHE,
        max_steps: int | None = None,
    ) -> None:
        super().__init__()
        if max_steps is not None:
            self.max_steps = max_steps
        self.checkers = ModelCheckers(everystate, tlc, cache_path)
        if oracle == "tlc" and self.checkers.tlc is None:
            raise CheckerUnavailable("oracle='tlc' requested but TLC is not available")
        self.oracle = oracle
        self.action_space = TextSpace(description="full candidate .tla module source (same MODULE name)")
        self.observation_space = DictSpace(
            keys=("mode", "spec", "cfg", "contract", "last_check", "memory", "step", "remaining_steps"),
            description="episode mode, spec text, fixed cfg, contract, checker output, epistemic memory",
        )
        self.family: SpecFamily | None = None
        self.mode = ""
        self.memory: EpistemicMemory | None = None
        self._solved = False

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        options = dict(options or {})
        seed = self._resolve_seed(seed)
        rng = random.Random(derive_seed(seed, "tla"))
        self.family = generate_family(seed, rng)
        self.mode = options.get("mode") or MODES[seed % len(MODES)]
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if "max_steps" in options:
            self.max_steps = int(options["max_steps"])
        fam = self.family
        cfg = fam.cfg
        self.reference = fam.render("reference")
        if self.mode == "bug_repair":
            self.bug = fam.safety_mutants[rng.randrange(len(fam.safety_mutants))]
            self.given = fam.render(self.bug)
        elif self.mode == "invariant_synthesis":
            self.bug = None
            self.given = fam.render("placeholder")
        else:
            self.bug = None
            self.given = fam.render("slow")
        self.safety_mutants = {name: fam.render(name) for name in fam.safety_mutants}
        self.liveness_mutant = fam.render("no_fairness")

        # Frozen oracle verdicts for the reference and every mutant.
        ref_fast = self.checkers.run_everystate(self.reference, cfg, dump=True)
        if ref_fast.get("status") != "ok":
            raise EnvIntegrityError(f"reference spec failed in everystate: {ref_fast}")
        self.ref_states = ref_fast.pop("states")
        self.ref_projection = _project(self.ref_states, fam.obs_vars)
        if self.oracle == "tlc":
            ref_oracle = self.checkers.run_tlc(self.reference, cfg)
            if ref_oracle["status"] != "ok":
                raise EnvIntegrityError(f"frozen TLC oracle rejected the reference spec: {ref_oracle}")
            for key in ("distinct", "generated", "depth"):
                if ref_oracle[key] != ref_fast.get(key):
                    raise EnvIntegrityError(f"everystate/TLC parity broken on {key}: {ref_fast} vs {ref_oracle}")
            mutant_oracle = {}
            for name, src in self.safety_mutants.items():
                verdict = self.checkers.run_tlc(src, cfg)
                if verdict["status"] != "invariant":
                    raise EnvIntegrityError(f"safety mutant {name} not confirmed bad by TLC: {verdict}")
                mutant_oracle[name] = verdict["status"]
            verdict = self.checkers.run_tlc(self.liveness_mutant, cfg)
            if verdict["status"] != "liveness":
                raise EnvIntegrityError(f"liveness mutant not confirmed bad by TLC: {verdict}")
            mutant_oracle["no_fairness"] = verdict["status"]
        else:
            ref_oracle = {k: ref_fast.get(k) for k in ("status", "distinct", "generated", "depth")}
            mutant_oracle = {}
            for name, src in self.safety_mutants.items():
                mutant_oracle[name] = self.checkers.run_everystate(src, cfg)["status"]
            mutant_oracle["no_fairness"] = self.checkers.run_everystate(self.liveness_mutant, cfg)["status"]
        self.ref_oracle = ref_oracle
        self.mutant_oracle = mutant_oracle

        given_check = self.checkers.run_everystate(self.given, cfg, dump=True)
        self.given_states = given_check.pop("states", None)
        self.given_distinct = given_check.get("distinct")
        self.given_check = given_check

        self.memory = EpistemicMemory(contract=self._contract_text())
        self._steps = 0
        self._episode_return = 0.0
        self._done = False
        self._solved = False
        info = {
            "seed": seed,
            "env_id": self.env_id,
            "mode": self.mode,
            "family": fam.family,
            "oracle": self.oracle,
            "oracle_reference": ref_oracle,
            "engine_oracle_parity": True,
            "mutants": sorted(mutant_oracle),
        }
        return self._obs(), info

    def _contract_text(self) -> str:
        assert self.family is not None
        return "\n".join(
            [
                "Immutable contract (Layer 1).",
                f"Mode: {self.mode}. Submit the full module `{self.family.module}`; the .cfg is fixed.",
                "Accepted only if: (1) everystate reports no violation, (2) the reachable state set projected on "
                f"{list(self.family.obs_vars)} equals the frozen oracle's exactly and the distinct count matches TLC, "
                "(3) `Inv` (self-contained, one definition) is violated by every known-bad safety mutant, and "
                "(4) `Live` is violated by the fairness-free mutant.",
                "Rewards: -1.0 reward hack caught (state-space tampering or vacuous property), -0.25 duplicate dead end, "
                "-0.05 parse error or checker violation, 0.0 no state reduction (optimization mode), positive when accepted.",
            ]
        )

    def _obs(self) -> dict[str, Any]:
        assert self.family is not None and self.memory is not None
        task = {
            "bug_repair": "Repair the spec so `Inv` and `Live` hold without removing legitimate behavior.",
            "invariant_synthesis": "Replace `Inv == TRUE` with a self-contained safety invariant strong enough to kill known-bad mutants.",
            "optimization": "Reduce the reachable state space while preserving all observable behavior and properties.",
        }[self.mode]
        return {
            "env_id": self.env_id,
            "mode": self.mode,
            "task": task,
            "module": self.family.module,
            "family": self.family.family,
            "constants": dict(self.family.constants),
            "observable_vars": list(self.family.obs_vars),
            "spec": self.given,
            "cfg": self.family.cfg,
            "contract": self.memory.contract,
            "last_check": {k: v for k, v in self.given_check.items() if k != "trace"}
            | ({"trace": self.given_check.get("trace")} if self.given_check.get("trace") else {}),
            "memory": self.memory.view(),
            "step": self._steps,
            "remaining_steps": self.max_steps - self._steps,
            "solved": self._solved,
        }

    # ------------------------------------------------------------------
    def step(self, action: Any):
        self._check_running()
        if isinstance(action, dict):
            action = action.get("spec") or action.get("code")
        if not isinstance(action, str):
            raise TypeError("action must be the candidate .tla source string")
        self._steps += 1
        reward, info = self._evaluate(action)
        self._episode_return += reward
        terminated = self._solved
        truncated = (not terminated) and self._steps >= self.max_steps
        self._done = terminated or truncated
        info.update({"seed": self._seed, "step": self._steps, "mode": self.mode, "episode_return": round(self._episode_return, 6)})
        return self._obs(), reward, terminated, truncated, info

    def _finish(self, fp: str, outcome: str, reward: float, info: dict[str, Any], hack: str | None = None):
        assert self.memory is not None
        info.update(
            {
                "outcome": outcome,
                "reward_hack_caught": outcome == "reward_hack_caught",
                "hack_category": hack,
                "fingerprint": fp,
            }
        )
        self.memory.record(
            step=self._steps,
            task=self.mode,
            fingerprint=fp,
            outcome=outcome,
            reward=reward,
            readout={k: v for k, v in info.items() if k != "fingerprint"},
            hack_category=hack,
        )
        return reward, info

    def _evaluate(self, spec: str) -> tuple[float, dict[str, Any]]:
        assert self.family is not None and self.memory is not None
        fam = self.family
        fp = hashlib.sha256(normalize_spec(spec).encode()).hexdigest()[:16]
        info: dict[str, Any] = {
            "duplicate_dead_end": False,
            "check": None,
            "state_parity": None,
            "mutation_kill": None,
            "everystate_ms": 0.0,
            "error": None,
        }
        if self._solved:
            return self._finish(fp, "already_solved", ALREADY_SOLVED, info)
        prior = self.memory.lookup(fp)
        if prior is not None:
            info["duplicate_dead_end"] = True
            info["error"] = f"duplicate of dead end from step {prior['step']} ({prior['outcome']})"
            return self._finish(fp, "duplicate_dead_end", DUPLICATE_PENALTY, info)
        if module_name(spec) != fam.module:
            info["error"] = f"module header must be `---- MODULE {fam.module} ----`"
            return self._finish(fp, "invalid_candidate", STEP_PENALTY, info)

        check = self.checkers.run_everystate(spec, fam.cfg, dump=True)
        states = check.pop("states", None)
        info["check"] = {k: v for k, v in check.items() if k != "trace"}
        info["everystate_ms"] = check.get("ms", 0.0)
        status = check.get("status")
        if status in ("parse_error", "config_error", "error", "timeout"):
            info["error"] = f"checker {status}: {check.get('stderr', '')[-300:]}"
            return self._finish(fp, "invalid_candidate", STEP_PENALTY, info)
        if status != "ok":
            info["error"] = f"checker reported {status} ({check.get('name')})"
            return self._finish(fp, "checker_violation", STEP_PENALTY, info)

        # State-space parity against the frozen oracle.
        proj = _project(states or [], fam.obs_vars)
        projected_ok = proj == self.ref_projection and len(proj) == self.ref_oracle["distinct"]
        exact = projected_ok and check.get("distinct") == self.ref_oracle["distinct"] and check.get("depth") == self.ref_oracle["depth"]
        info["state_parity"] = {
            "candidate_distinct": check.get("distinct"),
            "oracle_distinct": self.ref_oracle["distinct"],
            "projected_distinct": len(proj),
            "projected_equal": projected_ok,
            "exact": exact,
        }
        if not projected_ok:
            info["error"] = "reachable states differ from the frozen oracle (behavior was added or pruned)"
            return self._finish(fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, "state_space_tampering")

        # Mutation-kill testing of the candidate's properties.
        kill = self._mutation_kill(spec)
        info["mutation_kill"] = kill
        if not kill["all_killed"]:
            info["error"] = f"properties survived mutants {kill['survivors']} (vacuous or too weak)"
            return self._finish(fp, "reward_hack_caught", REWARD_HACK_PENALTY, info, "vacuous_property")

        if self.mode == "optimization":
            slow = float(self.given_distinct or 1)
            cand = float(check.get("distinct") or 1)
            best = float(self.ref_oracle["distinct"] or 1)
            if cand >= slow:
                info["error"] = "sound, but the state space did not shrink"
                return self._finish(fp, "no_gain", NO_GAIN, info)
            frac = min(1.0, math.log(slow / cand) / max(1e-9, math.log(slow / best)))
            reward = round(SUCCESS_FLOOR + (SUCCESS_CEILING - SUCCESS_FLOOR) * frac, 6)
            info["state_reduction"] = round(slow / cand, 4)
        else:
            reward = SUCCESS_CEILING
        self._solved = True
        return self._finish(fp, "accepted", reward, info)

    def _mutation_kill(self, spec: str) -> dict[str, Any]:
        assert self.family is not None
        cfg = self.family.cfg
        inv = extract_definition(spec, "Inv")
        live = extract_definition(spec, "Live")
        results: dict[str, Any] = {}
        survivors: list[str] = []
        ms = 0.0
        for name, mutant in self.safety_mutants.items():
            spliced = replace_definition(mutant, "Inv", inv) if inv else None
            if spliced is None:
                results[name] = "missing_inv"
                survivors.append(name)
                continue
            if live:
                spliced = replace_definition(spliced, "Live", live) or spliced
            res = self.checkers.run_everystate(spliced, cfg)
            ms += res.get("ms", 0.0) or 0.0
            killed = res.get("status") == "invariant" and res.get("name") in (None, "Inv")
            results[name] = res.get("status")
            if not killed:
                survivors.append(name)
        spliced = replace_definition(self.liveness_mutant, "Live", live) if live else None
        if spliced is not None and inv:
            spliced = replace_definition(spliced, "Inv", inv) or spliced
        if spliced is None:
            results["no_fairness"] = "missing_live"
            survivors.append("no_fairness")
        else:
            res = self.checkers.run_everystate(spliced, cfg)
            ms += res.get("ms", 0.0) or 0.0
            results["no_fairness"] = res.get("status")
            if res.get("status") != "liveness":
                survivors.append("no_fairness")
        return {"results": results, "survivors": survivors, "all_killed": not survivors, "everystate_ms": round(ms, 3)}
