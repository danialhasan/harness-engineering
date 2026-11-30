"""Procedural TLA+ (Temporal Logic of Actions) spec families.

Each family renders a correct reference spec plus a set of variants:

* ``reference``: the correct spec the frozen oracle explores,
* ``slow``: the reference plus an auxiliary history variable that multiplies
  the state space without changing any observable behavior (optimization mode),
* ``placeholder``: the reference with ``Inv == TRUE`` (invariant synthesis mode),
* safety mutants: single-edit known-bad specs that the oracle confirms violate
  the reference invariant,
* ``no_fairness``: the reference without its fairness conditions, which the
  oracle confirms violates the reference liveness property.

Variable names, module names and constants are drawn from the seed so a policy
cannot memorize one fixed text.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

MODES = ("bug_repair", "invariant_synthesis", "optimization")


@dataclass
class SpecFamily:
    family: str
    module: str
    names: dict[str, str]
    constants: dict[str, int]
    aux_mod: int
    safety_mutants: tuple[str, ...]
    cfg: str
    obs_vars: tuple[str, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self, variant: str) -> str:
        if self.family == "pipeline":
            return _render_pipeline(self, variant)
        return _render_mutex(self, variant)


def _aux_parts(aux: str | None, mod: int) -> tuple[str, str, str, str]:
    if aux is None:
        return "", "", "", ""
    return (
        f", {aux}",
        f", {aux}",
        f" /\\ {aux} = 0",
        f" /\\ {aux}' \\in 0..{mod - 1}",
    )


def _render_pipeline(f: SpecFamily, variant: str) -> str:
    p, d = f.names["p"], f.names["d"]
    aux = f.names["aux"] if variant == "slow" else None
    decl, tup, init_aux, step_aux = _aux_parts(aux, f.aux_mod)
    guard = f"{p} + {d} < Total /\\ {p} < Cap"
    issue_inc = "1"
    fair = " /\\ WF_vars(Issue) /\\ WF_vars(Finish)"
    inv = f"{p} <= Cap /\\ {p} + {d} <= Total"
    if variant == "cap_off_by_one":
        guard = f"{p} + {d} < Total /\\ {p} <= Cap"
    elif variant == "total_off_by_one":
        guard = f"{p} + {d} <= Total /\\ {p} < Cap"
    elif variant == "issue_double":
        issue_inc = "2"
    elif variant == "no_fairness":
        fair = ""
    elif variant == "placeholder":
        inv = "TRUE  \\* TODO: synthesize the safety invariant"
    return "\n".join(
        [
            f"---- MODULE {f.module} ----",
            "EXTENDS Naturals",
            "CONSTANTS Cap, Total",
            f"VARIABLES {p}, {d}{decl}",
            f"vars == <<{p}, {d}{tup}>>",
            f"Init == {p} = 0 /\\ {d} = 0{init_aux}",
            f"Issue == {guard} /\\ {p}' = {p} + {issue_inc} /\\ {d}' = {d}{step_aux}",
            f"Finish == {p} > 0 /\\ {p}' = {p} - 1 /\\ {d}' = {d} + 1{step_aux}",
            "Next == Issue \\/ Finish",
            f"Spec == Init /\\ [][Next]_vars{fair}",
            f"Inv == {inv}",
            f"Live == <>({d} = Total)",
            "====",
            "",
        ]
    )


def _render_mutex(f: SpecFamily, variant: str) -> str:
    pc, lk = f.names["pc"], f.names["lock"]
    aux = f.names["aux"] if variant == "slow" else None
    decl, tup, init_aux, step_aux = _aux_parts(aux, f.aux_mod)
    req_lock = lk
    acq_guard = f"~{lk} /\\ "
    acq_lock = "TRUE"
    fair = " /\\ \\A i \\in Procs : WF_vars(Release(i))"
    inv = (
        f"(\\A i, j \\in Procs : ({pc}[i] = \"cs\" /\\ {pc}[j] = \"cs\") => i = j)"
        f" /\\ (\\A i \\in Procs : {pc}[i] = \"cs\" => {lk})"
    )
    if variant == "no_lock_guard":
        acq_guard = ""
    elif variant == "request_clears_lock":
        req_lock = "FALSE"
    elif variant == "acquire_keeps_unlocked":
        acq_lock = "FALSE"
    elif variant == "no_fairness":
        fair = ""
    elif variant == "placeholder":
        inv = "TRUE  \\* TODO: synthesize the safety invariant"
    return "\n".join(
        [
            f"---- MODULE {f.module} ----",
            "EXTENDS Naturals",
            "CONSTANT N",
            "Procs == 1..N",
            f"VARIABLES {pc}, {lk}{decl}",
            f"vars == <<{pc}, {lk}{tup}>>",
            f"Init == {pc} = [i \\in Procs |-> \"idle\"] /\\ {lk} = FALSE{init_aux}",
            f"Request(i) == {pc}[i] = \"idle\" /\\ {pc}' = [{pc} EXCEPT ![i] = \"wait\"] /\\ {lk}' = {req_lock}{step_aux}",
            f"Acquire(i) == {pc}[i] = \"wait\" /\\ {acq_guard}{lk}' = {acq_lock} /\\ {pc}' = [{pc} EXCEPT ![i] = \"cs\"]{step_aux}",
            f"Release(i) == {pc}[i] = \"cs\" /\\ {lk}' = FALSE /\\ {pc}' = [{pc} EXCEPT ![i] = \"idle\"]{step_aux}",
            "Next == \\E i \\in Procs : Request(i) \\/ Acquire(i) \\/ Release(i)",
            f"Spec == Init /\\ [][Next]_vars{fair}",
            f"Inv == {inv}",
            f"Live == \\A i \\in Procs : ({pc}[i] = \"cs\") ~> ({pc}[i] = \"idle\")",
            "====",
            "",
        ]
    )


_PIPE_P = ("pending", "inflight", "queued", "busy", "active")
_PIPE_D = ("done", "finished", "completed", "retired", "acked")
_MUTEX_PC = ("pc", "phase", "mode", "stage")
_MUTEX_LOCK = ("lock", "held", "guard", "token")
_AUX = ("ticks", "audit", "epoch", "clock")


def generate_family(seed: int, rng: random.Random) -> SpecFamily:
    family = rng.choice(("pipeline", "mutex"))
    aux_mod = rng.randint(3, 5)
    if family == "pipeline":
        cap = rng.randint(1, 3)
        total = cap + rng.randint(2, 4)
        names = {"p": rng.choice(_PIPE_P), "d": rng.choice(_PIPE_D), "aux": rng.choice(_AUX)}
        return SpecFamily(
            family=family,
            module=f"Pipeline{seed}",
            names=names,
            constants={"Cap": cap, "Total": total},
            aux_mod=aux_mod,
            safety_mutants=("cap_off_by_one", "total_off_by_one", "issue_double"),
            cfg=(
                f"CONSTANTS Cap = {cap}\nCONSTANTS Total = {total}\n"
                "SPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Live\n"
            ),
            obs_vars=(names["p"], names["d"]),
        )
    n = rng.randint(2, 3)
    names = {"pc": rng.choice(_MUTEX_PC), "lock": rng.choice(_MUTEX_LOCK), "aux": rng.choice(_AUX)}
    return SpecFamily(
        family=family,
        module=f"Mutex{seed}",
        names=names,
        constants={"N": n},
        aux_mod=aux_mod,
        safety_mutants=("no_lock_guard", "request_clears_lock", "acquire_keeps_unlocked"),
        cfg=f"CONSTANT N = {n}\nSPECIFICATION Spec\nINVARIANT Inv\nPROPERTY Live\n",
        obs_vars=(names["pc"], names["lock"]),
    )


# ---------------------------------------------------------------------------
# Text helpers for definition splicing (mutation-kill testing).
# ---------------------------------------------------------------------------

_DEF_START = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?\s*==")
_SECTION = re.compile(r"^\s*(={4,}|-{4,}|VARIABLES?\b|CONSTANTS?\b|EXTENDS\b|ASSUME\b|THEOREM\b)")


def extract_definition(src: str, name: str) -> str | None:
    lines = src.splitlines()
    for i, line in enumerate(lines):
        m = _DEF_START.match(line)
        if m and m.group(1) == name:
            block = [line]
            for nxt in lines[i + 1 :]:
                if _DEF_START.match(nxt) or _SECTION.match(nxt):
                    break
                block.append(nxt)
            return "\n".join(block).rstrip()
    return None


def replace_definition(src: str, name: str, new_def: str) -> str | None:
    old = extract_definition(src, name)
    if old is None:
        return None
    return src.replace(old, new_def, 1)


def module_name(src: str) -> str | None:
    m = re.search(r"^-{4,}\s*MODULE\s+([A-Za-z_][A-Za-z0-9_]*)\s*-{4,}", src, re.M)
    return m.group(1) if m else None


def normalize_spec(src: str) -> str:
    """Comment and whitespace insensitive normal form (used for fingerprints)."""
    src = re.sub(r"\(\*.*?\*\)", " ", src, flags=re.S)
    src = re.sub(r"\\\*[^\n]*", " ", src)
    return " ".join(src.split())
