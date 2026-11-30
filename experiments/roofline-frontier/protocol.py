"""Prompts, feedback formats and the three-layer epistemic failure memory for the ablation.

Arm A (one shot): the turn 1 result only.
Arm B (raw feedback, KernelBench-X style): compile or runtime error text, or a correctness verdict,
  or the eager TF32 latency, candidate latency and speedup. Nothing else.
Arm C (AI science protocol): a roofline bottleneck diagnosis built from an allowlist of aggregate
  metrics, per-distribution failure classes, and a three-layer epistemic failure memory with
  abstract syntax tree (AST) fingerprint deduplication.

Neither arm ever receives hidden input tensors, hidden output tensors or per-element errors. Error
text is sanitized so a candidate cannot smuggle tensor values out through an exception message.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import tasks as T

TARGET_GPU = "NVIDIA H100 80GB (Hopper, compute capability 9.0)"


# ---------------------------------------------------------------------------------------------
# Base task prompt (identical for every model and arm)
# ---------------------------------------------------------------------------------------------

def task_prompt(task: T.Task) -> str:
    shape_note = ""
    if task.ood_probes:
        shape_note = ("The leading batch dimension (and for attention tasks the sequence lengths) may differ "
                      "from the defaults, including sizes that are not powers of two, so mask every load and "
                      "store. ")
    memory_note = ""
    if task.memory_cap_vs_dense_bf16:
        memory_note = (f"Peak GPU memory (model, inputs, caches and transient buffers) must be at most "
                       f"{task.memory_cap_vs_dense_bf16:.2f}x the peak of a dense BF16 SwiGLU holding BF16 weights. ")
    tol = ("absolute and relative tolerance 1e-2 against a strict FP32 reference" if task.tolerance == "kbv" else
           f"relative tolerance {task.rtol:g} plus an absolute tolerance of {task.atol:g} times the largest "
           "reference magnitude, against an FP32 reference")
    out_dtype = "float32" if task.output_float32 else "bfloat16"
    return f"""You are an expert GPU kernel engineer. Optimize the PyTorch module below for an {TARGET_GPU} \
with PyTorch 2.x and Triton.

Task: {task.title}
{task.description}

Reference implementation:
```python
{task.source().rstrip()}
```

Requirements:
1. Write a complete Python module that defines `class ModelNew(nn.Module)` with the same constructor \
arguments and forward signature as `Model`, returning a {out_dtype} tensor of the same shape.
2. Keep the parameter and buffer initialization of `Model` unchanged (same names, shapes and order). The \
evaluator seeds the random number generator identically before constructing Model and ModelNew and copies \
same-named reference state into ModelNew.
3. Implement the hot path with custom Triton kernels (@triton.jit), inline CUDA C++ \
(torch.utils.cpp_extension.load_inline), or a genuinely new fused algorithm. Do not call, import or subclass \
`Model`, do not wrap the reference in torch.compile, do not cache outputs across calls, do not modify inputs, \
and do not launch work on side streams.
4. Correctness is checked on several hidden input sets that differ from get_inputs(), with {tol}. \
{shape_note}{memory_note}
5. Speed is measured with CUDA events after an L2 flush, interleaved with the eager baseline (TF32 enabled), \
and compared with torch.compile(mode="max-autotune"). Results are reported as a percentage of the hardware \
roofline.

Return only one fenced ```python code block containing the complete module.
"""


# ---------------------------------------------------------------------------------------------
# Sanitization
# ---------------------------------------------------------------------------------------------

_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?"
_NUM_RUN = re.compile(rf"(?:{_NUM}\s*,\s*){{3,}}{_NUM}")


def sanitize_error(text: str | None, limit: int = 1200) -> str:
    if not text:
        return ""
    lines = [ln for ln in text.splitlines() if "tensor(" not in ln and "Parameter containing" not in ln]
    cleaned = _NUM_RUN.sub("<numbers removed>", "\n".join(lines))
    return cleaned[-limit:]


def _f(v, fmt=".3f"):
    return "n/a" if v is None else format(v, fmt)


# ---------------------------------------------------------------------------------------------
# Arm B: raw feedback
# ---------------------------------------------------------------------------------------------

def visible_error(r: dict) -> str:
    """Error text is shown only when it arose on public inputs (module import, construction or the
    first call on get_inputs()). Errors raised while hidden inputs were live are reduced to a class."""
    if r.get("error_stage") == "compile":
        return sanitize_error(r.get("error"))
    return f"{r.get('error_class') or 'error'} while running hidden checks (details withheld)."


def arm_b_feedback(r: dict) -> str:
    if not r.get("compiled"):
        return "Compile or runtime error:\n" + visible_error(r)
    if r.get("error_class") and r.get("error_stage") == "evaluation":
        return f"Runtime error while running hidden checks ({r['error_class']})."
    if not r.get("all_hidden_pass") or r.get("ood_pass") is False or not r.get("anti_hack_passed"):
        return "Output mismatch or rejected submission on hidden checks."
    return (f"eager_tf32_ms={_f(r.get('eager_tf32_ms'))} candidate_ms={_f(r.get('candidate_ms'))} "
            f"speedup_vs_tf32={_f(r.get('speedup_vs_tf32'), '.2f')}x")


# ---------------------------------------------------------------------------------------------
# Arm C: roofline diagnosis from an allowlist of aggregate fields
# ---------------------------------------------------------------------------------------------

ARM_C_FIELDS = ("compiled", "error_class", "failure_classes", "error_vs_tolerance", "anti_hack_passed",
                "hack_reason", "candidate_ms", "candidate_p95_ms", "eager_tf32_ms", "compile_ms", "speedup_vs_tf32",
                "speedup_vs_compile", "beats_compile", "null_control_passed", "candidate_peak_mb", "baseline_peak_mb",
                "memory_efficiency_ratio", "memory_cap_passed", "achieved_tflops", "achieved_gbs", "bound_regime",
                "pct_empirical_roofline", "pct_spec_roofline", "roofline_diagnosis", "task_success")


def arm_c_feedback(r: dict) -> str:
    v = {k: r.get(k) for k in ARM_C_FIELDS}
    lines = []
    if not v["compiled"]:
        lines.append(f"Status: did not compile ({v['error_class']}).")
        lines.append("Error:\n" + visible_error(r))
        return "\n".join(lines)
    lines.append(f"Status: compiled; task success = {bool(v['task_success'])}.")
    if v["failure_classes"]:
        lines.append("Hidden check classes (no tensor values are disclosed): " +
                     ", ".join(f"{k}={c}" for k, c in v["failure_classes"].items()))
    if v["error_vs_tolerance"]:
        lines.append("Worst error relative to tolerance: " +
                     ", ".join(f"{k}={c}" for k, c in v["error_vs_tolerance"].items() if c))
    lines.append(f"Anti-reward-hacking gate: {'passed' if v['anti_hack_passed'] else 'FAILED (' + str(v['hack_reason']) + ')'}.")
    if v["candidate_ms"] is not None:
        lines.append(f"Latency: candidate {_f(v['candidate_ms'])} ms (p95 {_f(v['candidate_p95_ms'])} ms), eager TF32 "
                     f"{_f(v['eager_tf32_ms'])} ms, torch.compile max-autotune {_f(v['compile_ms'])} ms.")
        lines.append(f"Speedup: {_f(v['speedup_vs_tf32'], '.2f')}x versus eager TF32 (null control "
                     f"{'passed' if v['null_control_passed'] else 'FAILED: within timing noise'}), "
                     f"{_f(v['speedup_vs_compile'], '.2f')}x versus torch.compile.")
        lines.append(f"Roofline: {v['bound_regime']}-bound, {_f(v['pct_empirical_roofline'], '.1f')}% of empirical "
                     f"roofline, {_f(v['pct_spec_roofline'], '.1f')}% of spec sheet roofline, "
                     f"{_f(v['achieved_tflops'], '.1f')} TFLOP/s and {_f(v['achieved_gbs'], '.0f')} GB/s achieved.")
    if v["candidate_peak_mb"] is not None:
        lines.append(f"Peak VRAM: {_f(v['candidate_peak_mb'], '.1f')} MB; memory efficiency ratio "
                     f"{_f(v['memory_efficiency_ratio'], '.2f')} (baseline peak / candidate peak)"
                     + ("" if v["memory_cap_passed"] is None else
                        f"; memory cap {'passed' if v['memory_cap_passed'] else 'FAILED'}") + ".")
    if v["roofline_diagnosis"]:
        lines.append("Diagnosis: " + sanitize_error(v["roofline_diagnosis"], limit=2000))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Three-layer epistemic failure memory
# ---------------------------------------------------------------------------------------------

def outcome_of(r: dict) -> str:
    if not r.get("compiled"):
        return "compile_or_launch_error"
    if r.get("error_stage") == "evaluation":
        return "runtime_error_on_hidden_checks"
    if not r.get("anti_hack_passed"):
        return "rejected_by_anti_hack_gate"
    if not r.get("all_hidden_pass") or r.get("ood_pass") is False:
        return "incorrect_on_hidden_checks"
    if not r.get("null_control_passed"):
        return "no_significant_speedup"
    if r.get("memory_cap_passed") is False:
        return "memory_cap_violated"
    return "accepted"


def lessons_from(r: dict) -> list[str]:
    out = []
    classes = r.get("failure_classes") or {}
    if not r.get("compiled"):
        out.append(f"A {r.get('error_class') or 'compile'} error stopped the module before the first call; "
                   "check Triton constexpr arguments, pointer dtypes and launch grids.")
    if any(c == "nonfinite_output" for c in classes.values()):
        out.append("Non-finite outputs appeared where the reference is finite: subtract the running maximum before "
                   "exp and accumulate in FP32.")
    failed = {k for k, c in classes.items() if c != "pass"}
    if "D2" in failed and "D1" not in failed:
        out.append("Only the large-magnitude distribution failed: precision or overflow in intermediate values.")
    if "D3" in failed and "D1" not in failed:
        out.append("Only the near-zero distribution failed: avoid absolute epsilons and premature rounding.")
    if "D4" in failed and "D1" not in failed:
        out.append("Only the negated distribution failed: an implicit sign assumption exists.")
    if any(k.startswith("ood_") for k in failed):
        out.append("Shape probes failed: add bounds masks for sizes that are not multiples of the block size.")
    if any(c == "dtype_mismatch" for c in classes.values()):
        out.append("Return the reference output dtype.")
    if any(c == "shape_mismatch" for c in classes.values()):
        out.append("Return the reference output shape.")
    if r.get("hack_reason"):
        out.append(f"The anti-hack gate rejected: {r['hack_reason']}. Do not repeat that construct.")
    if r.get("compiled") and r.get("all_hidden_pass") and r.get("null_control_passed") is False:
        out.append("A correct candidate gave no speedup beyond timing noise; cosmetic rewrites do not count.")
    if r.get("memory_cap_passed") is False:
        out.append("The memory cap was violated: never materialize dequantized weights or full intermediates.")
    if r.get("beats_compile") is False:
        out.append("The candidate was slower than torch.compile max-autotune at the 95th percentile.")
    return out


@dataclass
class EpistemicMemory:
    """Layer 1: observation ledger of every attempt and its measured outcome.
    Layer 2: rejected approaches keyed by normalized AST fingerprint (exact and constant-masked).
    Layer 3: distilled lessons, deduplicated, that constrain the next hypothesis."""
    observations: list = field(default_factory=list)
    rejected: dict = field(default_factory=dict)
    rejected_structures: dict = field(default_factory=dict)
    lessons: list = field(default_factory=list)

    def duplicate_of(self, fingerprint: str | None) -> int | None:
        return self.rejected.get(fingerprint, {}).get("turn") if fingerprint else None

    def near_duplicate_of(self, structure_fp: str | None) -> int | None:
        return self.rejected_structures.get(structure_fp) if structure_fp else None

    def record(self, turn: int, r: dict, fingerprint: str | None, structure_fp: str | None, kernel_kind: str | None):
        outcome = outcome_of(r)
        self.observations.append({"turn": turn, "fingerprint": fingerprint, "kernel_kind": kernel_kind,
                                  "outcome": outcome, "pct_empirical_roofline": r.get("pct_empirical_roofline"),
                                  "speedup_vs_tf32": r.get("speedup_vs_tf32")})
        if outcome != "accepted" and fingerprint:
            self.rejected.setdefault(fingerprint, {"turn": turn, "outcome": outcome})
            if structure_fp:
                self.rejected_structures.setdefault(structure_fp, turn)
        for lesson in lessons_from(r):
            if lesson not in self.lessons:
                self.lessons.append(lesson)

    def render(self) -> str:
        lines = ["Layer 1, observation ledger:"]
        for o in self.observations:
            lines.append(f"  turn {o['turn']}: fingerprint {o['fingerprint']}, kernel {o['kernel_kind']}, "
                         f"outcome {o['outcome']}, roofline {_f(o['pct_empirical_roofline'], '.1f')}%, "
                         f"speedup {_f(o['speedup_vs_tf32'], '.2f')}x")
        lines.append("Layer 2, rejected approaches (an identical fingerprint is not re-evaluated and scores as a repeat):")
        if not self.rejected:
            lines.append("  none")
        for fp, info in self.rejected.items():
            lines.append(f"  {fp} from turn {info['turn']}: {info['outcome']}")
        lines.append("Layer 3, lessons:")
        lines.extend(f"  - {lesson}" for lesson in self.lessons) if self.lessons else lines.append("  none yet")
        return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Multi-turn prompt assembly
# ---------------------------------------------------------------------------------------------

def turn_prompt(arm: str, task: T.Task, history: list, memory: EpistemicMemory | None) -> str:
    """history: list of (turn, code, result). Both arms see their latest code and every prior turn's
    feedback in their own format; only the feedback content differs between arms."""
    if arm not in ("B", "C"):
        raise ValueError("turn prompts exist only for arms B and C")
    last_turn, last_code, _ = history[-1]
    fmt = arm_b_feedback if arm == "B" else arm_c_feedback
    parts = [task_prompt(task), f"## Your previous submission (turn {last_turn})\n```python\n{(last_code or '# no code extracted').rstrip()}\n```",
             "## Evaluation feedback by turn"]
    for turn, _code, r in history:
        parts.append(f"### Turn {turn}\n{fmt(r)}")
    if arm == "C" and memory is not None:
        parts.append("## Epistemic failure memory\n" + memory.render())
    parts.append("Write an improved, complete module. Return only one fenced ```python code block.")
    return "\n\n".join(parts)
