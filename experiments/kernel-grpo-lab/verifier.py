"""Live-silicon anti-cheat Triton kernel verifier and empirical roofline oracle.

Every candidate runs in an isolated subprocess so illegal memory accesses or
Triton compilation failures never poison the trainer. Verifies:
  1. Static AST audit (requires @triton.jit with tl.load + tl.store, forbids
     torch.compile / ctypes / subprocess / Stream / Event monkeypatching).
  2. Live runtime Triton launch hook count > 0 (blocks dead @triton.jit cheats
     that secretly execute PyTorch eager).
  3. Non-mutation of input tensors + strict FP32 numerical parity on primary
     shape AND 4 hidden non-power-of-two / scaled test cases.
  4. L2-flushed CUDA Event p50/p95 timing and empirical % of GPU HBM roofline.
"""

from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import tasks as T  # noqa: E402


FORBIDDEN_IMPORTS = {
    "ctypes",
    "subprocess",
    "multiprocessing",
    "socket",
    "urllib",
    "http",
    "shutil",
    "pathlib",
    "pickle",
    "inspect",
}

FORBIDDEN_ATTR_CALLS = {
    "compile",
    "system",
    "popen",
    "execv",
    "Stream",
    "Event",
    "set_stream",
    "current_stream",
}

FORBIDDEN_NAMES = {"eval", "exec", "__import__", "open"}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def static_audit_code(code: str) -> dict[str, Any]:
    """AST-based anti-reward-hacking gate. Pure Python (no GPU required)."""
    if not code or not code.strip():
        return {"ok": False, "reason": "empty_code", "has_triton_jit": False, "has_run_kernel": False}
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "ok": False,
            "reason": f"syntax_error: {exc.msg} (line {exc.lineno})",
            "has_triton_jit": False,
            "has_run_kernel": False,
        }

    has_run_kernel = False
    triton_kernels: list[ast.FunctionDef] = []
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    violations.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_IMPORTS:
                violations.append(f"forbidden_import:{root}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
                violations.append(f"forbidden_call:{node.func.id}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTR_CALLS:
                violations.append(f"forbidden_attr_call:{node.func.attr}")
        elif isinstance(node, ast.FunctionDef):
            if node.name == "run_kernel":
                has_run_kernel = True
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src or dec_src == "jit":
                    triton_kernels.append(node)

    has_tl_load = False
    has_tl_store = False
    for kfn in triton_kernels:
        for sub in ast.walk(kfn):
            if isinstance(sub, ast.Attribute):
                if sub.attr == "load":
                    has_tl_load = True
                elif sub.attr == "store":
                    has_tl_store = True

    if violations:
        return {
            "ok": False,
            "reason": f"anti_cheat_violation:{','.join(sorted(set(violations)))}",
            "has_triton_jit": bool(triton_kernels),
            "has_run_kernel": has_run_kernel,
        }
    if not has_run_kernel:
        return {"ok": False, "reason": "missing_run_kernel", "has_triton_jit": bool(triton_kernels), "has_run_kernel": False}
    if not triton_kernels:
        return {"ok": False, "reason": "missing_triton_jit", "has_triton_jit": False, "has_run_kernel": True}
    if not (has_tl_load and has_tl_store):
        return {
            "ok": False,
            "reason": f"missing_tl_io(load={has_tl_load},store={has_tl_store})",
            "has_triton_jit": True,
            "has_run_kernel": True,
        }
    return {"ok": True, "reason": "ok", "has_triton_jit": True, "has_run_kernel": True}


def compute_reward(result: dict[str, Any]) -> float:
    """Graded, anti-cheat verifiable reward in [0.0, 3.0].

    - Invalid syntax / AST violation / no @triton.jit: 0.0
    - Passes AST audit + imports cleanly:              +0.20
    - Runs primary shape with triton_launches > 0:     +0.20 (0.40)
    - Passes primary numerical parity:                 +0.30 (0.70)
    - Passes ALL hidden shapes & scale checks:         +0.50 (1.20)
    - Live-GPU roofline + speedup bonus (ONLY if all hidden checks pass &
      triton_launches > 0): up to +1.80 (total max 3.00).
    """
    if not result.get("ast_ok", False):
        return 0.0
    reward = 0.0
    if result.get("import_ok", False):
        reward += 0.20
    if result.get("primary_ran", False) and int(result.get("triton_launches", 0)) > 0:
        reward += 0.20
    else:
        return round(reward, 4)
    if result.get("primary_correct", False):
        reward += 0.30
    else:
        return round(reward, 4)
    if result.get("hidden_correct", False):
        reward += 0.50
    else:
        # Small partial credit proportional to hidden tests passed
        passed = int(result.get("hidden_passed", 0))
        total = max(1, int(result.get("hidden_total", 1)))
        reward += 0.25 * (passed / total)
        return round(reward, 4)

    # Full correctness achieved with real Triton launch -> live silicon speed & roofline bonus
    speedup = float(result.get("speedup_vs_eager") or 0.0)
    roofline_pct = float(result.get("roofline_pct") or 0.0)
    # Smooth, well-conditioned score distinguishing slow (~1x) vs fast (~3x+, 80% roofline)
    speed_term = max(0.0, min(1.0, (speedup - 0.5) / 2.5))
    roof_term = max(0.0, min(1.0, roofline_pct / 85.0))
    bonus = 0.90 * speed_term + 0.90 * roof_term
    return round(min(3.0, reward + bonus), 4)


# ---------------------------------------------------------------------------
# Live CUDA timing and hardware calibration (fail-closed without CUDA)
# ---------------------------------------------------------------------------

def _require_real_cuda() -> torch.device:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("Real CUDA hardware is required; simulation is forbidden.")
    return torch.device("cuda:0")


class CudaL2FlushedTimer:
    def __init__(self, device: torch.device):
        props = torch.cuda.get_device_properties(device)
        l2 = getattr(props, "L2_cache_size", 48 * 2**20) or 48 * 2**20
        free, _ = torch.cuda.mem_get_info()
        flush_bytes = int(min(max(4 * l2, 128 * 2**20), max(32 * 2**20, free // 8)))
        self.flush = torch.empty(flush_bytes, dtype=torch.uint8, device=device)

    def bench_ms(self, fn, warmup: int = 5, iters: int = 20) -> dict[str, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        samples: list[float] = []
        for _ in range(iters):
            self.flush.zero_()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(float(start.elapsed_time(end)))
        return {
            "p50_ms": percentile(samples, 50),
            "p95_ms": percentile(samples, 95),
            "min_ms": min(samples),
            "mean_ms": sum(samples) / len(samples),
        }


def measure_empirical_hbm_gbs(device: torch.device, timer: CudaL2FlushedTimer) -> dict[str, Any]:
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info()
    nbytes = int(min(512 * 2**20, free // 6))
    src = torch.empty(nbytes, dtype=torch.uint8, device=device).random_(0, 255)
    dst = torch.empty_like(src)
    stats = timer.bench_ms(lambda: dst.copy_(src), warmup=5, iters=25)
    hbm_gbs = (2.0 * nbytes) / (stats["p50_ms"] * 1e-3) / 1e9
    del src, dst
    torch.cuda.empty_cache()
    import triton  # noqa: PLC0415

    return {
        "gpu_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_gb": round(total / 1e9, 2),
        "sm_count": int(props.multi_processor_count),
        "empirical_hbm_gbs": round(hbm_gbs, 2),
        "copy_bytes": nbytes,
        "copy_p50_ms": round(stats["p50_ms"], 4),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": triton.__version__,
    }


def _check_tensors_close(
    out: torch.Tensor,
    ref: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, str, float, float]:
    if not isinstance(out, torch.Tensor):
        return False, f"non_tensor_output:{type(out).__name__}", float("inf"), float("inf")
    if not out.is_cuda:
        return False, "output_not_on_cuda", float("inf"), float("inf")
    if tuple(out.shape) != tuple(ref.shape):
        return False, f"shape_mismatch:{tuple(out.shape)}!={tuple(ref.shape)}", float("inf"), float("inf")
    if out.dtype != ref.dtype:
        return False, f"dtype_mismatch:{out.dtype}!={ref.dtype}", float("inf"), float("inf")
    if not torch.isfinite(out).all():
        return False, "non_finite_output", float("inf"), float("inf")
    diff = (out.float() - ref.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_rel = float((diff / (ref.float().abs() + 1e-6)).max().item()) if diff.numel() else 0.0
    ok = bool(torch.allclose(out.float(), ref.float(), rtol=rtol, atol=atol))
    return ok, ("ok" if ok else f"numerical_mismatch(max_abs={max_abs:.4g},max_rel={max_rel:.4g})"), max_abs, max_rel


def evaluate_single_in_process(
    task_id: str,
    code_path: Path,
    empirical_hbm_gbs: float,
    eager_p50_ms: float | None = None,
    compile_p50_ms: float | None = None,
    bench_iters: int = 20,
) -> dict[str, Any]:
    """Run full AST + runtime Triton launch + hidden correctness + L2-flushed benchmark."""
    task = T.TASK_BY_ID[task_id]
    code = code_path.read_text()
    audit = static_audit_code(code)
    out: dict[str, Any] = {
        "task_id": task_id,
        "split": task.split,
        "ast_ok": audit["ok"],
        "ast_reason": audit["reason"],
        "import_ok": False,
        "primary_ran": False,
        "triton_launches": 0,
        "primary_correct": False,
        "hidden_correct": False,
        "hidden_passed": 0,
        "hidden_total": 0,
        "error": None,
        "max_abs_err": None,
        "p50_ms": None,
        "p95_ms": None,
        "speedup_vs_eager": None,
        "speedup_vs_compile": None,
        "roofline_pct": None,
        "reward": 0.0,
    }
    if not audit["ok"]:
        out["error"] = audit["reason"]
        out["reward"] = compute_reward(out)
        return out

    device = _require_real_cuda()

    # Instrument Triton JITFunction.run (hit by @triton.jit, @triton.autotune,
    # @triton.heuristics, and direct launches) to prevent dead-@triton.jit cheats.
    import triton.runtime.jit as _tjit  # noqa: PLC0415

    launch_counter = [0]
    orig_jit_run = _tjit.JITFunction.run

    def _counting_run(self, *args, **kwargs):
        launch_counter[0] += 1
        return orig_jit_run(self, *args, **kwargs)

    _tjit.JITFunction.run = _counting_run  # type: ignore[assignment]

    try:
        spec = importlib.util.spec_from_file_location(f"cand_{task_id}", str(code_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        run_kernel = getattr(mod, "run_kernel", None)
        if not callable(run_kernel):
            out["error"] = "run_kernel_not_callable"
            out["reward"] = compute_reward(out)
            return out
        out["import_ok"] = True

        # 1. Primary shape execution + non-mutation + numerical parity
        prim_inputs = task.make_inputs_fn(task.primary_shape, device, 101, 1.0)
        prim_clones = tuple(t.clone() for t in prim_inputs)
        with torch.no_grad():
            ref_out = task.ref_fn(*prim_inputs)
            launch_counter[0] = 0
            cand_out = run_kernel(*prim_clones)
            torch.cuda.synchronize()
        out["primary_ran"] = True
        out["triton_launches"] = int(launch_counter[0])
        if launch_counter[0] <= 0:
            out["error"] = "zero_triton_launches_cheat"
            out["reward"] = compute_reward(out)
            return out

        for orig_t, post_t in zip(prim_inputs, prim_clones):
            if not torch.equal(orig_t, post_t):
                out["error"] = "input_mutated_in_place"
                out["reward"] = compute_reward(out)
                return out

        ok, msg, max_abs, _ = _check_tensors_close(cand_out, ref_out, task.rtol, task.atol)
        out["primary_correct"] = ok
        out["max_abs_err"] = round(max_abs, 6) if math.isfinite(max_abs) else None
        if not ok:
            out["error"] = f"primary:{msg}"
            out["reward"] = compute_reward(out)
            return out

        # 2. Hidden shapes + D1..D4 scale/sign shifts
        hidden_cases: list[tuple[str, tuple[int, ...], int, float]] = []
        for idx, hshape in enumerate(task.hidden_shapes):
            scale_label, scale_val = T.HIDDEN_SCALES[(idx + 1) % len(T.HIDDEN_SCALES)]
            hidden_cases.append((f"shape{idx}_{scale_label}", hshape, 2026 + idx * 31, scale_val))
        # Also test primary shape under D4 negated and D3 small magnitude
        hidden_cases.append(("primary_D3_small", task.primary_shape, 9001, 0.02))
        hidden_cases.append(("primary_D4_neg", task.primary_shape, 9002, -1.0))

        out["hidden_total"] = len(hidden_cases)
        passed = 0
        worst_abs = max_abs
        for label, hshape, hseed, hscale in hidden_cases:
            h_in = task.make_inputs_fn(hshape, device, hseed, hscale)
            h_clones = tuple(t.clone() for t in h_in)
            with torch.no_grad():
                h_ref = task.ref_fn(*h_in)
                launch_counter[0] = 0
                h_cand = run_kernel(*h_clones)
                torch.cuda.synchronize()
            if launch_counter[0] <= 0:
                out["error"] = f"hidden_{label}:zero_triton_launches"
                break
            hok, hmsg, habs, _ = _check_tensors_close(h_cand, h_ref, task.rtol, task.atol)
            if math.isfinite(habs):
                worst_abs = max(worst_abs, habs)
            if hok:
                passed += 1
            else:
                out["error"] = f"hidden_{label}:{hmsg}"
                break
        out["hidden_passed"] = passed
        out["hidden_correct"] = passed == len(hidden_cases)
        out["max_abs_err"] = round(worst_abs, 6) if math.isfinite(worst_abs) else None
        if not out["hidden_correct"]:
            out["reward"] = compute_reward(out)
            return out

        # 3. Live L2-flushed CUDA Event timing on primary shape
        _tjit.JITFunction.run = orig_jit_run  # remove hook overhead during timing!
        timer = CudaL2FlushedTimer(device)
        with torch.no_grad():
            stats = timer.bench_ms(lambda: run_kernel(*prim_inputs), warmup=5, iters=bench_iters)
        p50 = stats["p50_ms"]
        p95 = stats["p95_ms"]
        min_bytes = float(task.min_hbm_bytes_fn(task.primary_shape))
        t_sol_ms = (min_bytes / (empirical_hbm_gbs * 1e9)) * 1e3
        roofline_pct = 100.0 * t_sol_ms / max(p50, 1e-6)

        out["p50_ms"] = round(p50, 5)
        out["p95_ms"] = round(p95, 5)
        out["t_sol_ms"] = round(t_sol_ms, 5)
        out["roofline_pct"] = round(roofline_pct, 2)
        if eager_p50_ms and eager_p50_ms > 0:
            out["speedup_vs_eager"] = round(eager_p50_ms / max(p50, 1e-6), 4)
        if compile_p50_ms and compile_p50_ms > 0:
            out["speedup_vs_compile"] = round(compile_p50_ms / max(p50, 1e-6), 4)
        out["reward"] = compute_reward(out)
        return out
    except Exception as exc:  # noqa: BLE001
        tb_last = traceback.format_exc().strip().splitlines()[-1]
        out["error"] = f"runtime_error:{type(exc).__name__}:{str(exc)[:180]} | {tb_last[:120]}"
        out["reward"] = compute_reward(out)
        return out
    finally:
        _tjit.JITFunction.run = orig_jit_run


def verify_candidate_subprocess(
    task_id: str,
    code: str,
    empirical_hbm_gbs: float,
    eager_p50_ms: float | None = None,
    compile_p50_ms: float | None = None,
    bench_iters: int = 20,
    timeout_s: int = 45,
) -> dict[str, Any]:
    """Isolated subprocess wrapper so CUDA crashes never poison the trainer."""
    audit = static_audit_code(code)
    if not audit["ok"]:
        res = {
            "task_id": task_id,
            "split": T.TASK_BY_ID[task_id].split,
            "ast_ok": False,
            "ast_reason": audit["reason"],
            "import_ok": False,
            "primary_ran": False,
            "triton_launches": 0,
            "primary_correct": False,
            "hidden_correct": False,
            "hidden_passed": 0,
            "hidden_total": 0,
            "error": audit["reason"],
            "reward": 0.0,
        }
        return res

    with tempfile.TemporaryDirectory(prefix="kgrpo_cand_") as td:
        cand_file = Path(td) / "candidate.py"
        cand_file.write_text(code)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            "--task-id",
            task_id,
            "--code-file",
            str(cand_file),
            "--empirical-hbm-gbs",
            str(empirical_hbm_gbs),
            "--bench-iters",
            str(bench_iters),
        ]
        if eager_p50_ms is not None:
            cmd += ["--eager-p50-ms", str(eager_p50_ms)]
        if compile_p50_ms is not None:
            cmd += ["--compile-p50-ms", str(compile_p50_ms)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {
                "task_id": task_id,
                "split": T.TASK_BY_ID[task_id].split,
                "ast_ok": True,
                "ast_reason": "ok",
                "import_ok": False,
                "primary_ran": False,
                "triton_launches": 0,
                "primary_correct": False,
                "hidden_correct": False,
                "error": f"subprocess_timeout_{timeout_s}s",
                "reward": 0.0,
            }
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("VERIFIER_JSON "):
                return json.loads(line[len("VERIFIER_JSON ") :])
        return {
            "task_id": task_id,
            "split": T.TASK_BY_ID[task_id].split,
            "ast_ok": True,
            "ast_reason": "ok",
            "import_ok": False,
            "primary_ran": False,
            "triton_launches": 0,
            "primary_correct": False,
            "hidden_correct": False,
            "error": f"subprocess_crash(rc={proc.returncode}):{(proc.stderr or proc.stdout)[-240:]}",
            "reward": 0.0,
        }


def calibrate_hardware_and_baselines(out_path: Path, bench_iters: int = 20) -> dict[str, Any]:
    """Measure live GPU HBM bandwidth, PyTorch eager, torch.compile, and verify 12/12 train Triton refs."""
    device = _require_real_cuda()
    timer = CudaL2FlushedTimer(device)
    hw = measure_empirical_hbm_gbs(device, timer)
    hbm_gbs = hw["empirical_hbm_gbs"]
    print(f"[calibrate] GPU={hw['gpu_name']} CC={hw['compute_capability']} empirical_hbm={hbm_gbs:.2f} GB/s", flush=True)

    task_baselines: dict[str, dict[str, Any]] = {}
    for task in T.ALL_TASKS:
        inputs = task.make_inputs_fn(task.primary_shape, device, 101, 1.0)
        with torch.no_grad():
            eager_stats = timer.bench_ms(lambda: task.ref_fn(*inputs), warmup=5, iters=bench_iters)

        # torch.compile baseline
        compile_stats = None
        compile_err = None
        try:
            torch._dynamo.reset()
            compiled_fn = torch.compile(task.ref_fn, mode="default")
            with torch.no_grad():
                _ = compiled_fn(*inputs)
                torch.cuda.synchronize()
                compile_stats = timer.bench_ms(lambda: compiled_fn(*inputs), warmup=5, iters=bench_iters)
        except Exception as exc:  # noqa: BLE001
            compile_err = f"{type(exc).__name__}: {exc}"

        min_bytes = float(task.min_hbm_bytes_fn(task.primary_shape))
        t_sol_ms = (min_bytes / (hbm_gbs * 1e9)) * 1e3
        eager_p50 = eager_stats["p50_ms"]
        comp_p50 = compile_stats["p50_ms"] if compile_stats else None
        entry: dict[str, Any] = {
            "task_id": task.task_id,
            "split": task.split,
            "primary_shape": list(task.primary_shape),
            "min_hbm_bytes": int(min_bytes),
            "t_sol_ms": round(t_sol_ms, 5),
            "eager_p50_ms": round(eager_p50, 5),
            "eager_p95_ms": round(eager_stats["p95_ms"], 5),
            "eager_roofline_pct": round(100.0 * t_sol_ms / max(eager_p50, 1e-6), 2),
            "compile_p50_ms": round(comp_p50, 5) if comp_p50 else None,
            "compile_p95_ms": round(compile_stats["p95_ms"], 5) if compile_stats else None,
            "compile_roofline_pct": round(100.0 * t_sol_ms / max(comp_p50, 1e-6), 2) if comp_p50 else None,
            "compile_error": compile_err,
        }
        task_baselines[task.task_id] = entry
        print(
            f"  [baseline] {task.task_id:30s} eager={eager_p50:.4f}ms ({entry['eager_roofline_pct']:5.1f}% roof) "
            f"compile={comp_p50:.4f}ms ({entry['compile_roofline_pct']:5.1f}% roof)"
            if comp_p50
            else f"  [baseline] {task.task_id:30s} eager={eager_p50:.4f}ms compile=ERR({compile_err})",
            flush=True,
        )
        del inputs
        gc.collect()
        torch.cuda.empty_cache()

    # Verify all 12/12 curated SFT train Triton references in isolated subprocesses!
    train_ref_verifications: dict[str, dict[str, Any]] = {}
    for task in T.TRAIN_TASKS:
        assert task.reference_triton_code is not None
        base = task_baselines[task.task_id]
        vr = verify_candidate_subprocess(
            task_id=task.task_id,
            code=task.reference_triton_code,
            empirical_hbm_gbs=hbm_gbs,
            eager_p50_ms=base["eager_p50_ms"],
            compile_p50_ms=base["compile_p50_ms"],
            bench_iters=bench_iters,
        )
        train_ref_verifications[task.task_id] = vr
        print(
            f"  [sft_ref]  {task.task_id:30s} hidden_ok={vr['hidden_correct']} "
            f"speedup_eager={vr.get('speedup_vs_eager')}x roof={vr.get('roofline_pct')}% reward={vr['reward']} err={vr.get('error')}",
            flush=True,
        )
        if not vr["hidden_correct"]:
            raise RuntimeError(f"Curated train Triton reference FAILED live verification for {task.task_id}: {vr}")

    payload = {
        "hardware": hw,
        "baselines": task_baselines,
        "train_ref_verifications": train_ref_verifications,
        "calibrated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Live-silicon Triton kernel verifier")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--calibrate-out", type=str, default=None)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--code-file", type=str, default=None)
    parser.add_argument("--empirical-hbm-gbs", type=float, default=300.0)
    parser.add_argument("--eager-p50-ms", type=float, default=None)
    parser.add_argument("--compile-p50-ms", type=float, default=None)
    parser.add_argument("--bench-iters", type=int, default=20)
    args = parser.parse_args()

    if args.calibrate_out:
        calibrate_hardware_and_baselines(Path(args.calibrate_out), bench_iters=args.bench_iters)
        return
    if args.single:
        assert args.task_id and args.code_file
        res = evaluate_single_in_process(
            task_id=args.task_id,
            code_path=Path(args.code_file),
            empirical_hbm_gbs=args.empirical_hbm_gbs,
            eager_p50_ms=args.eager_p50_ms,
            compile_p50_ms=args.compile_p50_ms,
            bench_iters=args.bench_iters,
        )
        print("VERIFIER_JSON " + json.dumps(res), flush=True)
        return
    parser.error("Pass either --single or --calibrate-out")


if __name__ == "__main__":
    main()
