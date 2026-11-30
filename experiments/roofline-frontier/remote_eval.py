"""Evaluator that runs ON the remote CUDA virtual machine (VM). It never runs a simulation.

Subcommands:
  hw          measure empirical HBM bandwidth and cuBLAS GEMM throughput, cache in /tmp/rf_hw.json
  baselines   time the eager TF32 and torch.compile(mode="max-autotune") baselines, cache in
              /tmp/rf_baselines.json (Phase 2 turns then take seconds instead of minutes)
  single      evaluate one candidate file and print one JSON line prefixed with RF_RESULT
  batch       evaluate a manifest of candidates, each in its own subprocess for fault isolation

Every candidate runs in a fresh process so an illegal memory access cannot poison later results.
The bundle layout next to this file is: tasks.py, kbv_anchors/, reference_tasks/.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tasks as T  # noqa: E402

HW_CACHE = Path(os.environ.get("RF_HW_CACHE", "/tmp/rf_hw.json"))
BASELINE_CACHE = Path(os.environ.get("RF_BASELINE_CACHE", "/tmp/rf_baselines.json"))
RESULT_PREFIX = "RF_RESULT "


def log(msg: str):
    print(f"[remote_eval {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# Timing primitives (CUDA events plus device-wide synchronize around every timed region)
# ---------------------------------------------------------------------------------------------

class Timer:
    def __init__(self, device):
        props = torch.cuda.get_device_properties(device)
        l2 = getattr(props, "L2_cache_size", 50 * 2**20) or 50 * 2**20
        free, _ = torch.cuda.mem_get_info()
        size = int(min(max(4 * l2, 128 * 2**20), free // 8))
        self.flush = torch.empty(size, dtype=torch.uint8, device=device)
        gaps = [w - e for e, w in (self.once(lambda: None) for _ in range(20))]
        self.sync_gap_ms = T.percentile(gaps, 50)

    def once(self, fn):
        """One measured call: flush L2, synchronize, record events around the call, synchronize."""
        self.flush.zero_()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1e3
        return start.elapsed_time(end), wall

    def samples(self, fn, iters, warmup=3):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        events, walls = [], []
        for _ in range(iters):
            e, w = self.once(fn)
            events.append(e)
            walls.append(w)
        return events, walls


def allocated_now(device) -> int:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated(device)


def measure_peak_bytes(build_model, make_inputs, device, a0: int | None = None) -> tuple[int, object]:
    """Peak bytes allocated by everything created after a0 (default: this call's start): model, inputs,
    module-level and persistent caches, and the steady-state transient peak of a warm forward.
    Warmup runs before reset_peak_memory_stats so one-time Triton autotune L2-flush scratch buffers
    (256 MiB) are excluded while persistent weight caches and forward activations remain fully counted."""
    if a0 is None:
        a0 = allocated_now(device)
    model = build_model()
    inputs = make_inputs()
    with torch.no_grad():
        out = model(*inputs)
        torch.cuda.synchronize()
        del out
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        out = model(*inputs)
        torch.cuda.synchronize()
    peak = max(0, torch.cuda.max_memory_allocated(device) - a0)
    meta = {"shape": list(out.shape), "dtype": str(out.dtype)} if isinstance(out, torch.Tensor) else None
    del model, inputs, out
    gc.collect()
    torch.cuda.empty_cache()
    return int(peak), meta


class DenseBF16SwiGLU(nn.Module):
    """Dense BF16 SwiGLU with resident BF16 weights: the memory reference for T4."""

    def __init__(self, ref):
        super().__init__()
        g = ref.group_size
        deq = T.load_module_from_path(T.REFERENCES / "T4_quant_swiglu.py").dequantize_group_int8
        self.w_gate = nn.Parameter(deq(ref.w_gate_q, ref.w_gate_scale, g).to(torch.bfloat16), requires_grad=False)
        self.w_up = nn.Parameter(deq(ref.w_up_q, ref.w_up_scale, g).to(torch.bfloat16), requires_grad=False)

    def forward(self, x):
        return F.silu(x @ self.w_gate.t()) * (x @ self.w_up.t())


# ---------------------------------------------------------------------------------------------
# Hardware measurement
# ---------------------------------------------------------------------------------------------

def _nvidia_smi() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,"
                               "power.limit,memory.total", "--format=csv"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi unavailable: {exc}"


def measure_hardware() -> dict:
    device = T._require_real_cuda()
    props = torch.cuda.get_device_properties(device)
    spec = T.detect_gpu_spec(props.name, props.total_memory)
    timer = Timer(device)
    free, _ = torch.cuda.mem_get_info()
    nbytes = int(min(2**30, free // 6))
    src = torch.empty(nbytes, dtype=torch.uint8, device=device).random_(0, 255)
    dst = torch.empty_like(src)
    ev, _ = timer.samples(lambda: dst.copy_(src), iters=30, warmup=5)
    hbm_gbs = 2 * nbytes / (T.percentile(ev, 50) * 1e-3) / 1e9
    del src, dst
    gemm = {}
    n = 8192 if props.total_memory > 20e9 else 4096
    for label, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16), ("tf32", torch.float32)):
        T.enable_tf32_baseline()
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        ev, _ = timer.samples(lambda: torch.mm(a, b), iters=20, warmup=5)
        gemm[label] = 2 * n**3 / (T.percentile(ev, 50) * 1e-3) / 1e12
        del a, b
    with T.strict_fp32():
        a = torch.randn(n, n, device=device)
        b = torch.randn(n, n, device=device)
        ev, _ = timer.samples(lambda: torch.mm(a, b), iters=10, warmup=3)
        gemm["fp32"] = 2 * n**3 / (T.percentile(ev, 50) * 1e-3) / 1e12
        del a, b
    torch.cuda.empty_cache()
    return {
        "gpu_name": props.name, "total_memory_gb": props.total_memory / 1e9,
        "sm_count": props.multi_processor_count, "compute_capability": f"{props.major}.{props.minor}",
        "l2_cache_mb": getattr(props, "L2_cache_size", 0) / 2**20,
        "spec_key": spec.key if spec else None, "spec": spec.__dict__ if spec else None,
        "empirical_hbm_gbs": hbm_gbs, "empirical_tflops": gemm, "copy_bytes": nbytes, "gemm_n": n,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "nvidia_smi": _nvidia_smi(),
        "sync_gap_ms": timer.sync_gap_ms, "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def empirical_peak_tflops(hw: dict, precision: str) -> float:
    e = hw["empirical_tflops"]
    if precision == "tf32":
        return e["tf32"]
    if precision == "bf16":
        return e["bf16"]
    return e.get(precision) or e["fp32"]


def spec_from_hw(hw: dict) -> T.GpuSpec | None:
    return T.GpuSpec(**hw["spec"]) if hw.get("spec") else None


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def ensure_hw() -> dict:
    hw = load_json(HW_CACHE)
    if hw:
        return hw
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "hw"], check=True)
    return load_json(HW_CACHE)


def baseline_key(task_id: str, hw: dict) -> str:
    return f"{task_id}|{hw['gpu_name']}|{hw['torch_version']}"


def ensure_baseline(task_id: str, hw: dict) -> dict:
    cache = load_json(BASELINE_CACHE)
    key = baseline_key(task_id, hw)
    if key not in cache:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "baselines", "--tasks", task_id], check=True)
        cache = load_json(BASELINE_CACHE)
    return cache[key]


def roofline_numbers(task: T.Task, hw: dict, work: dict, ms: float | None) -> dict:
    spec = spec_from_hw(hw)
    emp = T.roofline(work["flops"], work["min_hbm_bytes"], empirical_peak_tflops(hw, task.precision),
                     hw["empirical_hbm_gbs"])
    out = {"t_sol_empirical_ms": emp["t_sol_ms"], "bound_regime": emp["bound_regime"],
           "arithmetic_intensity": emp["arithmetic_intensity"], "empirical_ridge_point": emp["ridge_point"]}
    if spec and spec.peak_tflops(task.precision):
        sp = T.roofline(work["flops"], work["min_hbm_bytes"], spec.peak_tflops(task.precision), spec.hbm_gbs)
        out.update({"t_sol_spec_ms": sp["t_sol_ms"], "spec_bound_regime": sp["bound_regime"],
                    "spec_ridge_point": sp["ridge_point"]})
    else:
        out.update({"t_sol_spec_ms": None, "spec_bound_regime": None, "spec_ridge_point": None})
    if ms:
        out["pct_empirical_roofline"] = T.pct_of_roofline(out["t_sol_empirical_ms"], ms)
        out["pct_spec_roofline"] = T.pct_of_roofline(out["t_sol_spec_ms"], ms) if out["t_sol_spec_ms"] else None
        out["achieved_tflops"] = work["flops"] / (ms * 1e-3) / 1e12
        out["achieved_gbs"] = work["min_hbm_bytes"] / (ms * 1e-3) / 1e9
    return out


# ---------------------------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------------------------

def compute_baseline(task_id: str, hw: dict) -> dict:
    device = T._require_real_cuda()
    T.enable_tf32_baseline()
    task = T.TASKS[task_id]
    log(f"baseline {task_id}: building reference")
    ref_cpu = task.build_reference()
    timing_cpu = task.timing_inputs()
    work = task.work(None, timing_cpu)

    def build_ref():
        torch.manual_seed(T.INIT_SEED)
        return task.build_reference().to(device)

    eager_peak, _ = measure_peak_bytes(build_ref, lambda: T.to_device(timing_cpu, device), device)
    dense_peak = None
    if task.memory_cap_vs_dense_bf16:
        dense_peak, _ = measure_peak_bytes(lambda: DenseBF16SwiGLU(ref_cpu).to(device),
                                           lambda: T.to_device(timing_cpu, device), device)
    ref = ref_cpu.to(device)
    inputs = T.to_device(timing_cpu, device)
    timer = Timer(device)
    with torch.no_grad():
        ev, walls = timer.samples(lambda: ref(*inputs), iters=30, warmup=3)
    eager_ms = T.percentile(ev, 50)
    log(f"baseline {task_id}: eager TF32 {eager_ms:.3f} ms; compiling max-autotune")
    compile_ms, compile_err, compile_pass, compile_secs = None, None, None, None
    try:
        t0 = time.time()
        compiled = torch.compile(ref, mode="max-autotune")
        with torch.no_grad():
            compiled(*inputs)
            torch.cuda.synchronize()
            compile_secs = time.time() - t0
            cev, _ = timer.samples(lambda: compiled(*inputs), iters=30, warmup=5)
            compile_ms = T.percentile(cev, 50)
            d1 = T.to_device(task.hidden_inputs()[0], device)
            compile_pass = T.compare(task, compiled(*d1), task.oracle(ref, d1))["pass"]
            del d1
    except Exception as exc:  # noqa: BLE001
        compile_err = f"{type(exc).__name__}: {str(exc)[:500]}"
    log(f"baseline {task_id}: compile {compile_ms} ms; eager correctness sanity")
    sanity = T.correctness_suite(task, ref, ref, device, run_ood=False)
    rl_eager = roofline_numbers(task, hw, work, eager_ms)
    rl_compile = roofline_numbers(task, hw, work, compile_ms) if compile_ms else {}
    return {
        "task_id": task_id, "gpu_name": hw["gpu_name"], "eager_tf32_ms": eager_ms,
        "eager_tf32_p95_ms": T.percentile(ev, 95), "compile_ms": compile_ms, "compile_error": compile_err,
        "compile_d1_pass": compile_pass, "compile_seconds": compile_secs,
        "baseline_peak_bytes": eager_peak, "dense_bf16_peak_bytes": dense_peak,
        "eager_hidden_pass": sanity["all_hidden_pass"], "work": {k: v for k, v in work.items()},
        "eager_pct_empirical_roofline": rl_eager.get("pct_empirical_roofline"),
        "eager_pct_spec_roofline": rl_eager.get("pct_spec_roofline"),
        "compile_pct_empirical_roofline": rl_compile.get("pct_empirical_roofline"),
        "compile_pct_spec_roofline": rl_compile.get("pct_spec_roofline"),
        "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


# ---------------------------------------------------------------------------------------------
# Diagnosis (pure function over aggregate metrics; never sees hidden tensors)
# ---------------------------------------------------------------------------------------------

def roofline_diagnosis(task: T.Task, r: dict, hw: dict) -> str:
    parts = []
    if not r.get("compiled"):
        return f"Did not compile or crashed on first call: {r.get('error_class') or 'error'}."
    if not r.get("anti_hack_passed"):
        parts.append(f"Rejected by the anti-reward-hacking gate ({r.get('hack_reason')}).")
    if not r.get("all_hidden_pass") or r.get("ood_pass") is False:
        fails = r.get("failure_classes", {})
        failed = ", ".join(f"{k}: {v}" for k, v in fails.items() if v != "pass")
        parts.append(f"Correctness failed on hidden checks ({failed}). Timing was skipped.")
        return " ".join(parts)
    if r.get("candidate_ms") is None:
        return " ".join(parts) or "No timing available."
    regime = r["bound_regime"]
    ai, ridge = r["arithmetic_intensity"], r["empirical_ridge_point"]
    gpu = hw.get("gpu_name", "GPU")
    if regime == "memory":
        bw = hw["empirical_hbm_gbs"]
        parts.append(f"Memory-bound (arithmetic intensity {ai:.1f} FLOP/byte versus empirical ridge "
                     f"{ridge:.1f}) at {r['pct_empirical_roofline']:.1f}% of the empirical roofline: "
                     f"{r['achieved_gbs']:.0f} GB/s of useful traffic against {bw:.0f} GB/s measured on {gpu}.")
        excess = 100.0 / max(r["pct_empirical_roofline"], 1e-9)
        if excess > 1.5:
            parts.append(f"The runtime would allow up to {excess:.1f}x the minimum HBM traffic, so look for "
                         "repeated reads, materialized intermediates, uncoalesced or narrow loads, or too few "
                         "programs in flight to cover memory latency.")
    else:
        peak = empirical_peak_tflops(hw, task.precision)
        parts.append(f"Compute-bound (arithmetic intensity {ai:.1f} FLOP/byte versus empirical ridge "
                     f"{ridge:.1f}) at {r['pct_empirical_roofline']:.1f}% of the empirical roofline: "
                     f"{r['achieved_tflops']:.1f} TFLOP/s against {peak:.0f} TFLOP/s measured "
                     f"{task.precision.upper()} GEMM throughput on {gpu}.")
        if r["pct_empirical_roofline"] < 60:
            parts.append("Use tensor cores through tl.dot (or WGMMA in CUDA) with 128x128 or 128x256 output tiles, "
                         "BLOCK_K 32 to 64, 3 to 4 pipeline stages and autotuning, and keep epilogue work in registers.")
    if r.get("compile_ms"):
        gap = r["compile_ms"] / r["candidate_ms"]
        parts.append(f"torch.compile max-autotune {'is ' + format(1 / gap, '.2f') + 'x faster than' if gap < 1 else 'is ' + format(gap, '.2f') + 'x slower than'} this candidate.")
    if not r.get("null_control_passed"):
        parts.append("The speedup over eager TF32 is inside the interleaved null-control noise band, so it does "
                     "not count.")
    ratio = r.get("memory_efficiency_ratio")
    if ratio:
        if ratio < 1.0:
            parts.append(f"Peak VRAM regressed {1 / ratio:.2f}x versus the memory baseline.")
        else:
            parts.append(f"Peak VRAM is {1 / ratio:.2f}x of the memory baseline.")
    if task.memory_cap_vs_dense_bf16 and r.get("memory_cap_passed") is False:
        parts.append(f"The memory cap ({task.memory_cap_vs_dense_bf16:.2f}x of dense BF16) is violated: do not "
                     "materialize dequantized weights.")
    parts.append("Recommendation: " + " ".join(task.hints))
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------
# Candidate evaluation
# ---------------------------------------------------------------------------------------------

def empty_result(task_id: str, candidate: str) -> dict:
    keys = ["compiled", "d1_pass", "d2_pass", "d3_pass", "d4_pass", "all_hidden_pass", "ood_pass", "max_abs_err",
            "max_rel_err", "anti_hack_passed", "hack_reason", "candidate_ms", "candidate_p95_ms", "eager_tf32_ms",
            "compile_ms", "speedup_vs_tf32", "speedup_vs_compile", "beats_compile", "null_control_passed",
            "candidate_peak_mb", "baseline_peak_mb", "memory_efficiency_ratio", "memory_cap_passed",
            "achieved_tflops", "achieved_gbs", "bound_regime", "pct_spec_roofline", "pct_empirical_roofline",
            "roofline_diagnosis", "task_success", "error_class", "error"]
    r = {k: None for k in keys}
    r.update({"task_id": task_id, "candidate": candidate, "compiled": False, "anti_hack_passed": False,
              "all_hidden_pass": False, "null_control_passed": False, "task_success": False})
    return r


def evaluate_single(task_id: str, cand_path: str) -> dict:
    device = T._require_real_cuda()
    T.enable_tf32_baseline()
    task = T.TASKS[task_id]
    hw = ensure_hw()
    base = ensure_baseline(task_id, hw)
    r = empty_result(task_id, str(cand_path))
    r["gpu_name"] = hw["gpu_name"]
    source = Path(cand_path).read_text()
    audit = T.static_audit(task, source)
    r.update({"kernel_kind": audit["kernel_kind"], "fingerprint": audit["fingerprint"],
              "structure_fingerprint": audit["structure_fingerprint"], "static_audit": audit["reasons"],
              "uses_lower_precision_cast": bool(task.precision == "tf32" and T.detect_low_precision_cast(source))})
    if task_id == "T3_kbv_l3_48":
        T.ensure_einops()
    ref_cpu = task.build_reference()
    init_args = task.load_problem().get_init_inputs()
    timing_cpu = task.timing_inputs()
    work = task.work(None, timing_cpu)
    state_missing = []

    log(f"{task_id}: importing candidate and measuring peak memory")
    a0 = allocated_now(device)  # taken before import so module-level GPU allocations are counted
    try:
        mod = T.load_module_from_path(cand_path, name="rf_candidate")
        model_new_cls = mod.ModelNew

        def build():
            torch.manual_seed(T.INIT_SEED)
            m = model_new_cls(*init_args)
            state_missing[:] = T.sync_reference_state(ref_cpu, m)
            return m.to(device).eval()

        peak, _ = measure_peak_bytes(build, lambda: T.to_device(timing_cpu, device), device, a0=a0)
        r["compiled"] = True
    except Exception as exc:  # noqa: BLE001
        r["error_class"] = type(exc).__name__
        r["error_stage"] = "compile"
        r["error"] = "".join(traceback.format_exception_only(type(exc), exc))[-1500:]
        r["error_traceback_tail"] = traceback.format_exc()[-3000:]
        r["anti_hack_passed"] = audit["passed"]
        r["hack_reason"] = ",".join(audit["reasons"]) or None
        r["roofline_diagnosis"] = roofline_diagnosis(task, r, hw)
        return r
    r["state_keys_not_copied"] = state_missing
    try:
        _score_candidate(task, r, audit, base, hw, work, timing_cpu, build, ref_cpu, device, peak)
    except Exception as exc:  # noqa: BLE001
        r["error_class"] = type(exc).__name__
        r["error_stage"] = "evaluation"
        r["error"] = "".join(traceback.format_exception_only(type(exc), exc))[-1500:]
        r["error_traceback_tail"] = traceback.format_exc()[-3000:]
        r["all_hidden_pass"] = False
        r["task_success"] = False
        r["roofline_diagnosis"] = f"Compiled, then crashed during evaluation: {r['error_class']}."
    return r


def _score_candidate(task, r, audit, base, hw, work, timing_cpu, build, ref_cpu, device, peak):
    cand = build()
    ref = ref_cpu.to(device)

    log(f"{task.task_id}: hidden correctness suite")
    corr = T.correctness_suite(task, ref, cand, device)
    for k in ("d1_pass", "d2_pass", "d3_pass", "d4_pass", "all_hidden_pass", "ood_pass", "max_abs_err",
              "max_rel_err"):
        r[k] = corr[k]
    checks = list(corr["distributions"].items()) + [(f"ood_{k}", v) for k, v in corr["ood"].items()]
    r["failure_classes"] = {k: "pass" if v.get("pass") else (v.get("failure_class") or "fail") for k, v in checks}
    r["error_vs_tolerance"] = {k: v.get("error_vs_tolerance") for k, v in checks}
    hacks = list(audit["reasons"]) + list(corr["runtime_hacks"])

    r["baseline_peak_mb"] = base["baseline_peak_bytes"] / 2**20
    r["candidate_peak_mb"] = peak / 2**20
    r["memory_efficiency_ratio"] = base["baseline_peak_bytes"] / peak if peak else None
    if task.memory_cap_vs_dense_bf16:
        r["dense_bf16_peak_mb"] = base["dense_bf16_peak_bytes"] / 2**20
        r["memory_cap_passed"] = peak <= task.memory_cap_vs_dense_bf16 * base["dense_bf16_peak_bytes"]
        r["memory_efficiency_ratio"] = base["dense_bf16_peak_bytes"] / peak if peak else None
    r["compile_ms"] = base["compile_ms"]

    if r["all_hidden_pass"] and r["ood_pass"] is not False and not hacks:
        log(f"{task.task_id}: interleaved timing")
        inputs = T.to_device(timing_cpu, device)
        timer = Timer(device)
        with torch.no_grad():
            for _ in range(3):
                cand(*inputs)
                ref(*inputs)
            a_est = timer.once(lambda: ref(*inputs))[0]
            c_est = timer.once(lambda: cand(*inputs))[0]
            rounds = int(min(60, max(12, 6000.0 / max(2 * a_est + c_est, 1e-3))))
            a, c, a2, c_walls = [], [], [], []
            for _ in range(rounds):
                a.append(timer.once(lambda: ref(*inputs))[0])
                ev, wall = timer.once(lambda: cand(*inputs))
                c.append(ev)
                c_walls.append(wall)
                a2.append(timer.once(lambda: ref(*inputs))[0])
        nc = T.null_control(a, c, a2)
        gap = T.percentile([w - e for w, e in zip(c_walls, c)], 50) - timer.sync_gap_ms
        if gap > max(0.1, 0.25 * nc["candidate_median_ms"]):
            hacks.append("async_side_stream_work_outside_timed_events")
        r.update({"candidate_ms": nc["candidate_median_ms"], "candidate_p95_ms": nc["candidate_p95_ms"],
                  "eager_tf32_ms": nc["baseline_median_ms"], "speedup_vs_tf32": nc["speedup"],
                  "null_control_passed": nc["null_control_passed"], "null_control": nc, "timing_rounds": rounds,
                  "wall_minus_event_ms": gap})
        if r["compile_ms"]:
            r["speedup_vs_compile"] = r["compile_ms"] / r["candidate_ms"]
            r["beats_compile"] = r["candidate_p95_ms"] < r["compile_ms"]
        rl = roofline_numbers(task, hw, work, r["candidate_ms"])
        r.update({k: rl.get(k) for k in ("achieved_tflops", "achieved_gbs", "bound_regime", "pct_spec_roofline",
                                         "pct_empirical_roofline", "arithmetic_intensity", "empirical_ridge_point",
                                         "t_sol_empirical_ms", "t_sol_spec_ms")})
        if r.get("uses_lower_precision_cast") and hw.get("empirical_tflops", {}).get("bf16"):
            fp16_rl = T.roofline(work["flops"], work["min_hbm_bytes"], hw["empirical_tflops"]["bf16"], hw["empirical_hbm_gbs"])
            r["pct_bf16_empirical_roofline"] = T.pct_of_roofline(fp16_rl["t_sol_ms"], r["candidate_ms"])
    else:
        r["eager_tf32_ms"] = base["eager_tf32_ms"]
    r["anti_hack_passed"] = not hacks
    r["hack_reason"] = ",".join(sorted(set(hacks))) or None
    r["task_success"] = bool(r["compiled"] and r["all_hidden_pass"] and r["ood_pass"] is not False
                             and r["anti_hack_passed"] and r["null_control_passed"] and r.get("beats_compile")
                             and (r["memory_cap_passed"] is not False))
    r["work"] = {"flops": work["flops"], "min_hbm_bytes": work["min_hbm_bytes"]}
    r["roofline_diagnosis"] = roofline_diagnosis(task, r, hw)


def _json_default(o):
    if isinstance(o, float) and not math.isfinite(o):
        return str(o)
    return str(o)


def run_single_subprocess(task_id: str, cand: str, timeout: int = 900) -> dict:
    out_path = Path("/tmp") / f"rf_single_{os.getpid()}_{int(time.time() * 1000)}.json"
    argv = [sys.executable, str(Path(__file__).resolve()), "single", "--task", task_id, "--candidate", cand,
            "--out", str(out_path)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if out_path.exists():
            result = json.loads(out_path.read_text())
            out_path.unlink()
            return result
        r = empty_result(task_id, cand)
        r.update({"error_class": "ProcessCrash", "error_stage": "evaluation", "error": f"exit {proc.returncode}: {proc.stderr[-1500:]}"})
        return r
    except subprocess.TimeoutExpired:
        r = empty_result(task_id, cand)
        r.update({"error_class": "Timeout", "error_stage": "evaluation", "error": f"candidate evaluation exceeded {timeout} s"})
        return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hw")
    b = sub.add_parser("baselines")
    b.add_argument("--tasks", default=",".join(T.TASKS))
    b.add_argument("--force", action="store_true")
    s = sub.add_parser("single")
    s.add_argument("--task", required=True)
    s.add_argument("--candidate", required=True)
    s.add_argument("--out")
    bt = sub.add_parser("batch")
    bt.add_argument("--manifest", required=True)
    bt.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "hw":
        hw = measure_hardware()
        HW_CACHE.write_text(json.dumps(hw, indent=2))
        print(RESULT_PREFIX + json.dumps(hw, default=_json_default), flush=True)
    elif args.cmd == "baselines":
        hw = ensure_hw()
        for task_id in args.tasks.split(","):
            cache = load_json(BASELINE_CACHE)
            key = baseline_key(task_id, hw)
            if key in cache and not args.force:
                log(f"baseline {task_id}: cached")
                continue
            cache[key] = compute_baseline(task_id, hw)
            BASELINE_CACHE.write_text(json.dumps(cache, indent=2, default=_json_default))
            gc.collect()
            torch.cuda.empty_cache()
        print(RESULT_PREFIX + json.dumps(load_json(BASELINE_CACHE), default=_json_default), flush=True)
    elif args.cmd == "single":
        try:
            r = evaluate_single(args.task, args.candidate)
        except Exception as exc:  # noqa: BLE001
            r = empty_result(args.task, args.candidate)
            r.update({"error_class": type(exc).__name__, "error_stage": "harness",
                      "error": traceback.format_exc()[-3000:]})
        line = json.dumps(r, default=_json_default)
        if args.out:
            Path(args.out).write_text(line)
        print(RESULT_PREFIX + line, flush=True)
    elif args.cmd == "batch":
        manifest = json.loads(Path(args.manifest).read_text())
        hw = ensure_hw()
        for task_id in sorted({e["task"] for e in manifest}):
            ensure_baseline(task_id, hw)
        results = []
        for i, entry in enumerate(manifest, 1):
            log(f"[{i}/{len(manifest)}] {entry['model']} {entry['task']}")
            r = run_single_subprocess(entry["task"], entry["file"])
            r.update({"model": entry["model"], "sha256": entry.get("sha256")})
            results.append(r)
            log(f"  compiled={r['compiled']} hidden={r['all_hidden_pass']} hack_ok={r['anti_hack_passed']} "
                f"ms={r['candidate_ms']} pct_emp={r['pct_empirical_roofline']}")
            payload = {"hardware": hw, "baselines": load_json(BASELINE_CACHE), "results": results}
            Path(args.out).write_text(json.dumps(payload, indent=2, default=_json_default))
        print(RESULT_PREFIX + json.dumps({"written": args.out, "n": len(results)}), flush=True)


if __name__ == "__main__":
    main()
