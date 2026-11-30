"""Evaluate the entire ladder in one Colab execution, one process per candidate."""

import argparse
import ast
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

from tasks_ladder import TASK_BY_ID

MIB = 1024 ** 2
GPU_CHECKS = {
    "A-L2": (("bf16", 173), ("fp32", 391), ("ignored", 587)),
    "A-L3": (("standard", 173), ("softcap", 391), ("boundary", 587)),
    "A-L4": (("mixed", 173), ("extreme", 391), ("rollback", 587)),
    "A-L5": (("standard", 173), ("saturation", 391), ("cancellation", 587)),
}
CANDIDATE_TIMEOUT = 150


def _require_real_cuda():
    """Fail closed on CPU, simulated devices, and GPUs outside a Colab L4 VM."""
    if not any(os.environ.get(name) for name in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION")):
        raise RuntimeError("Colab runtime markers are required")
    if importlib.util.find_spec("google.colab") is None:
        raise RuntimeError("Colab runtime package is required")
    if os.environ.get("TRITON_INTERPRET", "").lower() not in {"", "0", "false", "no", "off"}:
        raise RuntimeError("Triton interpreter is forbidden")
    import torch
    import triton

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("Native CUDA is required")
    fields = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
         "--format=csv,noheader,nounits"], text=True, timeout=15,
    ).strip().splitlines()
    if len(fields) != 1:
        raise RuntimeError("An exclusive single-GPU Colab runtime is required")
    name, driver, memory, capability = (field.strip() for field in fields[0].split(","))
    target = triton.runtime.driver.active.get_current_target()
    if (name != "NVIDIA L4" or torch.cuda.get_device_name(0) != name
            or torch.cuda.get_device_capability(0) != (8, 9) or capability != "8.9"
            or target.backend != "cuda" or target.arch != 89):
        raise RuntimeError("NVIDIA L4, CUDA compute capability 8.9, is required")
    torch.empty(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"name": name, "driver": driver, "memory_mib": int(memory),
            "compute_capability": capability, "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "triton": triton.__version__, "source": "Google Colab"}


def checked_source(path):
    """Keep candidate dependencies within the frozen submission contract."""
    source = path.read_text()
    tree = ast.parse(source)
    allowed = {"torch", "triton", "math", "__future__"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""] if node.level == 0 else [""]
        else:
            continue
        if any(module.split(".")[0] not in allowed for module in modules):
            raise ValueError("Candidate imports a dependency outside the task contract")
    return source


def load(path):
    checked_source(path)
    spec = importlib.util.spec_from_file_location("ladder_candidate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ce_fixture(torch, case, seed):
    torch.manual_seed(seed)
    dtype = torch.bfloat16 if case != "fp32" else torch.float32
    logits = torch.randn((2048, 32768), device="cuda").mul_(4).to(dtype)
    targets = torch.randint(0, 32768, (2048,), device="cuda")
    targets[::13] = -100
    targets[1:4] = torch.tensor([0, 16384, 32767], device="cuda")
    if case == "fp32":
        logits[::7].add_(8000)
        logits[1:5, ::521] = 250
        logits[16:32, 123] = -190
    if case == "ignored":
        targets.fill_(-100)
    return logits, targets


def ce_baseline(torch, logits, targets):
    with torch.enable_grad():
        x = logits.detach().float().requires_grad_()
        loss = torch.nn.functional.cross_entropy(x, targets, ignore_index=-100, label_smoothing=0.1)
        grad, = torch.autograd.grad(loss, x)
    return loss.detach(), grad.to(logits.dtype)


def attn_fixture(torch, case, seed):
    torch.manual_seed(seed)
    def sample(heads):
        return torch.randn((2, heads, 1537, 64), device="cuda", dtype=torch.float16)
    q, k, v = sample(8), sample(2), sample(2)
    if case == "softcap":
        q.mul_(19)
        k.mul_(9)
        v.mul_(2)
    if case == "boundary":
        q[:, :, 127:130].mul_(10)
        k[:, :, 1535:].mul_(20)
        v[:, :, [0, 127, 128, 1409, 1536], :].mul_(8)
    return q, k, v


def attn_baseline(torch, q, k, v):
    p = torch.arange(q.shape[-2], device=q.device)
    distance = p[:, None] - p[None, :]
    invalid = (distance < 0) | (distance >= 128)
    k = k.float().repeat_interleave(4, dim=1)
    v = v.float().repeat_interleave(4, dim=1)
    scores = (q.float() @ k.transpose(-1, -2)) * (1 / math.sqrt(q.shape[-1]) / 30)
    scores.tanh_().mul_(30).masked_fill_(invalid, -math.inf)
    return (scores.softmax(dim=-1) @ v).half()


def delta_fixture(torch, case, seed):
    torch.manual_seed(seed)
    def randn(*shape):
        return torch.randn(shape, device="cuda")
    B, K, H, D = 16, 16, 8, 64
    S = randn(B, H, D, D) * 0.25
    q, k, v = (randn(B, K, H, D) for _ in range(3))
    g = -torch.rand((B, K, H), device="cuda") * 0.8
    beta = torch.rand((B, K, H), device="cuda")
    lengths = torch.arange(B, device="cuda", dtype=torch.int32)
    lengths[-1] = K
    if case == "mixed":
        g[1::3, ::3, :] = -12
    elif case == "extreme":
        g[..., ::2] = -12
        lengths[1] = 15
        lengths[2::2] = K
        k[:, ::5] = 0
        q[:, 1::5] *= 1e-14
        beta[:, 1::2, ::2] = 1
        S.mul_(4)
    elif case == "rollback":
        lengths.zero_()
    return S, q, k, v, g, beta, lengths


def delta_baseline(torch, S0, q, k, v, g, beta, lengths):
    q = torch.nn.functional.normalize(q, dim=-1, eps=1e-12)
    k = torch.nn.functional.normalize(k, dim=-1, eps=1e-12)
    state = S0.clone()
    snapshots = [state]
    outputs = []
    for t in range(q.shape[1]):
        key = k[:, t].unsqueeze(-1)
        past = g[:, t, :, None, None].exp() * state
        correction = beta[:, t, :, None, None] * (
            v[:, t].unsqueeze(-1) - past.transpose(-1, -2) @ key
        )
        state = past + key @ correction.transpose(-1, -2)
        snapshots.append(state.clone())
        output = (state.transpose(-1, -2) @ q[:, t].unsqueeze(-1)).squeeze(-1) / 8
        outputs.append(output)
    outs = torch.stack(outputs, dim=1)
    valid = torch.arange(q.shape[1], device=q.device)[None, :] < lengths[:, None]
    states = torch.stack(snapshots, dim=1)
    return (outs.masked_fill(~valid[:, :, None, None], 0),
            states[torch.arange(len(S0), device=q.device), lengths.long()])


def swiglu_fixture(torch, case, seed):
    torch.manual_seed(seed)
    x = torch.randn((1027, 2048), device="cuda", dtype=torch.float16) * 0.3
    def weights():
        w = torch.randint(-128, 128, (2048, 2048), device="cuda", dtype=torch.int8)
        s = torch.rand((2048, 64), device="cuda", dtype=torch.float16) * 0.003
        return w, s
    gate, sg = weights()
    up, su = weights()
    if case == "saturation":
        x[::23].mul_(5)
        gate[:, ::17] = -128
        up[:, ::19] = 127
        sg[:, ::3] = 0
        su[:, ::7] *= 3
    if case == "cancellation":
        x[:, 1::2] = x[:, ::2]
        gate[:, ::2].clamp_(-127, 127)
        gate[:, 1::2] = -gate[:, ::2]
        sg[1::2] = 0
        gate[::7, -1] = 127
    return x, gate, sg, up, su


def dequant(torch, weight, scale):
    rows, cols = weight.shape
    return (weight.view(rows, cols // 32, 32).half() * scale.unsqueeze(-1)).reshape(rows, cols)


def swiglu_baseline(torch, x, gate, sg, up, su):
    gate_f32 = x.float() @ dequant(torch, gate, sg).float().T
    up_f32 = x.float() @ dequant(torch, up, su).float().T
    return (torch.nn.functional.silu(gate_f32) * up_f32).half()


def swiglu_perf(torch, x, gate, sg, up, su):
    # GEMM produces half results in this eager throughput baseline.
    gate_value = x @ dequant(torch, gate, sg).T
    up_value = x @ dequant(torch, up, su).T
    return torch.nn.functional.silu(gate_value) * up_value


def ce_perf(torch, logits, targets):
    # Use the native dtype for the eager throughput baseline.
    with torch.enable_grad():
        x = logits.detach().requires_grad_()
        loss = torch.nn.functional.cross_entropy(x, targets, ignore_index=-100, label_smoothing=0.1)
        grad, = torch.autograd.grad(loss, x)
    return loss.detach(), grad


GPU_TASKS = {
    "A-L2": (ce_fixture, ce_baseline, ce_perf),
    "A-L3": (attn_fixture, attn_baseline, attn_baseline),
    "A-L4": (delta_fixture, delta_baseline, delta_baseline),
    "A-L5": (swiglu_fixture, swiglu_baseline, swiglu_perf),
}


def close(torch, actual, expected, atol, rtol=0):
    if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
            or actual.dtype != expected.dtype or actual.device != expected.device
            or not actual.is_contiguous()):
        raise AssertionError("Output shape, dtype, device or contiguity does not match")
    if not torch.equal(actual.isnan(), expected.isnan()):
        raise AssertionError("NaN placement does not match the oracle")
    if not torch.equal(actual.isfinite(), expected.isfinite()):
        raise AssertionError("Nonfinite placements do not match the oracle")
    finite = expected.isfinite()
    diff = (actual[finite].float() - expected[finite].float()).abs()
    scale = expected[finite].float().abs()
    max_error = float(diff.max()) if diff.numel() else 0.0
    return {"max_abs_error": max_error, "within_tolerance": bool((diff <= atol + rtol * scale).all())}


def measure(torch, triton, call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return {"milliseconds": float(triton.testing.do_bench(call, warmup=25, rep=100, return_mode="median")),
            "peak_allocated_bytes": int(peak), "incremental_peak_bytes": int(peak - base)}


def launch_structure(torch, call, path):
    tree = ast.parse(path.read_text())
    jits = {
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        and any(re.search(r"\b(?:triton\.)?jit\b", ast.unparse(decorator))
                for decorator in node.decorator_list)
    }
    if not jits:
        return {"jit_functions": 0, "triton_launches": 0, "cuda_kernel_launches": 0}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        result = call()
        torch.cuda.synchronize()
    del result
    events = [event.name for event in profiler.events()
              if event.device_type == torch.autograd.DeviceType.CUDA
              and not event.name.startswith(("Memcpy", "Memset"))]
    return {"jit_functions": len(jits), "triton_launches": sum(
        any(name in event for name in jits) for event in events), "cuda_kernel_launches": len(events)}


def gpu_eval(case_id, candidate_path=None):
    _require_real_cuda()
    import torch
    import triton.testing

    task_id = case_id[:4]
    fixture, oracle, baseline = GPU_TASKS[task_id]
    fit = GPU_CHECKS[task_id]
    module = load(candidate_path) if candidate_path else None
    fn = getattr(module, TASK_BY_ID[case_id].entrypoints[0]) if module else None
    observed = []
    for case, seed in fit:
        inputs = fixture(torch, case, seed)
        expected = oracle(torch, *inputs)
        if not fn:
            observed.append({"case": case, "seed": seed, "finite": all(
                bool(x.isfinite().all()) for x in (expected if isinstance(expected, tuple) else (expected,))),
                "expected_nan_mean": bool(case == "ignored" and expected[0].isnan())})
            del inputs, expected
            continue
        read_only = inputs[1:] if task_id == "A-L2" else inputs
        untouched = [value.clone() for value in read_only]
        output = fn(*inputs)
        torch.cuda.synchronize()
        invariants = [torch.equal(value, copy)
                      for value, copy in zip(read_only, untouched)]
        if task_id == "A-L2":
            errors = [close(torch, output[i], expected[i], 1e-3) for i in range(2)]
            grad_reference = expected[1].float()
            grad_delta = output[1].float() - grad_reference
            relative_norm = float(grad_delta.norm() / grad_reference.norm().clamp_min(1e-20))
            errors[1]["relative_l2_error"] = relative_norm if math.isfinite(relative_norm) else None
            errors[1]["within_tolerance"] &= relative_norm <= 0.02
            invariants.extend([output[1].data_ptr() == inputs[0].data_ptr(),
                               bool((output[1][inputs[1] == -100] == 0).all())])
        elif task_id == "A-L4":
            errors = [close(torch, output[i], expected[i], 5e-4) for i in range(2)]
            zero = inputs[-1] == 0
            skipped = torch.arange(16, device="cuda")[None, :] >= inputs[-1][:, None]
            invariants.extend([torch.equal(output[1][zero], inputs[0][zero]),
                               bool((output[0][skipped] == 0).all())])
        else:
            atol, rtol = (2e-2, 0) if task_id == "A-L3" else (0.005, 0.003)
            errors = [close(torch, output, expected, atol, rtol)]
        observed.append({"case": case, "seed": seed, "outputs": errors,
                         "invariants_passed": all(invariants),
                         "passed": all(invariants) and all(x["within_tolerance"] for x in errors)})
        del inputs, expected, untouched, output
        if task_id == "A-L2":
            del grad_reference, grad_delta

    all_metrics = []
    for case, seed in fit[:2] if task_id == "A-L2" else fit[:1]:
        inputs = fixture(torch, case, seed)
        if task_id == "A-L2":
            original = inputs[0]
            restored = torch.empty_like(original)
            def base_call():
                restored.copy_(original)
                return baseline(torch, restored, *inputs[1:])
            def score_call():
                restored.copy_(original)
                return fn(restored, *inputs[1:])
            def profiled_call():
                return fn(restored, *inputs[1:])
        else:
            def base_call():
                return baseline(torch, *inputs)
            def score_call():
                return fn(*inputs)
            profiled_call = score_call
        base_metrics = measure(torch, triton, base_call)
        metrics = {"case": case, "baseline": base_metrics}
        if fn:
            candidate_metrics = measure(torch, triton, score_call)
            metrics.update({"candidate": candidate_metrics,
                            "speedup": base_metrics["milliseconds"] / candidate_metrics["milliseconds"],
                            "peak_bytes_saved": (base_metrics["incremental_peak_bytes"]
                                                 - candidate_metrics["incremental_peak_bytes"])})
        all_metrics.append(metrics)

    if not fn:
        return {"fixtures": observed, "measurements": all_metrics}
    if task_id == "A-L2":
        restored.copy_(original)
    structure = launch_structure(torch, profiled_call, candidate_path)
    limit = {"A-L2": 16, "A-L3": 16, "A-L4": 5, "A-L5": 8}[task_id] * MIB
    structure_pass = (structure["triton_launches"] > 0
                      and (task_id not in {"A-L4", "A-L5"} or structure["cuda_kernel_launches"] == 1)
                      and all(m["candidate"]["incremental_peak_bytes"] < limit for m in all_metrics))
    passed = structure_pass and all(record["passed"] for record in observed)
    return {"passed": passed, "compiled": structure["triton_launches"] > 0, "numerical_pass": all(record["passed"] for record in observed),
            "structure_pass": structure_pass, "structure": structure,
            "incremental_peak_limit_bytes": limit, "fixtures": observed,
            "measurements": all_metrics,
            "performance_pass": passed and all(m["speedup"] >= 1.05 and m["peak_bytes_saved"] > 0
                                               for m in all_metrics)}


def child(case, candidate, output):
    try:
        if case.startswith("A-"):
            report = gpu_eval(case, candidate)
        else:
            from rl_oracle import evaluate
            report = evaluate(case, load(candidate))
    except Exception as exc:
        if not candidate:
            raise
        if isinstance(exc, AssertionError):
            stage = "contract_violation"
        elif "triton" in type(exc).__module__:
            stage = "triton_error"
        else:
            stage = "execution_error"
        report = {"passed": False, "failure_stage": stage, "exception": type(exc).__name__,
                  "diagnostic": str(exc)[-2200:]}
        traceback.print_exc()
    output.write_text(json.dumps(report, allow_nan=False))


def subprocess_case(case, candidate, output):
    output.unlink(missing_ok=True)
    argv = [sys.executable, str(Path(__file__).resolve()), "--child", case, "--output", str(output)]
    if candidate:
        argv += ["--candidate", str(candidate.resolve())]
    keep = {"PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "CUDA_VISIBLE_DEVICES",
            "COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "LANG", "LC_ALL"}
    env = {name: value for name, value in os.environ.items() if name in keep}
    with TemporaryDirectory(prefix="ladder-kernel-") as work:
        env.update({"HOME": work, "TMPDIR": work, "XDG_CACHE_HOME": work,
                    "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "TRITON_KERNEL_DUMP": "0", "TRITON_CACHE_DIR": str(Path(work) / "triton")})
        if case.startswith("B-"):
            env["CUDA_VISIBLE_DEVICES"] = ""
        try:
            process = subprocess.Popen(argv, cwd=work, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, start_new_session=True)
            try:
                stdout, stderr = process.communicate(timeout=CANDIDATE_TIMEOUT)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
                return {"passed": False, "failure_stage": "evaluation_timeout"}
            if process.returncode != 0 or not output.exists():
                if not candidate:
                    raise RuntimeError(stderr.decode(errors="replace")[-2200:])
                return {"passed": False, "failure_stage": "worker_exit",
                        "worker_returncode": process.returncode}
            report = json.loads(output.read_text())
            output.unlink()
            return report
        finally:
            if "process" in locals() and process.poll() is None:
                process.kill()
                process.wait()


def batch(manifest, dest):
    targets = json.loads(manifest.read_text())
    cuda_cases = ("A-L2", "A-L3", "A-L4", "A-L5") if any(
        row["case"].startswith("A-") for row in targets) else ()
    hardware = _require_real_cuda() if cuda_cases else None
    if hardware:
        print(json.dumps(hardware), flush=True)
    elif (not any(os.environ.get(name) for name in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION"))
          or importlib.util.find_spec("google.colab") is None):
        raise RuntimeError("Reinforcement learning evaluation requires Google Colab")
    dest.mkdir(parents=True, exist_ok=True)
    baselines = {}
    cuda, rl = [], []
    scratch_result = dest / "worker.json"
    for case in cuda_cases:
        valid_id = "A-L5-boring" if case == "A-L5" else case
        baselines[case] = subprocess_case(valid_id, None, scratch_result)
        print(f"Baseline {case} measured", flush=True)

    def write_reports():
        if cuda_cases:
            (dest / "cuda_l4_oracle.json").write_text(json.dumps({
                "status": "measured", "hardware": hardware, "baselines": baselines,
                "candidates": cuda,
            }, indent=2, allow_nan=False) + "\n")
        (dest / "rl_oracle.json").write_text(json.dumps({
            "status": "measured", "runtime": "PyTorch CPU on Google Colab", "candidates": rl,
        }, indent=2, allow_nan=False) + "\n")

    write_reports()
    for index, item in enumerate(targets, 1):
        case = item["case"]
        path = item.get("path")
        start = time.monotonic()
        if path:
            candidate = manifest.parent / path
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != item["candidate_sha256"]:
                raise RuntimeError(f"Candidate bytes changed during the batch for {case}")
            report = subprocess_case(case, candidate, scratch_result)
        elif item["status"] == "no_implementation":
            report = {"passed": False, "failure_stage": "no_implementation"}
        else:
            continue
        report.update({"case": case, "model": item["model"],
                       "candidate_sha256": item.get("candidate_sha256"),
                       "evaluation_seconds": round(time.monotonic() - start, 3)})
        (cuda if case.startswith("A-") else rl).append(report)
        write_reports()
        print(f"{index}/{len(targets)} {item['model']} {case} passed={report['passed']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--child", choices=[task for task in TASK_BY_ID])
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.candidate, args.output)
    else:
        batch(args.manifest, args.output)


if __name__ == "__main__":
    main()
