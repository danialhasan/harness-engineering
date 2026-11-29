"""Live NVIDIA CUDA GPU Oracle & Roofline Benchmark for Track 1A & Track 1B Triton Kernels.

Enforces Live Silicon First: refuses to emit simulated GPU timings or bandwidths when
`torch.cuda.is_available()` is False, and runs each candidate Triton kernel in an
isolated subprocess so any faulty kernel (illegal memory access / compile abort)
is caught cleanly without crashing the host Colab Jupyter kernel.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict

import torch
import triton


def _require_real_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "LIVE_SILICON_FIRST: torch.cuda.is_available() is False. "
            "Refusing to generate simulated GPU timings or bandwidths. "
            "Run this script on a real NVIDIA CUDA GPU (e.g. Colab L4/T4)."
        )


def _load_module_from_code(source_code: str, prefix: str = "triton_cand"):
    digest = hashlib.sha256(source_code.encode("utf-8")).hexdigest()[:12]
    mod_name = f"_{prefix}_{digest}"
    tmp_path = Path(tempfile.gettempdir()) / f"{mod_name}.py"
    tmp_path.write_text(source_code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, str(tmp_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {tmp_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _bench_cuda_ms(fn, warmup: int = 5, rep: int = 20) -> float:
    _require_real_cuda()
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def _verify_track1a_on_gpu_worker(source_code: str) -> Dict[str, Any]:
    _require_real_cuda()
    device = torch.device("cuda")
    try:
        mod = _load_module_from_code(source_code, "track1a")
        fn = getattr(mod, "fused_residual_rmsnorm")

        torch.manual_seed(42)
        M, D = 4096, 2048
        x = torch.randn(M, D, device=device, dtype=torch.float32)
        res = torch.randn(M, D, device=device, dtype=torch.float32)
        w = torch.randn(D, device=device, dtype=torch.float32)
        eps = 1e-6

        def eager_ref():
            h = x + res
            rms = torch.sqrt(torch.mean(h * h, dim=-1, keepdim=True) + eps)
            return (h / rms) * w, h

        ref_out, ref_h = eager_ref()
        out, h_out = fn(x, res, w, eps=eps)
        torch.cuda.synchronize()

        err_out = float((out - ref_out).abs().max().item())
        err_h = float((h_out - ref_h).abs().max().item())
        max_err = max(err_out, err_h)
        parity_ok = (out.shape == x.shape) and (h_out.shape == x.shape) and (max_err <= 1e-4)

        x_odd = torch.randn(512, 1536, device=device, dtype=torch.float32)
        res_odd = torch.randn(512, 1536, device=device, dtype=torch.float32)
        w_odd = torch.randn(1536, device=device, dtype=torch.float32)
        out_odd, h_odd = fn(x_odd, res_odd, w_odd, eps=eps)
        torch.cuda.synchronize()
        ref_h_odd = x_odd + res_odd
        ref_out_odd = (ref_h_odd / torch.sqrt(torch.mean(ref_h_odd * ref_h_odd, dim=-1, keepdim=True) + eps)) * w_odd
        odd_err = max(
            float((out_odd - ref_out_odd).abs().max().item()),
            float((h_odd - ref_h_odd).abs().max().item()),
        )
        parity_ok = parity_ok and (odd_err <= 1e-4)

        eager_ms = _bench_cuda_ms(eager_ref)
        triton_ms = _bench_cuda_ms(lambda: fn(x, res, w, eps=eps))
        speedup_x = eager_ms / max(triton_ms, 1e-6)
        bytes_moved = M * D * 4 * 4
        eff_bw_gbps = (bytes_moved / (triton_ms * 1e-3)) / 1e9

        return {
            "cuda_compile_pass": True,
            "cuda_numerical_parity_pass": bool(parity_ok),
            "max_abs_err_fp32": round(max(max_err, odd_err), 8),
            "eager_ms": round(eager_ms, 4),
            "triton_ms": round(triton_ms, 4),
            "speedup_vs_eager_x": round(speedup_x, 3),
            "effective_bw_gbps": round(eff_bw_gbps, 2),
            "detail": "OK" if parity_ok else f"max_err={max(max_err, odd_err):.2e}",
        }
    except Exception as exc:
        return {
            "cuda_compile_pass": False,
            "cuda_numerical_parity_pass": False,
            "max_abs_err_fp32": 999.0,
            "eager_ms": 0.0,
            "triton_ms": 0.0,
            "speedup_vs_eager_x": 0.0,
            "effective_bw_gbps": 0.0,
            "detail": f"CUDA error: {exc}",
        }


def _verify_track1b_on_gpu_worker(
    source_code: str,
    fn_name: str,
    expected_tag: str,
    turn_idx: int,
) -> Dict[str, Any]:
    _require_real_cuda()
    device = torch.device("cuda")
    try:
        mod = _load_module_from_code(source_code, f"track1b_t{turn_idx}")
        fn = getattr(mod, fn_name)

        torch.manual_seed(101)
        rows, cols = 2048, 2048
        s = torch.randn(rows, cols, device=device, dtype=torch.float32)
        g = torch.randn(rows, cols, device=device, dtype=torch.float32) * 5.0
        p = torch.randn(rows, cols, device=device, dtype=torch.float32)
        scale = 0.75

        def eager_ref(blend: float = 0.0):
            g_eff = torch.clamp(torch.abs(g), max=10.0) if turn_idx >= 2 else torch.abs(g)
            dec = torch.exp(-g_eff)
            res = s * dec + p * (1.0 - dec) * scale
            if blend != 0.0:
                res = res + blend * s
            return res

        ref_out = eager_ref(0.0)
        out, meta = fn(s, g, p, scale)
        torch.cuda.synchronize()

        max_err = float((out - ref_out).abs().max().item())
        blend_ok = True
        if turn_idx >= 3:
            out_b, meta_b = fn(s, g, p, scale, residual_blend=0.25)
            torch.cuda.synchronize()
            ref_b = eager_ref(0.25)
            err_b = float((out_b - ref_b).abs().max().item())
            max_err = max(max_err, err_b)
            blend_ok = (err_b <= 1e-4) and (abs(float(meta_b.get("residual_blend", -1.0)) - 0.25) <= 1e-6)

        parity_ok = (out.shape == (rows, cols)) and (max_err <= 1e-4) and blend_ok
        telemetry_ok = (
            isinstance(meta, dict)
            and meta.get("rows_processed") == rows
            and meta.get("cols_processed") == cols
            and meta.get("domain_tag") == expected_tag
        )
        if turn_idx >= 1:
            telemetry_ok = telemetry_ok and (meta.get("tiles_per_row") == 2)
        if turn_idx >= 2:
            telemetry_ok = telemetry_ok and (meta.get("clamped_gate") is True)

        eager_ms = _bench_cuda_ms(lambda: eager_ref(0.0))
        triton_ms = _bench_cuda_ms(lambda: fn(s, g, p, scale))
        speedup_x = eager_ms / max(triton_ms, 1e-6)
        bytes_moved = rows * cols * 4 * 4
        eff_bw_gbps = (bytes_moved / (triton_ms * 1e-3)) / 1e9

        return {
            "turn": turn_idx,
            "cuda_compile_pass": True,
            "cuda_numerical_parity_pass": bool(parity_ok),
            "telemetry_pass": bool(telemetry_ok),
            "max_abs_err_fp32": round(max_err, 8),
            "eager_ms": round(eager_ms, 4),
            "triton_ms": round(triton_ms, 4),
            "speedup_vs_eager_x": round(speedup_x, 3),
            "effective_bw_gbps": round(eff_bw_gbps, 2),
            "detail": "OK" if (parity_ok and telemetry_ok) else f"err={max_err:.2e}, meta={meta}",
        }
    except Exception as exc:
        return {
            "turn": turn_idx,
            "cuda_compile_pass": False,
            "cuda_numerical_parity_pass": False,
            "telemetry_pass": False,
            "max_abs_err_fp32": 999.0,
            "eager_ms": 0.0,
            "triton_ms": 0.0,
            "speedup_vs_eager_x": 0.0,
            "effective_bw_gbps": 0.0,
            "detail": f"CUDA error: {exc}",
        }


def _run_isolated_worker(task_spec: Dict[str, Any], script_path: Path) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        tf.write(json.dumps(task_spec))
        in_file = tf.name
    out_file = in_file + ".out.json"
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), "--single-worker-in", in_file, "--single-worker-out", out_file],
            capture_output=True,
            text=True,
            timeout=45,
            check=False,
        )
        if Path(out_file).exists():
            return json.loads(Path(out_file).read_text(encoding="utf-8"))
        err_tail = (proc.stderr or proc.stdout or f"returncode={proc.returncode}")[-300:]
        return {
            "turn": task_spec.get("turn", 1),
            "cuda_compile_pass": False,
            "cuda_numerical_parity_pass": False,
            "telemetry_pass": False,
            "max_abs_err_fp32": 999.0,
            "eager_ms": 0.0,
            "triton_ms": 0.0,
            "speedup_vs_eager_x": 0.0,
            "effective_bw_gbps": 0.0,
            "detail": f"Isolated CUDA worker crash: {err_tail}",
        }
    except Exception as exc:
        return {
            "turn": task_spec.get("turn", 1),
            "cuda_compile_pass": False,
            "cuda_numerical_parity_pass": False,
            "telemetry_pass": False,
            "max_abs_err_fp32": 999.0,
            "eager_ms": 0.0,
            "triton_ms": 0.0,
            "speedup_vs_eager_x": 0.0,
            "effective_bw_gbps": 0.0,
            "detail": f"Isolated CUDA worker timeout: {exc}",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Live NVIDIA CUDA GPU Triton Kernel Verifier")
    parser.add_argument(
        "--candidates",
        type=str,
        default="/content/generated_triton_candidates.json",
        help="Input JSON of generated Triton kernels",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/content/cuda_kernel_oracle.json",
        help="Output JSON path for CUDA oracle results",
    )
    parser.add_argument("--single-worker-in", type=str, default=None)
    parser.add_argument("--single-worker-out", type=str, default=None)
    args, _ = parser.parse_known_args()
    _require_real_cuda()

    if args.single_worker_in and args.single_worker_out:
        spec = json.loads(Path(args.single_worker_in).read_text(encoding="utf-8"))
        if spec["kind"] == "1a":
            res = _verify_track1a_on_gpu_worker(spec["code"])
        else:
            res = _verify_track1b_on_gpu_worker(
                spec["code"], spec["fn_name"], spec["domain_tag"], int(spec["turn"])
            )
        Path(args.single_worker_out).write_text(json.dumps(res), encoding="utf-8")
        return

    # Write a copy of this script to /tmp/colab_gpu_verifier_worker.py so subprocesses can invoke it
    # even when the top-level script is run via `colab exec -f`
    worker_script = Path("/tmp/colab_gpu_verifier_worker.py")
    if Path("/content/colab_gpu_verifier.py").exists():
        worker_script = Path("/content/colab_gpu_verifier.py")

    payload = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
    gpu_info = {
        "cuda_available": True,
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    results_1a: Dict[str, Any] = {}
    for model_id, item in payload.get("track1a", {}).items():
        if worker_script.exists():
            res = _run_isolated_worker({"kind": "1a", "code": item["code"]}, worker_script)
        else:
            res = _verify_track1a_on_gpu_worker(item["code"])
        results_1a[model_id] = res
        print(
            f"[1A] {model_id}: pass={res['cuda_numerical_parity_pass']} "
            f"spd={res['speedup_vs_eager_x']}x bw={res['effective_bw_gbps']} GB/s",
            flush=True,
        )

    results_1b: Dict[str, Any] = {}
    for key, item in payload.get("track1b", {}).items():
        if worker_script.exists():
            res = _run_isolated_worker({"kind": "1b", **item}, worker_script)
        else:
            res = _verify_track1b_on_gpu_worker(
                item["code"], item["fn_name"], item["domain_tag"], int(item["turn"])
            )
        results_1b[key] = res
        print(
            f"[1B] {key}: pass={res['cuda_numerical_parity_pass']} spd={res['speedup_vs_eager_x']}x",
            flush=True,
        )

    out_obj = {
        "gpu": gpu_info,
        "track1a_cuda": results_1a,
        "track1b_cuda": results_1b,
    }
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print("ALL_35_KERNELS_DONE", flush=True)


if __name__ == "__main__":
    main()
