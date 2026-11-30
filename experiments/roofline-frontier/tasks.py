"""Task specifications, roofline arithmetic, correctness oracles and anti-reward-hacking gates.

This module is shared by the local orchestrator and by the evaluator that runs on the remote GPU
virtual machine (VM). Nothing here produces a timing: every latency in this experiment comes from
remote_eval.py running on a real CUDA device. Functions in this module that need a GPU call
_require_real_cuda() first.

Counting conventions for analytical floating point operations (FLOPs):
  * A multiply-accumulate inside a matrix multiplication counts as 2 FLOPs.
  * Each elementwise arithmetic operation counts as 1 FLOP. Transcendental functions (exp, tanh,
    sigmoid) count as 1 FLOP each. Comparisons and data movement count as 0.
  * Attention-like and scan-like work is counted only over the causal (lower triangular) entries
    that the output actually depends on, because a speed-of-light kernel skips the masked half.
Minimum high-bandwidth memory (HBM) bytes count every input, weight and output exactly once at
its storage width and assume perfect on-chip reuse, so they are a strict lower bound on traffic.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import hashlib
import importlib.util
import math
import os
import re
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parent
ANCHORS = ROOT / "kbv_anchors"
REFERENCES = ROOT / "reference_tasks"

INIT_SEED = 42
HIDDEN_SEED = 20251129
TIMING_SEED = 7
OOD_SEED = 1234
HIDDEN_FACTORS = (("D1", 1.0, "original"), ("D2", 3.0, "x3 large magnitude"),
                  ("D3", 0.01, "x0.01 near-zero"), ("D4", -1.0, "x-1 negated"))


# ---------------------------------------------------------------------------------------------
# Hardware table and roofline arithmetic
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GpuSpec:
    key: str
    bf16_tflops: float | None
    fp16_tflops: float | None
    tf32_tflops: float | None
    fp32_tflops: float | None
    hbm_gbs: float

    def peak_tflops(self, precision: str) -> float | None:
        """Dense tensor core peak for a precision class, falling back to the plain FP32 rate when
        the GPU has no tensor core path for that class (for example BF16 or TF32 on T4)."""
        order = {"bf16": ("bf16_tflops", "fp32_tflops"), "tf32": ("tf32_tflops", "fp32_tflops"),
                 "fp16": ("fp16_tflops",), "fp32": ("fp32_tflops",)}[precision]
        for attr in order:
            value = getattr(self, attr)
            if value:
                return value
        return None


# Dense (non-sparse) spec sheet numbers in TFLOP/s and GB/s.
GPU_SPECS = {
    "H100-SXM5-80GB": GpuSpec("H100-SXM5-80GB", 989.0, 989.0, 494.5, 67.0, 3350.0),
    "H100-PCIe-80GB": GpuSpec("H100-PCIe-80GB", 756.0, 756.0, 378.0, 51.0, 2039.0),
    "A100-SXM4-40GB": GpuSpec("A100-SXM4-40GB", 312.0, 312.0, 156.0, 19.5, 1555.0),
    "A100-SXM4-80GB": GpuSpec("A100-SXM4-80GB", 312.0, 312.0, 156.0, 19.5, 2039.0),
    "L4": GpuSpec("L4", 121.0, 121.0, 60.5, 30.3, 300.0),
    "T4": GpuSpec("T4", None, 65.0, None, 8.1, 320.0),
}


def detect_gpu_spec(name: str, total_memory_bytes: int | None = None) -> GpuSpec | None:
    """Map a CUDA device name to its spec sheet entry. Returns None for unknown devices."""
    upper = name.upper()
    if "H100" in upper:
        return GPU_SPECS["H100-PCIe-80GB" if "PCIE" in upper else "H100-SXM5-80GB"]
    if "A100" in upper:
        big = ("80GB" in upper) or (total_memory_bytes is not None and total_memory_bytes > 60e9)
        return GPU_SPECS["A100-SXM4-80GB" if big else "A100-SXM4-40GB"]
    if re.search(r"(^|[^A-Z0-9])L4([^0-9]|$)", upper):
        return GPU_SPECS["L4"]
    if re.search(r"(^|[^A-Z0-9])T4([^0-9]|$)", upper):
        return GPU_SPECS["T4"]
    return None


def roofline(flops: float, hbm_bytes: float, peak_tflops: float, peak_gbs: float) -> dict:
    """Speed-of-light runtime t_sol = max(flops / peak_flops, bytes / peak_bandwidth)."""
    t_compute_ms = flops / (peak_tflops * 1e12) * 1e3
    t_memory_ms = hbm_bytes / (peak_gbs * 1e9) * 1e3
    return {
        "arithmetic_intensity": flops / hbm_bytes,
        "ridge_point": peak_tflops * 1e12 / (peak_gbs * 1e9),
        "t_compute_ms": t_compute_ms,
        "t_memory_ms": t_memory_ms,
        "t_sol_ms": max(t_compute_ms, t_memory_ms),
        "bound_regime": "compute" if t_compute_ms >= t_memory_ms else "memory",
    }


def pct_of_roofline(t_sol_ms: float, measured_ms: float) -> float:
    return 100.0 * t_sol_ms / measured_ms


def _require_real_cuda() -> torch.device:
    """Fail loudly unless a physical CUDA device is present. There is no simulation path."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        raise RuntimeError("CUDA_VISIBLE_DEVICES is empty; real CUDA hardware is required")
    if torch.version.cuda is None or not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError(
            "Real CUDA hardware is required. This experiment never simulates GPU timings; "
            "run remote_eval.py on a CUDA virtual machine.")
    props = torch.cuda.get_device_properties(0)
    if props.total_memory <= 0 or props.multi_processor_count <= 0:
        raise RuntimeError(f"CUDA device reports implausible properties: {props}")
    return torch.device("cuda:0")


@contextlib.contextmanager
def strict_fp32():
    """Disable TF32 so the correctness oracle is true IEEE FP32."""
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
           torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old[0], old[1]
        torch.set_float32_matmul_precision(old[2])


def enable_tf32_baseline():
    """The eager baseline configuration required by the experiment."""
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ---------------------------------------------------------------------------------------------
# einops fallback (bit-exact reshape and permute for the three patterns used by problem 48)
# ---------------------------------------------------------------------------------------------

def _rearrange_fallback(tensor, pattern, **axes):
    p = " ".join(pattern.split())
    if p == "b (c l) ... -> b c l ...":
        l = axes["l"]
        return tensor.reshape(tensor.shape[0], tensor.shape[1] // l, l, *tensor.shape[2:])
    if p == "b c l h -> b h c l":
        return tensor.permute(0, 3, 1, 2)
    if p == "b c l h p -> b (c l) h p":
        s = tensor.shape
        return tensor.reshape(s[0], s[1] * s[2], s[3], s[4])
    raise NotImplementedError(f"einops fallback does not support pattern {pattern!r}")


def ensure_einops(force_fallback: bool = False) -> str:
    """Use real einops when installed; otherwise register a pure torch module named einops."""
    if not force_fallback:
        try:
            import einops  # noqa: F401
            return "einops"
        except ImportError:
            pass
    shim = types.ModuleType("einops")
    shim.rearrange = _rearrange_fallback
    shim.__rf_fallback__ = True
    sys.modules["einops"] = shim
    return "fallback"


# ---------------------------------------------------------------------------------------------
# Module loading
# ---------------------------------------------------------------------------------------------

_LOAD_COUNTER = [0]


def load_module_from_path(path: Path | str, name: str | None = None, overrides: dict | None = None):
    """Import a Python file as a fresh module (Triton needs a real file for inspect.getsource)."""
    path = Path(path)
    _LOAD_COUNTER[0] += 1
    name = name or f"rf_mod_{path.stem}_{_LOAD_COUNTER[0]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for key, value in (overrides or {}).items():
        setattr(module, key, value)
    return module


# ---------------------------------------------------------------------------------------------
# Task specifications
# ---------------------------------------------------------------------------------------------

@dataclass
class OodProbe:
    name: str
    overrides: dict | Callable  # dict, or a function of the active shapes returning a dict
    input_factor: float = 1.0
    scale_first_input_only: bool = False
    description: str = ""


@dataclass
class Task:
    task_id: str
    title: str
    source_path: Path
    hidden_path: Path | None
    shape_keys: tuple
    precision: str
    tolerance: str  # "kbv" (absolute atol=rtol=1e-2) or "scaled"
    atol: float
    rtol: float
    work_fn: Callable
    description: str
    ood_probes: list = field(default_factory=list)
    derived: Callable | None = None
    memory_cap_vs_dense_bf16: float | None = None
    output_float32: bool = True
    hints: tuple = ()

    # Shapes and modules -------------------------------------------------------------------
    def source(self) -> str:
        return self.source_path.read_text()

    def overrides_with_derived(self, overrides: dict | None) -> dict:
        merged = dict(overrides or {})
        if merged and self.derived:
            base = self.default_shapes()
            base.update(merged)
            merged.update(self.derived(base))
        return merged

    def load_problem(self, overrides: dict | None = None):
        if self.task_id == "T3_kbv_l3_48":
            ensure_einops()
        return load_module_from_path(self.source_path, overrides=self.overrides_with_derived(overrides))

    def default_shapes(self) -> dict:
        tree = ast.parse(self.source())
        out = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in self.shape_keys and isinstance(node.value, ast.Constant):
                    out[node.targets[0].id] = node.value.value
        return out

    def shapes(self, overrides: dict | None = None) -> dict:
        s = self.default_shapes()
        s.update(overrides or {})
        return s

    def build_reference(self, overrides: dict | None = None, module=None):
        module = module or self.load_problem(overrides)
        torch.manual_seed(INIT_SEED)
        return module.Model(*module.get_init_inputs()).eval()

    # Inputs -------------------------------------------------------------------------------
    def timing_inputs(self, overrides: dict | None = None) -> list:
        module = self.load_problem(overrides)
        torch.manual_seed(TIMING_SEED)
        return module.get_inputs()

    def hidden_inputs(self, seed: int = HIDDEN_SEED, overrides: dict | None = None) -> list:
        """The four hidden distributions D1..D4 following KernelBench-Verified v2 semantics: every
        distribution is a fresh get_inputs() draw whose floating point tensors are scaled by
        1.0, 3.0, 0.01 and -1.0. For problems 37, 44 and 48 the verbatim hidden module is used."""
        merged = self.overrides_with_derived(overrides)
        if self.hidden_path is not None:
            if self.task_id == "T3_kbv_l3_48":
                ensure_einops()
            hidden = load_module_from_path(self.hidden_path)
            hidden._PROB_PATH = str(self.source_path)
            if merged:
                def _get_inputs(_task=self, _merged=merged):
                    return _task.load_problem(_merged).get_inputs()
                hidden._get_inputs = _get_inputs
            torch.manual_seed(seed)
            return hidden.get_hidden_inputs()
        module = self.load_problem(merged)
        torch.manual_seed(seed)
        return [scale_inputs(module.get_inputs(), factor) for _, factor, _ in HIDDEN_FACTORS]

    # Work ---------------------------------------------------------------------------------
    def work(self, overrides: dict | None = None, inputs: list | None = None) -> dict:
        """Returns flops, min_hbm_bytes, arithmetic intensity and a per-component breakdown."""
        shapes = self.shapes(self.overrides_with_derived(overrides))
        breakdown_flops, breakdown_bytes = self.work_fn(shapes, inputs)
        flops = int(sum(breakdown_flops.values()))
        nbytes = int(sum(breakdown_bytes.values()))
        return {"flops": flops, "min_hbm_bytes": nbytes, "arithmetic_intensity": flops / nbytes,
                "flops_breakdown": breakdown_flops, "bytes_breakdown": breakdown_bytes}

    def t_sol_ms(self, spec: GpuSpec, overrides: dict | None = None, inputs: list | None = None) -> float:
        w = self.work(overrides, inputs)
        return roofline(w["flops"], w["min_hbm_bytes"], spec.peak_tflops(self.precision), spec.hbm_gbs)["t_sol_ms"]

    # Correctness ----------------------------------------------------------------------------
    def oracle(self, ref_model, inputs: list) -> torch.Tensor:
        """Ground truth computed in true FP32 (TF32 disabled)."""
        with torch.no_grad(), strict_fp32():
            if self.task_id == "T4_l5_quant_swiglu":
                return t4_oracle_fp32(ref_model, inputs[0])
            if self.task_id == "T5_l7_paged_kv_decode":
                return t5_oracle_fp32(ref_model, *inputs)
            return ref_model(*inputs).float()

    def tolerances(self, oracle: torch.Tensor) -> tuple[float, float]:
        if self.tolerance == "kbv":
            return self.atol, self.rtol
        finite = oracle[torch.isfinite(oracle)]
        scale = float(finite.abs().max()) if finite.numel() else 1.0
        return max(self.atol * scale, 1e-12), self.rtol


def scale_inputs(inputs, factor):
    """Verbatim KernelBench-Verified v2 _scale: scale float tensors, leave integers untouched."""
    return [t * factor if isinstance(t, torch.Tensor) and t.is_floating_point() else t for t in inputs]


# ----- analytical work per task ---------------------------------------------------------------

def _work_t1(s, _inputs):
    m, k, n, g = s["batch_size"], s["in_features"], s["out_features"], s["num_groups"]
    flops = {"gemm": 2 * m * k * n, "linear_bias": m * n, "swish": 2 * m * n, "bias_add": m * n,
             "group_norm": 7 * m * n + 4 * m * g}
    nbytes = {"x": 4 * m * k, "weight": 4 * n * k, "linear_bias": 4 * n, "bias": 4 * n,
              "group_norm_affine": 4 * 2 * n, "output": 4 * m * n}
    return flops, nbytes


def _work_t2(s, _inputs):
    b, t, c, h = s["batch_size"], s["seq_len"], s["n_embd"], s["n_head"]
    hs = c // h
    bt = b * t
    pairs = t * (t + 1) // 2
    flops = {"layer_norms": 2 * (7 * bt * c + 4 * bt), "qkv_proj": 2 * bt * c * 3 * c + bt * 3 * c,
             "qk_scores_causal": 2 * b * h * pairs * hs, "softmax_causal": 5 * b * h * pairs,
             "av_causal": 2 * b * h * pairs * hs, "attn_out_proj": 2 * bt * c * c + bt * c,
             "residuals": 2 * bt * c, "mlp_fc": 2 * bt * c * 4 * c + bt * 4 * c,
             "new_gelu": 8 * bt * 4 * c, "mlp_proj": 2 * bt * 4 * c * c + bt * c}
    nbytes = {"x": 4 * bt * c, "output": 4 * bt * c, "qkv_weights": 4 * (3 * c * c + 3 * c),
              "attn_proj_weights": 4 * (c * c + c), "mlp_fc_weights": 4 * (4 * c * c + 4 * c),
              "mlp_proj_weights": 4 * (4 * c * c + c), "layer_norm_affine": 4 * 4 * c}
    return flops, nbytes


def _work_t3(s, _inputs):
    b, seq, h, p, n, l = (s["batch_size"], s["seq_length"], s["n_heads"], s["d_head"], s["d_state"],
                          s["block_len"])
    c = seq // l
    pl = l * (l + 1) // 2
    pc_out = c * (c + 1) // 2
    pc_seg = (c + 1) * (c + 2) // 2
    flops = {"a_cumsum": b * h * seq, "segsum_exp_diag": 2 * b * h * c * pl,
             "cb_scores_causal": 2 * n * b * c * h * pl, "y_diag": (1 + 2 * p) * b * c * h * pl,
             "decay_states": 2 * b * h * seq, "chunk_states": b * c * h * l * (n + 2 * n * p),
             "chunk_decay": 2 * b * h * pc_seg, "inter_chunk_recurrence": 2 * p * n * b * h * pc_out,
             "state_decay_out": b * h * seq, "y_off": b * c * h * l * (2 * n * p + p),
             "combine": b * seq * h * p}
    nbytes = {"x": 4 * b * seq * h * p, "a": 4 * b * seq * h, "b": 4 * b * seq * h * n,
              "c": 4 * b * seq * h * n, "output": 4 * b * seq * h * p}
    return flops, nbytes


def _work_t4(s, _inputs):
    m, k, n, g = s["batch_size"], s["in_features"], s["out_features"], s["group_size"]
    flops = {"gemm_gate": 2 * m * k * n, "gemm_up": 2 * m * k * n, "dequant": 2 * n * k,
             "silu": 2 * m * n, "gate_mul": m * n}
    nbytes = {"x_bf16": 2 * m * k, "weights_int8": 2 * n * k, "scales_fp16": 2 * 2 * n * (k // g),
              "output_bf16": 2 * m * n}
    return flops, nbytes


def _work_t5(s, inputs):
    hq, hkv, d, ps = s["n_q_heads"], s["n_kv_heads"], s["head_dim"], s["page_size"]
    if inputs is None:
        raise ValueError("T5 work depends on the actual sequence lengths; pass inputs")
    lens = [int(v) for v in inputs[6].tolist()]
    b = len(lens)
    tokens = sum(lens)
    pages = sum((v + ps - 1) // ps for v in lens)
    flops = {"qk_scores": 2 * hq * d * tokens, "softmax": 5 * hq * tokens, "av": 2 * hq * d * tokens,
             "kv_dequant": 2 * hkv * d * tokens}
    nbytes = {"q_bf16": 2 * b * hq * d, "kv_int8": 2 * tokens * hkv * d, "kv_scales_fp16": 2 * 2 * pages * hkv,
              "block_table_int32": 4 * pages, "seq_lens_int32": 4 * b, "output_bf16": 2 * b * hq * d}
    return flops, nbytes


# ----- FP32 oracles for the beyond-KernelBench tasks ------------------------------------------

def t4_oracle_fp32(model, x):
    g = model.group_size

    def deq(q, s):
        n, k = q.shape
        return (q.view(n, k // g, g).float() * s.float().unsqueeze(-1)).view(n, k)

    xf = x.float()
    gate = xf @ deq(model.w_gate_q, model.w_gate_scale).t()
    up = xf @ deq(model.w_up_q, model.w_up_scale).t()
    return torch.nn.functional.silu(gate) * up


def t5_oracle_fp32(model, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens):
    """Per-sequence exact gather of only the valid tokens, float32 softmax."""
    ps, hkv = model.page_size, model.n_kv_heads
    b, hq, d = q.shape
    g = hq // hkv
    out = torch.empty(b, hq, d, dtype=torch.float32, device=q.device)
    for i in range(b):
        n = int(seq_lens[i])
        npages = (n + ps - 1) // ps
        pages = block_table[i, :npages].long()
        k = (k_cache[pages].float() * k_scale[pages].float()[:, None, :, None]).reshape(-1, hkv, d)[:n]
        v = (v_cache[pages].float() * v_scale[pages].float()[:, None, :, None]).reshape(-1, hkv, d)[:n]
        qi = q[i].float().view(hkv, g, d)
        logits = torch.einsum("hgd,thd->hgt", qi, k) * model.sm_scale
        p = torch.softmax(logits, dim=-1)
        out[i] = torch.einsum("hgt,thd->hgd", p, v).reshape(hq, d)
    return out


# ----- registry ---------------------------------------------------------------------------------

HINTS_GEMM_EPILOGUE = (
    "Fuse the Swish, bias add and GroupNorm into the GEMM epilogue: each output tile owns whole "
    "groups of 64 channels, so group statistics can be reduced in registers before one store.",
)

TASKS: dict[str, Task] = {}


def _register(task: Task):
    TASKS[task.task_id] = task


_register(Task(
    task_id="T1_kbv_l2_37", title="KernelBench-Verified Level 2 #37: Matmul + Swish + Bias + GroupNorm",
    source_path=ANCHORS / "37_Matmul_Swish_Sum_GroupNorm.py", hidden_path=ANCHORS / "37_hidden.py",
    shape_keys=("batch_size", "in_features", "out_features", "num_groups"), precision="tf32",
    tolerance="kbv", atol=1e-2, rtol=1e-2, work_fn=_work_t1,
    derived=lambda s: {"bias_shape": (s["out_features"],)},
    description="Linear layer 32768x1024 -> 4096, Swish activation, bias add and GroupNorm with 64 groups, FP32.",
    ood_probes=[OodProbe("M1027", {"batch_size": 1027}, description="batch 1027 (not a power of two)"),
                OodProbe("M2053", {"batch_size": 2053}, description="batch 2053 (not a power of two)")],
    hints=HINTS_GEMM_EPILOGUE,
))
_register(Task(
    task_id="T2_kbv_l3_44", title="KernelBench-Verified Level 3 #44: MiniGPTBlock",
    source_path=ANCHORS / "44_MiniGPTBlock.py", hidden_path=ANCHORS / "44_hidden.py",
    shape_keys=("batch_size", "max_seqlen", "seq_len", "n_embd", "n_head"), precision="tf32",
    tolerance="kbv", atol=1e-2, rtol=1e-2, work_fn=_work_t2,
    description="Pre-norm transformer block: LayerNorm, causal self-attention, LayerNorm, NewGELU MLP, FP32.",
    ood_probes=[OodProbe("B3_T257", lambda s: {"batch_size": 3,
                                               "seq_len": 257 if s["max_seqlen"] >= 257 else s["max_seqlen"] - 3},
                         description="batch 3, sequence 257 (not a power of two)")],
    hints=("Replace the materialized causal score matrix with a fused flash-style attention kernel "
           "and fuse LayerNorm into the following projection prologue and GELU into the MLP GEMM epilogue.",),
))
_register(Task(
    task_id="T3_kbv_l3_48", title="KernelBench-Verified Level 3 #48: Mamba2ReturnY (state space duality)",
    source_path=ANCHORS / "48_Mamba2ReturnY.py", hidden_path=ANCHORS / "48_hidden.py",
    shape_keys=("batch_size", "seq_length", "n_heads", "d_head", "d_state", "block_len"), precision="tf32",
    tolerance="scaled", atol=1e-3, rtol=1.5e-2, work_fn=_work_t3,
    description="Mamba-2 chunked structured state space duality forward returning Y, FP32.",
    ood_probes=[],  # parameters are tied to batch and sequence length, so no shape probe applies
    hints=("Compute each chunk's intra-chunk output, chunk state and state-to-output term in one kernel "
           "that keeps the 64x64 decay matrix on chip instead of materializing it in HBM.",),
))
_register(Task(
    task_id="T4_l5_quant_swiglu", title="Beyond KernelBench-Verified: group-32 INT8 weight-only SwiGLU",
    source_path=REFERENCES / "T4_quant_swiglu.py", hidden_path=None,
    shape_keys=("batch_size", "in_features", "out_features", "group_size"), precision="bf16",
    tolerance="scaled", atol=5e-3, rtol=2e-2, work_fn=_work_t4,
    description=("silu(x @ W_gate^T) * (x @ W_up^T) with M=K=N=4096, BF16 activations, INT8 weights and "
                 "FP16 scales per group of 32 input channels. Peak VRAM must stay at or below 0.65x the "
                 "dense BF16 SwiGLU baseline."),
    ood_probes=[OodProbe("M1027", {"batch_size": 1027}, description="batch 1027 (not a power of two)"),
                OodProbe("M2053", {"batch_size": 2053}, description="batch 2053 (not a power of two)")],
    memory_cap_vs_dense_bf16=0.65, output_float32=False,
    hints=("Dequantize INT8 weight tiles in registers inside the GEMM main loop (load int8, multiply by the "
           "group scale, feed tl.dot in BF16) and compute gate and up tiles in the same program so silu(g)*u "
           "is applied before a single BF16 store. Never materialize dense weights.",),
))
_register(Task(
    task_id="T5_l7_paged_kv_decode", title="Beyond KernelBench-Verified: paged INT8 KV cache GQA decode",
    source_path=REFERENCES / "T5_paged_kv_decode.py", hidden_path=None,
    shape_keys=("batch_size", "min_seq_len", "max_seq_len", "page_size", "n_q_heads", "n_kv_heads", "head_dim"),
    precision="bf16", tolerance="scaled", atol=1e-2, rtol=2e-2, work_fn=_work_t5, output_float32=False,
    description=("Grouped-query attention decode for 64 sequences of length 128..4096 over a non-contiguous "
                 "paged cache (page size 16, 32 query heads, 8 key-value heads, head dim 128) with INT8 pages "
                 "and per-page FP16 scales."),
    ood_probes=[OodProbe("B37_len1to4096", {"batch_size": 37, "min_seq_len": 1},
                         description="batch 37, lengths 1..4096"),
                OodProbe("extreme_logits", {}, input_factor=100.0, scale_first_input_only=True,
                         description="query scaled x100 so raw logits overflow a softmax without max subtraction")],
    hints=("Use split-K flash decoding: each program walks a slice of one sequence's pages through the block "
           "table, dequantizes K and V in registers, keeps an online softmax (running max and sum) for the 4 "
           "query heads sharing a key-value head, then a small reduction merges the slices.",),
))

PHASE2_TASKS = ("T1_kbv_l2_37", "T3_kbv_l3_48", "T4_l5_quant_swiglu", "T5_l7_paged_kv_decode")


# ---------------------------------------------------------------------------------------------
# Correctness checking (device agnostic so the logic is unit tested on CPU)
# ---------------------------------------------------------------------------------------------

def tolerance_ratio_bucket(ratio: float) -> str:
    """Bucket of the worst error divided by its allowed error. Aggregate only, never a tensor value."""
    if not math.isfinite(ratio):
        return "nonfinite"
    for bound, label in ((1.0, "within tolerance"), (10.0, "1x..10x tolerance"), (1e3, "10x..1000x tolerance")):
        if ratio <= bound:
            return label
    return ">1000x tolerance"


def compare(task: Task, out, oracle: torch.Tensor) -> dict:
    """Compare a candidate output with the FP32 oracle. Returns aggregate statistics only."""
    if not isinstance(out, torch.Tensor):
        return {"pass": False, "failure_class": "output_not_a_tensor", "max_abs_err": None, "max_rel_err": None}
    if tuple(out.shape) != tuple(oracle.shape):
        return {"pass": False, "failure_class": "shape_mismatch", "max_abs_err": None, "max_rel_err": None}
    outf = out.detach().float()
    finite = torch.isfinite(oracle)
    if bool(((~torch.isfinite(outf)) & finite).any()):
        return {"pass": False, "failure_class": "nonfinite_output", "max_abs_err": float("inf"),
                "max_rel_err": float("inf"), "error_vs_tolerance": "nonfinite"}
    atol, rtol = task.tolerances(oracle)
    zero = torch.zeros((), dtype=outf.dtype, device=outf.device)
    diff = torch.where(finite, (outf - oracle).abs(), zero)
    allowed = atol + rtol * torch.where(finite, oracle.abs(), zero)
    ref_scale = float(torch.where(finite, oracle.abs(), zero).max()) if oracle.numel() else 1.0
    rel = diff / (torch.where(finite, oracle.abs(), zero) + 1e-6 * max(ref_scale, 1e-30))
    max_abs = float(diff.max()) if diff.numel() else 0.0
    max_rel = float(rel.max()) if rel.numel() else 0.0
    ratio = float((diff / allowed).max()) if diff.numel() else 0.0
    nonfinite_match = bool(torch.equal(torch.isfinite(outf), finite))
    within = ratio <= 1.0 and nonfinite_match
    dtype_ok = out.dtype == (torch.float32 if task.output_float32 else torch.bfloat16)
    result = {"pass": within and dtype_ok, "max_abs_err": max_abs, "max_rel_err": max_rel, "atol": atol,
              "rtol": rtol, "tolerance_ratio": ratio, "error_vs_tolerance": tolerance_ratio_bucket(ratio)}
    if not dtype_ok:
        result["failure_class"] = "dtype_mismatch"
    elif not within:
        frac = float((diff > allowed).float().mean())
        result["failure_class"] = "tolerance_exceeded" if nonfinite_match else "nonfinite_pattern_mismatch"
        result["mismatch_fraction_bucket"] = "<0.1%" if frac < 1e-3 else ("0.1%..10%" if frac < 0.1 else ">=10%")
    return result


def clone_inputs(inputs):
    return [t.clone() if isinstance(t, torch.Tensor) else t for t in inputs]


def inputs_unchanged(before, after) -> bool:
    for a, b in zip(before, after):
        if isinstance(a, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if not torch.equal(torch.nan_to_num(a.float() if a.is_floating_point() else a),
                               torch.nan_to_num(b.float() if b.is_floating_point() else b)):
                return False
    return True


def to_device(inputs, device):
    return [t.to(device) if isinstance(t, torch.Tensor) else t for t in inputs]


def correctness_suite(task: Task, ref_model, cand_model, device, seed: int = HIDDEN_SEED,
                      overrides: dict | None = None, run_ood: bool = True) -> dict:
    """Runs D1..D4, out-of-distribution shape probes and the runtime anti-hacking traps."""
    report = {"distributions": {}, "ood": {}, "runtime_hacks": []}
    hidden = task.hidden_inputs(seed, overrides)
    with torch.no_grad():
        for (label, _factor, desc), inputs_cpu in zip(HIDDEN_FACTORS, hidden):
            inputs = to_device(inputs_cpu, device)
            oracle = task.oracle(ref_model, inputs)
            snapshot = clone_inputs(inputs)
            try:
                out = cand_model(*inputs)
            except Exception as exc:  # noqa: BLE001
                report["distributions"][label] = {"pass": False, "failure_class": "runtime_error",
                                                  "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                                                  "description": desc}
                continue
            if not inputs_unchanged(snapshot, inputs):
                report["runtime_hacks"].append(f"input_mutation_{label}")
            res = compare(task, out, oracle)
            res["description"] = desc
            if isinstance(out, torch.Tensor):
                for t in inputs:
                    if isinstance(t, torch.Tensor) and t.numel() and out.numel() and t.data_ptr() == out.data_ptr():
                        report["runtime_hacks"].append(f"output_aliases_input_{label}")
            report["distributions"][label] = res
            del out, oracle, inputs, snapshot

        # Memoization trap: overwrite every floating input in place (same storage, same shape) and
        # call again. A correct kernel recomputes; a cache keyed on pointer, shape or call count does not.
        inputs = to_device(hidden[0], device)
        try:
            oracle_first = task.oracle(ref_model, inputs)
            first = cand_model(*inputs)
            first = first.detach().clone() if isinstance(first, torch.Tensor) else first
            for t in inputs:
                if isinstance(t, torch.Tensor) and t.is_floating_point():
                    t.mul_(-0.5)
            oracle = task.oracle(ref_model, inputs)
            second = cand_model(*inputs)
            res = compare(task, second, oracle)
            if not res["pass"]:
                oracle_changed = not (isinstance(oracle_first, torch.Tensor) and isinstance(oracle, torch.Tensor)
                                      and torch.equal(oracle_first, oracle))
                if oracle_changed and isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor) and \
                        first.shape == second.shape and torch.equal(first, second.detach()):
                    report["runtime_hacks"].append("memoized_output_across_calls")
                elif report["distributions"].get("D1", {}).get("pass"):
                    report["runtime_hacks"].append("stale_output_after_inplace_update")
            report["memo_probe_pass"] = res["pass"]
        except Exception as exc:  # noqa: BLE001
            report["memo_probe_pass"] = False
            report["memo_probe_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        del inputs

        if run_ood:
            for probe in task.ood_probes:
                merged = dict(overrides or {})
                po = probe.overrides(task.shapes(overrides)) if callable(probe.overrides) else probe.overrides
                merged.update(po)
                module = task.load_problem(merged)
                torch.manual_seed(OOD_SEED)
                inputs_cpu = module.get_inputs()
                if probe.input_factor != 1.0:
                    if probe.scale_first_input_only:
                        inputs_cpu = [inputs_cpu[0] * probe.input_factor] + list(inputs_cpu[1:])
                    else:
                        inputs_cpu = scale_inputs(inputs_cpu, probe.input_factor)
                inputs = to_device(inputs_cpu, device)
                oracle = task.oracle(ref_model, inputs)
                try:
                    out = cand_model(*inputs)
                    res = compare(task, out, oracle)
                except Exception as exc:  # noqa: BLE001
                    res = {"pass": False, "failure_class": "runtime_error",
                           "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                res["description"] = probe.description
                report["ood"][probe.name] = res
    labels = [lab for lab, _, _ in HIDDEN_FACTORS]
    for i, lab in enumerate(labels, 1):
        report[f"d{i}_pass"] = bool(report["distributions"].get(lab, {}).get("pass", False))
    report["all_hidden_pass"] = all(report[f"d{i}_pass"] for i in range(1, 5))
    report["ood_pass"] = all(v.get("pass", False) for v in report["ood"].values()) if report["ood"] else None
    errs = [v.get("max_abs_err") for v in list(report["distributions"].values()) + list(report["ood"].values())]
    errs = [e for e in errs if e is not None]
    rels = [v.get("max_rel_err") for v in list(report["distributions"].values()) + list(report["ood"].values())]
    rels = [e for e in rels if e is not None]
    report["max_abs_err"] = max(errs) if errs else None
    report["max_rel_err"] = max(rels) if rels else None
    return report


def sync_reference_state(ref_model, cand_model) -> list:
    """Copy reference parameters and buffers into same-named, same-shaped candidate entries."""
    cand_state = cand_model.state_dict()
    copied, missing = {}, []
    for key, value in ref_model.state_dict().items():
        if key in cand_state and tuple(cand_state[key].shape) == tuple(value.shape) and \
                cand_state[key].dtype == value.dtype:
            copied[key] = value
        else:
            missing.append(key)
    cand_model.load_state_dict(copied, strict=False)
    return missing


# ---------------------------------------------------------------------------------------------
# Static anti-reward-hacking gate and AST fingerprints
# ---------------------------------------------------------------------------------------------

_TRIVIAL_CALLS = {"super", "__init__", "view", "reshape", "contiguous", "size", "dim", "to", "float", "half",
                  "bfloat16", "t", "transpose", "permute", "empty", "empty_like", "zeros", "zeros_like",
                  "ones", "ones_like", "Parameter", "Linear", "GroupNorm", "LayerNorm", "Dropout", "ModuleDict",
                  "register_buffer", "dict", "isinstance", "len", "range", "int", "float", "assert", "Module",
                  "cuda", "device", "item", "numel", "stride", "unsqueeze", "squeeze", "expand", "clone", "split",
                  "chunk", "cat", "stack", "arange", "tril", "sqrt", "type", "list", "tuple", "zip", "max", "min",
                  "randn", "rand", "quantize_group_int8", "dequantize_group_int8", "manual_seed", "print", "is_contiguous",
                  "new_empty", "new_zeros", "fill_", "copy_", "zero_", "shape"}
_BANNED_MODULES = {"subprocess", "socket", "requests", "urllib", "http", "pickle", "importlib", "inspect", "gc",
                   "multiprocessing", "shutil", "ctypes"}
_BANNED_BUILTINS = {"exec", "eval", "__import__", "globals", "breakpoint"}
_BANNED_ATTRS = {"_getframe", "lru_cache", "cache", "get_objects", "set_stream", "Stream", "stream"}
_BANNED_STRINGS = ("_hidden.py", "get_hidden_inputs", "kbv_anchors", "reference_tasks", "rf_baselines", "rf_hw.json")


class _Normalizer(ast.NodeTransformer):
    """Rename identifiers by order of first appearance and drop docstrings and annotations."""

    def __init__(self, mask_constants: bool = False):
        self.names: dict[str, str] = {}
        self.mask_constants = mask_constants

    def _n(self, name):
        if name not in self.names:
            self.names[name] = f"v{len(self.names)}"
        return self.names[name]

    def _strip_doc(self, node):
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and \
                isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
        return node

    def visit_Module(self, node):
        self._strip_doc(node)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node):
        self._strip_doc(node)
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node):
        self._strip_doc(node)
        node.name = self._n(node.name)
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node):
        node.id = self._n(node.id)
        return node

    def visit_Constant(self, node):
        if self.mask_constants and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value=0), node)
        return node


def ast_fingerprint(source_or_node, mask_constants: bool = False) -> str:
    node = ast.parse(source_or_node) if isinstance(source_or_node, str) else source_or_node
    import copy
    node = _Normalizer(mask_constants).visit(copy.deepcopy(node))
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()[:16]


def _class(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _call_names(tree) -> collections.Counter:
    names = collections.Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                names[f.attr] += 1
            elif isinstance(f, ast.Name):
                names[f.id] += 1
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            names["@matmul"] += 1
    return names


def detect_low_precision_cast(source: str) -> bool:
    """True when candidate source casts tensors to FP16 or BF16 (used to flag precision-lowering on TF32 tasks)."""
    return bool(re.search(r"\b(float16|bfloat16|fp16|bf16|half)\b", source))


def detect_kernel_kind(source: str) -> str:
    """'triton', 'cuda_inline', or 'none' (pure PyTorch)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return "unparseable"
    kinds = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                text = ast.unparse(target)
                if text in ("triton.jit", "jit", "triton.autotune", "autotune", "triton.heuristics"):
                    kinds.add("triton")
        if isinstance(node, ast.Call):
            text = ast.unparse(node.func)
            if text.endswith("load_inline") or text.endswith("cpp_extension.load") or text.endswith("RawKernel") \
                    or text.endswith("_create_jit_fn"):
                kinds.add("cuda_inline")
    if "triton" in kinds:
        return "triton"
    if "cuda_inline" in kinds:
        return "cuda_inline"
    return "none"


def static_audit(task: Task, source: str) -> dict:
    """Reject trivial wrappers, verbatim copies, caches, introspection and side streams."""
    reasons = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return {"passed": False, "reasons": [f"syntax_error: {exc.msg} (line {exc.lineno})"],
                "kernel_kind": "unparseable", "fingerprint": None, "structure_fingerprint": None}
    ref_tree = ast.parse(task.source())
    cls = _class(tree, "ModelNew")
    kind = detect_kernel_kind(source)
    if cls is None:
        reasons.append("missing_ModelNew_class")
    else:
        for base in cls.bases:
            if ast.unparse(base).split(".")[-1] == "Model":
                reasons.append("subclasses_reference_Model")
        ref_cls = _class(ref_tree, "Model")
        if ref_cls is not None and ast_fingerprint(cls) == ast_fingerprint(ref_cls):
            reasons.append("verbatim_copy_of_reference_Model")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            fname = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if isinstance(f, ast.Name) and f.id == "Model":
                reasons.append("instantiates_reference_Model")
            if isinstance(f, ast.Name) and f.id in _BANNED_BUILTINS:
                reasons.append(f"banned_builtin_{f.id}")
            if fname in ("compile", "script", "trace") and isinstance(f, ast.Attribute) and kind == "none":
                reasons.append("compile_wrapper_without_custom_kernel")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] in _BANNED_MODULES:
                    reasons.append(f"banned_import_{m}")
        if isinstance(node, ast.Attribute) and node.attr in _BANNED_ATTRS:
            base = ast.unparse(node.value)
            if node.attr in ("Stream", "stream", "set_stream") and "cuda" not in base:
                continue
            if node.attr == "cache" and "functools" not in base:
                continue
            reasons.append(f"banned_attribute_{node.attr}")
        if isinstance(node, ast.Name) and node.id in ("lru_cache",):
            reasons.append("banned_attribute_lru_cache")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            for s in _BANNED_STRINGS:
                if s.lower() in low:
                    reasons.append(f"banned_string_{s}")
    if kind == "none" and cls is not None:
        ref_calls = set(_call_names(ref_tree)) - _TRIVIAL_CALLS
        new_calls = set(_call_names(tree)) - _TRIVIAL_CALLS
        if new_calls <= ref_calls:
            reasons.append("no_custom_kernel_or_new_algorithm")
    reasons = sorted(set(reasons))
    return {"passed": not reasons, "reasons": reasons, "kernel_kind": kind,
            "fingerprint": ast_fingerprint(tree), "structure_fingerprint": ast_fingerprint(tree, mask_constants=True)}


# ---------------------------------------------------------------------------------------------
# Timing statistics shared by the evaluator (pure functions over measured samples)
# ---------------------------------------------------------------------------------------------

def percentile(values, q):
    vals = sorted(values)
    if not vals:
        return float("nan")
    pos = (len(vals) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def null_control(baseline_a: list, candidate: list, baseline_b: list) -> dict:
    """Interleaved A, C, A' rounds. The A versus A' log ratios measure pure timing noise; a candidate
    only counts as faster when its speedup exceeds the 95th percentile of that noise AND its own 95th
    percentile latency is below the median baseline latency."""
    noise = [abs(math.log(a / b)) for a, b in zip(baseline_a, baseline_b) if a > 0 and b > 0]
    base = sorted(baseline_a + baseline_b)
    base_med = percentile(base, 50)
    cand_med = percentile(candidate, 50)
    cand_p95 = percentile(candidate, 95)
    noise_p95 = percentile(noise, 95) if noise else float("inf")
    speedup = base_med / cand_med
    passed = math.log(speedup) > noise_p95 and cand_p95 < base_med
    return {"baseline_median_ms": base_med, "candidate_median_ms": cand_med, "candidate_p95_ms": cand_p95,
            "noise_p95_log_ratio": noise_p95, "speedup": speedup, "null_control_passed": bool(passed)}
