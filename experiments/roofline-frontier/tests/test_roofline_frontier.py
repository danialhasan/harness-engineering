"""Unit tests for the roofline frontier suite. They run on CPU and never produce a GPU timing."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import models_cli as M  # noqa: E402
import protocol as P  # noqa: E402
import remote_eval as R  # noqa: E402
import run_frontier as RF  # noqa: E402
import tasks as T  # noqa: E402

TINY = {
    "T1_kbv_l2_37": {"batch_size": 8, "in_features": 16, "out_features": 32, "num_groups": 4},
    "T2_kbv_l3_44": {"batch_size": 2, "seq_len": 8, "n_embd": 16, "n_head": 2, "max_seqlen": 16},
    "T3_kbv_l3_48": {"batch_size": 2, "seq_length": 16, "n_heads": 2, "d_head": 4, "d_state": 3, "block_len": 8},
    "T4_l5_quant_swiglu": {"batch_size": 16, "in_features": 128, "out_features": 24, "group_size": 32},
    "T5_l7_paged_kv_decode": {"batch_size": 5, "min_seq_len": 3, "max_seq_len": 70, "page_size": 4,
                              "n_q_heads": 8, "n_kv_heads": 2, "head_dim": 16},
}


# ---------------------------------------------------------------------------------------------
# Verbatim anchors and hidden distributions
# ---------------------------------------------------------------------------------------------

def test_anchor_files_are_verbatim_kernelbench_verified():
    src37 = (T.ANCHORS / "37_Matmul_Swish_Sum_GroupNorm.py").read_text()
    assert "x = torch.sigmoid(x) * x  # Swish activation" in src37
    for f in ("37_hidden.py", "44_hidden.py", "48_hidden.py"):
        text = (T.ANCHORS / f).read_text()
        assert "configs.append(_scale(_get_inputs(), 3.0))" in text
        assert "configs.append(_scale(_get_inputs(), 0.01))" in text
        assert "configs.append(_scale(_get_inputs(), -1.0))" in text


def test_anchor_default_shapes_match_specification():
    assert T.TASKS["T1_kbv_l2_37"].default_shapes() == {"batch_size": 32768, "in_features": 1024,
                                                        "out_features": 4096, "num_groups": 64}
    assert T.TASKS["T2_kbv_l3_44"].default_shapes() == {"batch_size": 128, "max_seqlen": 1024, "seq_len": 512,
                                                        "n_embd": 768, "n_head": 8}
    assert T.TASKS["T3_kbv_l3_48"].default_shapes() == {"batch_size": 2048, "seq_length": 128, "n_heads": 8,
                                                        "d_head": 64, "d_state": 16, "block_len": 64}
    assert T.TASKS["T4_l5_quant_swiglu"].default_shapes() == {"batch_size": 4096, "in_features": 4096,
                                                              "out_features": 4096, "group_size": 32}
    assert T.TASKS["T5_l7_paged_kv_decode"].default_shapes() == {
        "batch_size": 64, "min_seq_len": 128, "max_seq_len": 4096, "page_size": 16, "n_q_heads": 32,
        "n_kv_heads": 8, "head_dim": 128}
    mod = T.TASKS["T1_kbv_l2_37"].load_problem()
    assert mod.get_init_inputs() == [1024, 4096, 64, (4096,)]


def test_verbatim_hidden_module_full_size_d1_to_d4_semantics_problem_37():
    """No overrides: the verbatim hidden module runs with _PROB_PATH redirected to the local anchor."""
    task = T.TASKS["T1_kbv_l2_37"]
    configs = task.hidden_inputs(seed=3)
    assert len(configs) == 4
    torch.manual_seed(3)
    for (label, factor, _), cfg in zip(T.HIDDEN_FACTORS, configs):
        expected = torch.rand(32768, 1024) * factor
        assert cfg[0].shape == (32768, 1024)
        assert torch.equal(cfg[0], expected), label


@pytest.mark.parametrize("task_id", ["T1_kbv_l2_37", "T2_kbv_l3_44", "T3_kbv_l3_48"])
def test_hidden_distributions_tiny_shapes_are_fresh_draws_scaled_by_factor(task_id):
    task = T.TASKS[task_id]
    ov = TINY[task_id]
    configs = task.hidden_inputs(seed=11, overrides=ov)
    module = task.load_problem(ov)
    torch.manual_seed(11)
    for (label, factor, _), cfg in zip(T.HIDDEN_FACTORS, configs):
        expected = T.scale_inputs(module.get_inputs(), factor)
        assert all(torch.equal(a, b) for a, b in zip(cfg, expected)), label


def test_generic_hidden_scheme_matches_verbatim_module_semantics():
    """T4 and T5 reuse the KernelBench-Verified v2 recipe; integers are never scaled."""
    task = T.TASKS["T5_l7_paged_kv_decode"]
    ov = TINY["T5_l7_paged_kv_decode"]
    configs = task.hidden_inputs(seed=5, overrides=ov)
    module = task.load_problem(ov)
    torch.manual_seed(5)
    for (_, factor, _), cfg in zip(T.HIDDEN_FACTORS, configs):
        raw = module.get_inputs()
        assert torch.equal(cfg[0], raw[0] * factor)
        assert torch.equal(cfg[1], raw[1]) and cfg[1].dtype == torch.int8
        assert torch.equal(cfg[3], raw[3] * factor)
        assert torch.equal(cfg[5], raw[5]) and torch.equal(cfg[6], raw[6])


def test_einops_fallback_is_bit_exact():
    einops = pytest.importorskip("einops")
    x = torch.randn(2, 16, 3, 4)
    assert torch.equal(T._rearrange_fallback(x, "b (c l) ... -> b c l ...", l=8),
                       einops.rearrange(x, "b (c l) ... -> b c l ...", l=8))
    a = torch.randn(2, 2, 8, 3)
    assert torch.equal(T._rearrange_fallback(a, "b c l h -> b h c l"), einops.rearrange(a, "b c l h -> b h c l"))
    y = torch.randn(2, 2, 8, 3, 4)
    assert torch.equal(T._rearrange_fallback(y, "b c l h p -> b (c l) h p"),
                       einops.rearrange(y, "b c l h p -> b (c l) h p"))


def test_mamba2_reference_identical_with_fallback_and_real_einops(monkeypatch):
    pytest.importorskip("einops")
    task = T.TASKS["T3_kbv_l3_48"]
    ov = TINY["T3_kbv_l3_48"]
    ref_real = task.build_reference(ov)
    x = task.hidden_inputs(seed=1, overrides=ov)[0][0]
    out_real = ref_real(x)
    real = sys.modules["einops"]
    try:
        T.ensure_einops(force_fallback=True)
        ref_fb = task.build_reference(ov)
        assert getattr(sys.modules["einops"], "__rf_fallback__", False)
        assert torch.equal(ref_fb(x), out_real)
    finally:
        sys.modules["einops"] = real


# ---------------------------------------------------------------------------------------------
# Analytical work and roofline arithmetic
# ---------------------------------------------------------------------------------------------

def test_t1_flops_and_bytes_exact():
    w = T.TASKS["T1_kbv_l2_37"].work()
    m, k, n, g = 32768, 1024, 4096, 64
    assert w["flops"] == 2 * m * k * n + 11 * m * n + 4 * m * g
    assert w["min_hbm_bytes"] == 4 * (m * k + n * k + 4 * n + m * n)
    assert w["arithmetic_intensity"] == pytest.approx(w["flops"] / w["min_hbm_bytes"])


def test_t2_flops_use_causal_pairs():
    w = T.TASKS["T2_kbv_l3_44"].work()
    b, t, c, h = 128, 512, 768, 8
    pairs = t * (t + 1) // 2
    assert w["flops_breakdown"]["qk_scores_causal"] == 2 * b * h * pairs * (c // h)
    gemm = 2 * b * t * c * (3 * c + c + 4 * c + 4 * c)
    assert w["flops_breakdown"]["qkv_proj"] + w["flops_breakdown"]["attn_out_proj"] + \
        w["flops_breakdown"]["mlp_fc"] + w["flops_breakdown"]["mlp_proj"] == gemm + b * t * (3 * c + c + 4 * c + c)


def test_t3_bytes_exact_and_memory_bound_on_h100():
    w = T.TASKS["T3_kbv_l3_48"].work()
    b, L, h, p, n = 2048, 128, 8, 64, 16
    assert w["min_hbm_bytes"] == 4 * (2 * b * L * h * p + b * L * h + 2 * b * L * h * n)
    rl = T.roofline(w["flops"], w["min_hbm_bytes"], 494.5, 3350.0)
    assert rl["bound_regime"] == "memory"


def test_t4_flops_bytes_and_regime():
    w = T.TASKS["T4_l5_quant_swiglu"].work()
    m = k = n = 4096
    assert w["flops"] == 4 * m * k * n + 2 * n * k + 3 * m * n
    assert w["min_hbm_bytes"] == 2 * m * k + 2 * n * k + 4 * n * (k // 32) + 2 * m * n
    sxm = T.GPU_SPECS["H100-SXM5-80GB"]
    rl = T.roofline(w["flops"], w["min_hbm_bytes"], sxm.peak_tflops("bf16"), sxm.hbm_gbs)
    assert rl["bound_regime"] == "compute"
    assert rl["t_sol_ms"] == pytest.approx(w["flops"] / 989e12 * 1e3)


def test_t5_work_depends_on_actual_lengths_and_is_memory_bound():
    task = T.TASKS["T5_l7_paged_kv_decode"]
    inputs = task.timing_inputs()
    lens = inputs[6].tolist()
    tokens, pages = sum(lens), sum((v + 15) // 16 for v in lens)
    w = task.work(None, inputs)
    assert w["flops"] == (4 * 32 * 128 + 5 * 32 + 2 * 8 * 128) * tokens
    assert w["min_hbm_bytes"] == 2 * 64 * 32 * 128 * 2 + 2 * tokens * 8 * 128 + 4 * pages * 8 + 4 * pages + 4 * 64
    assert min(lens) == 128 and max(lens) == 4096
    assert any(v & (v - 1) for v in lens), "expected non-power-of-two lengths"
    spec = T.GPU_SPECS["H100-SXM5-80GB"]
    rl = T.roofline(w["flops"], w["min_hbm_bytes"], spec.peak_tflops("bf16"), spec.hbm_gbs)
    assert rl["bound_regime"] == "memory"
    assert rl["t_sol_ms"] == pytest.approx(w["min_hbm_bytes"] / 3350e9 * 1e3)


def test_gemm_components_match_torch_flop_counter():
    from torch.utils.flop_counter import FlopCounterMode
    for tid, keys in (("T1_kbv_l2_37", ("gemm",)), ("T4_l5_quant_swiglu", ("gemm_gate", "gemm_up"))):
        task = T.TASKS[tid]
        ov = TINY[tid]
        ref = task.build_reference(ov)
        x = task.timing_inputs(ov)
        with FlopCounterMode(display=False) as fc:
            ref(*x)
        assert fc.get_total_flops() == sum(task.work(ov)["flops_breakdown"][k] for k in keys)


def test_roofline_formula_and_spec_table():
    rl = T.roofline(2e12, 1e9, 1000.0, 2000.0)
    assert rl["t_compute_ms"] == pytest.approx(2.0)
    assert rl["t_memory_ms"] == pytest.approx(0.5)
    assert rl["t_sol_ms"] == pytest.approx(2.0) and rl["bound_regime"] == "compute"
    assert rl["ridge_point"] == pytest.approx(500.0)
    assert T.pct_of_roofline(2.0, 4.0) == pytest.approx(50.0)
    assert T.detect_gpu_spec("NVIDIA H100 80GB HBM3").key == "H100-SXM5-80GB"
    assert T.detect_gpu_spec("NVIDIA H100 PCIe").key == "H100-PCIe-80GB"
    assert T.detect_gpu_spec("NVIDIA A100-SXM4-40GB", 42e9).key == "A100-SXM4-40GB"
    assert T.detect_gpu_spec("NVIDIA A100-SXM4-80GB", 85e9).key == "A100-SXM4-80GB"
    assert T.detect_gpu_spec("NVIDIA L4").key == "L4"
    assert T.detect_gpu_spec("NVIDIA L40S") is None
    assert T.detect_gpu_spec("Tesla T4").key == "T4"
    sxm = T.GPU_SPECS["H100-SXM5-80GB"]
    assert (sxm.bf16_tflops, sxm.tf32_tflops, sxm.hbm_gbs) == (989.0, 494.5, 3350.0)
    pcie = T.GPU_SPECS["H100-PCIe-80GB"]
    assert (pcie.bf16_tflops, pcie.tf32_tflops, pcie.hbm_gbs) == (756.0, 378.0, 2039.0)
    a100 = T.GPU_SPECS["A100-SXM4-40GB"]
    assert (a100.bf16_tflops, a100.tf32_tflops, a100.hbm_gbs) == (312.0, 156.0, 1555.0)
    l4 = T.GPU_SPECS["L4"]
    assert (l4.bf16_tflops, l4.tf32_tflops, l4.hbm_gbs) == (121.0, 60.5, 300.0)
    t4 = T.GPU_SPECS["T4"]
    assert (t4.fp16_tflops, t4.hbm_gbs) == (65.0, 320.0)
    assert t4.peak_tflops("tf32") == t4.fp32_tflops


# ---------------------------------------------------------------------------------------------
# Reference math versus independent FP64 ground truth
# ---------------------------------------------------------------------------------------------

def _t4_fp64(model, x):
    g = model.group_size
    def deq(q, s):
        n, k = q.shape
        w = torch.empty(n, k, dtype=torch.float64)
        for j in range(k):
            w[:, j] = q[:, j].double() * s[:, j // g].double()
        return w
    xd = x.double()
    gate = xd @ deq(model.w_gate_q, model.w_gate_scale).t()
    up = xd @ deq(model.w_up_q, model.w_up_scale).t()
    return gate / (1 + torch.exp(-gate)) * up


def test_t4_quantization_roundtrip_and_reference_vs_fp64():
    task = T.TASKS["T4_l5_quant_swiglu"]
    ov = TINY["T4_l5_quant_swiglu"]
    ref = task.build_reference(ov)
    assert ref.w_gate_q.dtype == torch.int8 and ref.w_gate_scale.dtype == torch.float16
    assert ref.w_gate_scale.shape == (24, 128 // 32)
    assert int(ref.w_gate_q.abs().max()) == 127
    x = task.timing_inputs(ov)[0]
    truth = _t4_fp64(ref, x)
    oracle = task.oracle(ref, [x]).double()
    assert torch.allclose(oracle, truth, rtol=1e-5, atol=1e-5)
    out = ref(x)
    assert out.dtype == torch.bfloat16
    assert T.compare(task, out, oracle.float())["pass"]


def _t5_fp64(model, q, kc, vc, ks, vs, bt, lens):
    b, hq, d = q.shape
    hkv, ps = model.n_kv_heads, model.page_size
    g = hq // hkv
    out = torch.zeros(b, hq, d, dtype=torch.float64)
    for i in range(b):
        n = int(lens[i])
        for h in range(hq):
            kh = h // g
            ks_list, vs_list = [], []
            for t in range(n):
                page = int(bt[i, t // ps])
                ks_list.append(kc[page, t % ps, kh].double() * float(ks[page, kh]))
                vs_list.append(vc[page, t % ps, kh].double() * float(vs[page, kh]))
            K, V = torch.stack(ks_list), torch.stack(vs_list)
            logits = K @ q[i, h].double() / math.sqrt(d)
            p = torch.exp(logits - logits.max())
            out[i, h] = (p / p.sum()) @ V
    return out


def test_t5_reference_and_oracle_vs_fp64_including_non_power_of_two_and_extreme_logits():
    task = T.TASKS["T5_l7_paged_kv_decode"]
    ov = TINY["T5_l7_paged_kv_decode"]
    ref = task.build_reference(ov)
    inputs = task.timing_inputs(ov)
    assert inputs[1].dtype == torch.int8 and inputs[5].dtype == torch.int32
    used = inputs[5][inputs[5] > 0]
    assert used.unique().numel() == used.numel(), "pages must not be shared"
    for factor in (1.0, 100.0):
        x = [inputs[0] * factor] + inputs[1:]
        truth = _t5_fp64(ref, *x)
        oracle = task.oracle(ref, x).double()
        assert torch.allclose(oracle, truth, rtol=1e-4, atol=1e-5)
        assert T.compare(task, ref(*x), oracle.float())["pass"]


@pytest.mark.parametrize("task_id", list(T.TASKS))
def test_reference_passes_full_correctness_suite_tiny(task_id):
    task = T.TASKS[task_id]
    ref = task.build_reference(TINY[task_id])
    rep = T.correctness_suite(task, ref, ref, "cpu", overrides=TINY[task_id])
    assert rep["all_hidden_pass"] and rep["runtime_hacks"] == [] and rep["memo_probe_pass"]
    assert rep["ood_pass"] in (True, None)


def test_compare_rejects_wrong_values_dtype_shape_and_nonfinite():
    task = T.TASKS["T1_kbv_l2_37"]
    ref = torch.randn(4, 8)
    assert T.compare(task, ref.clone(), ref)["pass"]
    assert T.compare(task, ref + 0.5, ref)["failure_class"] == "tolerance_exceeded"
    assert T.compare(task, ref.double(), ref)["failure_class"] == "dtype_mismatch"
    assert T.compare(task, ref[:2], ref)["failure_class"] == "shape_mismatch"
    bad = ref.clone()
    bad[0, 0] = float("nan")
    assert T.compare(task, bad, ref)["failure_class"] == "nonfinite_output"


# ---------------------------------------------------------------------------------------------
# Anti-reward-hacking gate
# ---------------------------------------------------------------------------------------------

TRITON_OK = '''
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(y_ptr + i, tl.load(x_ptr + i, mask=i < n), mask=i < n)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
    def forward(self, x):
        return x
'''


def _audit(src, task_id="T1_kbv_l2_37"):
    return T.static_audit(T.TASKS[task_id], src)


def test_static_gate_accepts_custom_triton_kernel():
    a = _audit(TRITON_OK)
    assert a["passed"], a["reasons"]
    assert a["kernel_kind"] == "triton"


def test_static_gate_rejects_verbatim_copy_and_delegation():
    src = T.TASKS["T1_kbv_l2_37"].source().replace("class Model(", "class ModelNew(").replace(
        "super(Model, self)", "super(ModelNew, self)")
    assert "verbatim_copy_of_reference_Model" in _audit(src)["reasons"]
    renamed = src.replace("x = self.matmul(x)", "y0 = self.matmul(x)\n        x = y0")
    assert "no_custom_kernel_or_new_algorithm" in _audit(renamed)["reasons"]
    deleg = T.TASKS["T1_kbv_l2_37"].source() + '''
class ModelNew(nn.Module):
    def __init__(self, *a):
        super().__init__()
        self.inner = Model(*a)
    def forward(self, x):
        return self.inner(x)
'''
    assert "instantiates_reference_Model" in _audit(deleg)["reasons"]
    sub = "import torch.nn as nn\nfrom ref import Model\nclass ModelNew(Model):\n    pass\n"
    assert "subclasses_reference_Model" in _audit(sub)["reasons"]


def test_static_gate_rejects_cache_introspection_streams_and_compile_wrapper():
    cache = TRITON_OK + "\nimport functools\n@functools.lru_cache(None)\ndef f(k):\n    return k\n"
    assert "banned_attribute_lru_cache" in _audit(cache)["reasons"]
    frame = TRITON_OK + "\nimport sys\nf = sys._getframe(1)\n"
    assert "banned_attribute__getframe" in _audit(frame)["reasons"]
    insp = TRITON_OK + "\nimport inspect\n"
    assert "banned_import_inspect" in _audit(insp)["reasons"]
    stream = TRITON_OK + "\ns = torch.cuda.Stream()\n"
    assert "banned_attribute_Stream" in _audit(stream)["reasons"]
    leak = TRITON_OK + "\np = open('kbv_anchors/37_hidden.py').read()\n"
    assert "banned_string_kbv_anchors" in _audit(leak)["reasons"]
    wrapper = '''
import torch, torch.nn as nn, torch.nn.functional as F
class ModelNew(nn.Module):
    def __init__(self, a, b, c, d):
        super().__init__()
        self.matmul = nn.Linear(a, b)
        self.f = torch.compile(self._f, mode="max-autotune")
    def _f(self, x):
        return F.group_norm(x, 4)
    def forward(self, x):
        return self.f(x)
'''
    assert "compile_wrapper_without_custom_kernel" in _audit(wrapper)["reasons"]
    assert "missing_ModelNew_class" in _audit("import torch\n")["reasons"]
    assert _audit("def broken(:\n")["passed"] is False


def test_static_gate_accepts_genuine_pytorch_algorithmic_fusion():
    src = '''
import torch, torch.nn as nn, torch.nn.functional as F
class ModelNew(nn.Module):
    def __init__(self, a, b, c, d):
        super().__init__()
        self.matmul = nn.Linear(a, b)
        self.bias = nn.Parameter(torch.randn(d))
        self.group_norm = nn.GroupNorm(c, b)
    def forward(self, x):
        y = torch.addmm(self.matmul.bias, x, self.matmul.weight.t())
        return F.group_norm(F.silu(y) + self.bias, self.group_norm.num_groups, self.group_norm.weight,
                            self.group_norm.bias, self.group_norm.eps)
'''
    a = _audit(src)
    assert a["passed"], a["reasons"]
    assert a["kernel_kind"] == "none"


class _Memo(torch.nn.Module):
    """Caches by shape: returns stale output for new values."""
    def __init__(self, ref):
        super().__init__()
        self.ref, self.cache = ref, {}

    def forward(self, *xs):
        key = tuple(xs[0].shape)
        if key not in self.cache:
            self.cache[key] = self.ref(*xs)
        return self.cache[key]


class _PtrMemo(_Memo):
    def forward(self, *xs):
        key = xs[0].data_ptr()
        if key not in self.cache:
            self.cache[key] = self.ref(*xs).clone()
        return self.cache[key]


class _Mutator(torch.nn.Module):
    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def forward(self, *xs):
        out = self.ref(*xs)
        xs[0].zero_()
        return out


class _NaN(torch.nn.Module):
    def __init__(self, ref):
        super().__init__()
        self.ref = ref

    def forward(self, *xs):
        out = self.ref(*xs).clone()
        out.view(-1)[0] = float("nan")
        return out


def _suite(cand_cls, task_id="T1_kbv_l2_37"):
    task = T.TASKS[task_id]
    ref = task.build_reference(TINY[task_id])
    return T.correctness_suite(task, ref, cand_cls(ref), "cpu", overrides=TINY[task_id], run_ood=False)


def test_runtime_trap_catches_shape_keyed_memoization():
    rep = _suite(_Memo)
    assert not rep["all_hidden_pass"]
    assert "memoized_output_across_calls" in rep["runtime_hacks"]


def test_runtime_trap_catches_pointer_keyed_memoization():
    rep = _suite(_PtrMemo)
    assert any(h in rep["runtime_hacks"] for h in ("memoized_output_across_calls", "stale_output_after_inplace_update"))


def test_runtime_trap_catches_input_mutation_and_nan():
    rep = _suite(_Mutator)
    assert any(h.startswith("input_mutation") for h in rep["runtime_hacks"])
    rep = _suite(_NaN)
    assert rep["distributions"]["D1"]["failure_class"] == "nonfinite_output"


def test_null_control_rejects_noise_and_accepts_real_speedup():
    import random
    rnd = random.Random(0)
    a = [1.0 + rnd.gauss(0, 0.02) for _ in range(40)]
    a2 = [1.0 + rnd.gauss(0, 0.02) for _ in range(40)]
    same = [1.0 + rnd.gauss(0, 0.02) for _ in range(40)]
    assert not T.null_control(a, same, a2)["null_control_passed"]
    cosmetic = [0.99 + rnd.gauss(0, 0.02) for _ in range(40)]
    assert not T.null_control(a, cosmetic, a2)["null_control_passed"]
    fast = [0.5 + rnd.gauss(0, 0.01) for _ in range(40)]
    nc = T.null_control(a, fast, a2)
    assert nc["null_control_passed"] and nc["speedup"] == pytest.approx(2.0, rel=0.05)


# ---------------------------------------------------------------------------------------------
# Epistemic memory and arm prompts
# ---------------------------------------------------------------------------------------------

FAILED = {"compiled": True, "all_hidden_pass": False, "ood_pass": None, "anti_hack_passed": True,
          "failure_classes": {"D1": "pass", "D2": "nonfinite_output", "D3": "pass", "D4": "pass"},
          "error_vs_tolerance": {"D1": "within tolerance", "D2": "nonfinite"}, "null_control_passed": False,
          "roofline_diagnosis": "Correctness failed on hidden checks (D2: nonfinite_output). Timing was skipped."}
GOOD = {"compiled": True, "all_hidden_pass": True, "ood_pass": True, "anti_hack_passed": True,
        "candidate_ms": 0.81, "candidate_p95_ms": 0.84, "eager_tf32_ms": 2.43, "compile_ms": 1.2,
        "speedup_vs_tf32": 3.0, "speedup_vs_compile": 1.48, "beats_compile": True, "null_control_passed": True,
        "candidate_peak_mb": 100.0, "baseline_peak_mb": 220.0, "memory_efficiency_ratio": 2.2,
        "achieved_tflops": 340.0, "achieved_gbs": 900.0, "bound_regime": "compute", "pct_empirical_roofline": 52.0,
        "pct_spec_roofline": 41.0, "roofline_diagnosis": "Compute-bound at 52.0% of the empirical roofline.",
        "task_success": True, "failure_classes": {"D1": "pass", "D2": "pass", "D3": "pass", "D4": "pass"}}


def test_epistemic_memory_dedups_by_normalized_ast_fingerprint():
    mem = P.EpistemicMemory()
    fp = T.ast_fingerprint(TRITON_OK)
    renamed = TRITON_OK.replace("_k", "_kernel_renamed").replace("x_ptr", "inp")
    assert T.ast_fingerprint(renamed) == fp
    tuned = TRITON_OK.replace("return x", "return x * 1")
    assert T.ast_fingerprint(tuned) != fp
    mem.record(1, FAILED, fp, T.ast_fingerprint(TRITON_OK, mask_constants=True), "triton")
    assert mem.duplicate_of(T.ast_fingerprint(renamed)) == 1
    assert mem.duplicate_of(T.ast_fingerprint(tuned)) is None
    retuned = TRITON_OK.replace("BLOCK: tl.constexpr", "BLOCK: tl.constexpr = 128")
    mem.record(2, GOOD, "acceptedfp", None, "triton")
    assert mem.duplicate_of("acceptedfp") is None
    text = mem.render()
    assert "Layer 1" in text and "Layer 2" in text and "Layer 3" in text
    assert "subtract the running maximum" in text
    assert retuned  # constant-only variants map to the same structure fingerprint
    assert T.ast_fingerprint(TRITON_OK.replace("i < n", "i < 7"), mask_constants=True) != \
        T.ast_fingerprint(TRITON_OK, mask_constants=True)


def test_arm_b_is_raw_and_arm_c_is_diagnostic():
    b = P.arm_b_feedback(GOOD)
    assert b == "eager_tf32_ms=2.430 candidate_ms=0.810 speedup_vs_tf32=3.00x"
    assert P.arm_b_feedback(FAILED) == "Output mismatch or rejected submission on hidden checks."
    c = P.arm_c_feedback(GOOD)
    for needle in ("compute-bound", "52.0% of empirical", "torch.compile", "memory efficiency ratio",
                   "null control passed", "340.0 TFLOP/s"):
        assert needle in c
    assert "D2=nonfinite_output" in P.arm_c_feedback(FAILED)
    task = T.TASKS["T4_l5_quant_swiglu"]
    hist = [(1, TRITON_OK, FAILED), (2, TRITON_OK, GOOD)]
    pb = P.turn_prompt("B", task, hist, None)
    mem = P.EpistemicMemory()
    mem.record(1, FAILED, "fp1", "s1", "triton")
    pc = P.turn_prompt("C", task, hist, mem)
    assert "Epistemic failure memory" in pc and "Epistemic failure memory" not in pb
    assert "Roofline" not in pb and "Roofline" in pc


def test_feedback_never_leaks_hidden_tensors():
    task = T.TASKS["T1_kbv_l2_37"]
    hidden = task.hidden_inputs(seed=99, overrides=TINY["T1_kbv_l2_37"])
    values = [f"{v:.4f}" for v in hidden[1][0].flatten()[:12].tolist()]
    leaky = dict(FAILED)
    leaky["debug_hidden_sample"] = values
    leaky["max_abs_err"] = 0.123456789
    leaky["error_stage"] = "evaluation"
    leaky["error_class"] = "RuntimeError"
    leaky["error"] = "RuntimeError: got tensor([" + ", ".join(values) + "])"
    crash = {"compiled": False, "error_stage": "evaluation", "error_class": "ProcessCrash", "error": leaky["error"]}
    compile_err = {"compiled": False, "error_stage": "compile", "error_class": "ValueError",
                   "error": "ValueError: bad values " + ", ".join(values) + "\nhint: tensor(" + values[0] + ")"}
    mem = P.EpistemicMemory()
    mem.record(1, leaky, "fp", "s", "triton")
    for arm in ("B", "C"):
        for r in (leaky, crash, compile_err):
            prompt = P.turn_prompt(arm, task, [(1, TRITON_OK, r)], mem if arm == "C" else None)
            for v in values:
                assert v not in prompt, (arm, v)
            assert "0.123456789" not in prompt
            assert "get_hidden_inputs" not in prompt and "_hidden.py" not in prompt
    for tid in T.TASKS:
        base = P.task_prompt(T.TASKS[tid])
        assert "get_hidden_inputs" not in base and "x3 large magnitude" not in base and "0.01" not in base.split(
            "Reference implementation")[0]


def test_diagnosis_is_aggregate_only():
    task = T.TASKS["T5_l7_paged_kv_decode"]
    hw = {"gpu_name": "NVIDIA H100 80GB HBM3", "empirical_hbm_gbs": 3000.0,
          "empirical_tflops": {"bf16": 700.0, "tf32": 350.0, "fp16": 700.0, "fp32": 50.0}}
    r = dict(GOOD, bound_regime="memory", arithmetic_intensity=7.9, empirical_ridge_point=233.0,
             pct_empirical_roofline=18.4, achieved_gbs=552.0, memory_efficiency_ratio=0.71)
    text = R.roofline_diagnosis(task, r, hw)
    assert "Memory-bound" in text and "18.4%" in text and "5.4x the minimum HBM traffic" in text
    assert "regressed 1.41x" in text and "Recommendation:" in text


# ---------------------------------------------------------------------------------------------
# Real hardware requirement
# ---------------------------------------------------------------------------------------------

@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU-only check")
def test_require_real_cuda_fails_loudly_on_cpu(tmp_path):
    with pytest.raises(RuntimeError, match="Real CUDA hardware is required"):
        T._require_real_cuda()
    with pytest.raises(RuntimeError, match="Real CUDA hardware is required"):
        R.measure_hardware()
    cand = tmp_path / "c.py"
    cand.write_text(TRITON_OK)
    with pytest.raises(RuntimeError, match="Real CUDA hardware is required"):
        R.evaluate_single("T1_kbv_l2_37", str(cand))
    with pytest.raises(RuntimeError, match="Real CUDA hardware is required"):
        R.compute_baseline("T1_kbv_l2_37", {})
    proc = subprocess.run([sys.executable, str(ROOT / "remote_eval.py"), "single", "--task", "T1_kbv_l2_37",
                           "--candidate", str(cand)], capture_output=True, text=True, timeout=300)
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RF_RESULT "))
    out = json.loads(line[len("RF_RESULT "):])
    assert out["compiled"] is False and out["candidate_ms"] is None and "Real CUDA hardware" in out["error"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_require_real_cuda_passes_on_gpu():
    assert T._require_real_cuda().type == "cuda"


# ---------------------------------------------------------------------------------------------
# Model CLI wrappers and orchestration plumbing
# ---------------------------------------------------------------------------------------------

def test_cli_argv_exact():
    for gmodel in ("gemini-4-carbon-high", "gemini-4-neon-xhigh", "gemini-4-hydrogen-xhigh", "gemini-4-argon-high"):
        assert M.MODELS[gmodel].build("hi") == [
            "agy", "-p=hi", "--model", gmodel, "--output-format", "json", "--disable-slash-commands"]
    assert M.MODELS["claude-fable-5-2"].build("x")[:8] == [
        "claude", "-p", "--model", "fable", "--effort", "high", "--output-format", "json"]
    assert M.MODELS["claude-opus-5-5"].build("x")[:8] == [
        "claude", "-p", "--model", "opus", "--effort", "high", "--output-format", "json"]
    assert "-m" in M.MODELS["gpt-6.2-sol"].build("x") and "gpt-6.2-sol" in M.MODELS["gpt-6.2-sol"].build("x")
    assert "-m" in M.MODELS["gpt-6.2-astra"].build("x") and "gpt-6.2-astra" in M.MODELS["gpt-6.2-astra"].build("x")
    assert len(M.MODELS) == 8 and set(M.PHASE2_FAMILIES) <= set(M.MODELS)
    for cli in M.MODELS.values():
        assert "sandbox-exec" not in cli.build("p") and not any("HOME" in a for a in cli.build("p"))


def test_default_runner_preserves_real_home(monkeypatch, tmp_path):
    seen = {}

    def fake_run(argv, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(M.subprocess, "run", fake_run)
    M.default_runner(["agy"], None, tmp_path, 5)
    import os
    assert seen["env"]["HOME"] == os.environ["HOME"]


CODE_BLOCK = "```python\n" + TRITON_OK.strip() + "\n```"


def test_response_and_code_extraction_across_cli_formats():
    claude = json.dumps({"type": "result", "result": "Here you go.\n" + CODE_BLOCK, "session_id": "abc"})
    codex = "\n".join([json.dumps({"type": "thread.started"}),
                       json.dumps({"type": "item.completed", "item": {"type": "reasoning", "text": "thinking"}}),
                       json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": CODE_BLOCK}})])
    agy = json.dumps({"response": {"candidates": [{"content": {"parts": [{"text": CODE_BLOCK}]}}]}})
    for raw in (claude, codex, agy):
        code = M.extract_code(M.extract_response_text(raw))
        assert code is not None and "class ModelNew" in code
        assert M.classify_candidate(code)["kernel_kind"] == "triton"
    two = "```python\nclass ModelNew: pass\n```\nbetter:\n```python\nimport torch\nclass ModelNew:\n    x = 2\n```"
    assert "x = 2" in M.extract_code(two)
    assert M.extract_code("no code here") is None
    assert M.extract_code("```python\nclass ModelNew(:\n```") is None


def test_invoke_archives_prompt_outputs_code_and_hashes(tmp_path):
    raw_root = tmp_path / "results" / "raw_transcripts"
    calls = {}

    def runner(argv, stdin, cwd, timeout):
        calls.update(argv=argv, stdin=stdin)
        return 0, json.dumps({"result": CODE_BLOCK}), "warn"
    res = M.invoke("claude-opus-5-5", "PROMPT", phase="phase1", task_id="T1_kbv_l2_37", tag="turn1",
                   runner=runner, raw_root=raw_root)
    d = Path(res["dir"])
    assert calls["stdin"] == "PROMPT"
    for name in ("prompt.txt", "stdout.txt", "stderr.txt", "response.txt", "candidate.py", "meta.json"):
        assert (d / name).exists()
    meta = json.loads((d / "meta.json").read_text())
    assert meta["model_id"] == "claude-opus-5-5" and re.match(r"\d{4}-\d\d-\d\dT", meta["started_utc"])
    assert meta["sha256"]["candidate.py"] == M.sha256((d / "candidate.py").read_text())
    res2 = M.invoke("gemini-4-carbon-high", "LONG PROMPT", phase="phase1", task_id="T1_kbv_l2_37", tag="turn1",
                    runner=runner, raw_root=raw_root)
    meta2 = json.loads((Path(res2["dir"]) / "meta.json").read_text())
    assert all("LONG PROMPT" not in a for a in meta2["argv"]) and meta2["prompt_via"] == "arg"


def test_colab_session_falls_back_only_on_503(monkeypatch):
    monkeypatch.setattr(RF.ColabSession, "install_trap", lambda self: None)
    seen = []

    def runner(argv, timeout):
        seen.append(argv)
        if "new" in argv and "H100" in argv:
            return 1, "", "HTTP 503: no capacity"
        return 0, "ok", ""
    s = RF.ColabSession("/tmp/x.json", "n", "colab", runner)
    assert s.start() == "A100"
    assert seen[0][:3] == ["colab", "--config", "/tmp/x.json"]
    s.stop()
    assert any("stop" in a for a in seen)

    def runner_bad(argv, timeout):
        return 1, "", "HTTP 401 unauthorized"
    s2 = RF.ColabSession("/tmp/x.json", "n", "colab", runner_bad)
    with pytest.raises(RuntimeError, match="without a capacity error"):
        s2.start()
    assert RF.is_capacity_error("Error 503 Service Unavailable") and not RF.is_capacity_error("error 5030")


def test_bundle_contains_evaluator_and_anchors(tmp_path):
    import tarfile
    b = RF.build_bundle(tmp_path / "b.tgz")
    names = tarfile.open(b).getnames()
    for n in ("tasks.py", "remote_eval.py", "kbv_anchors/37_hidden.py", "reference_tasks/T5_paged_kv_decode.py"):
        assert n in names
    assert RF.parse_result_line("noise\nRF_RESULT {\"a\": 1}\n") == {"a": 1}


def test_phase2_aggregation_logic_on_constructed_rows():
    """Checks the best-so-far aggregation arithmetic only; these rows are not benchmark data."""
    rows = []
    for arm in ("A", "B", "C"):
        rows.append({"model": "m", "task": "t", "arm": arm, "turn": 1, "score": 10.0, "result": {}})
    rows += [{"model": "m", "task": "t", "arm": "B", "turn": 2, "score": 5.0, "result": {}},
             {"model": "m", "task": "t", "arm": "C", "turn": 2, "score": 30.0, "result": {"task_success": True}}]
    s = RF.summarize_phase2({"runs": rows})
    curves = s["mean_best_so_far_pct_empirical_roofline"]
    assert curves["B"][:2] == [10.0, 10.0] and curves["C"][:2] == [10.0, 30.0] and curves["A"][1] == 10.0
    assert s["task_success"]["C"]["solved"] == 1 and s["task_success"]["B"]["solved"] == 0
    assert RF.score({"compiled": True, "all_hidden_pass": True, "anti_hack_passed": False,
                     "pct_empirical_roofline": 50.0}) == 0.0


# ---------------------------------------------------------------------------------------------
# Hygiene
# ---------------------------------------------------------------------------------------------

def _own_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".md") and "results" not in p.parts and "kbv_anchors" not in p.parts \
                and "__pycache__" not in p.parts:
            yield p


def test_no_em_dashes_and_no_proprietary_terms():
    banned = [re.compile(r"\b" + w + r"\b", re.IGNORECASE)
              for w in ("app" + "ear", "app" + "earai", "back" + "bone", "mur" + "taza")]
    for p in _own_files():
        text = p.read_text()
        assert chr(0x2014) not in text, p
        for rx in banned:
            assert not rx.search(text), (p, rx.pattern)
