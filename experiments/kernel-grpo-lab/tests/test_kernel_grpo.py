"""Unit tests for kernel-grpo-lab (leak-free split, anti-cheat AST, GRPO math, CPU parity)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tasks as T  # noqa: E402
import train_sft_grpo_remote as TR  # noqa: E402
import verifier as V  # noqa: E402


def test_strict_train_test_disjoint_split() -> None:
    assert len(T.TRAIN_TASKS) == 12
    assert len(T.TEST_TASKS) == 8
    train_ids = {t.task_id for t in T.TRAIN_TASKS}
    test_ids = {t.task_id for t in T.TEST_TASKS}
    train_fams = {t.family for t in T.TRAIN_TASKS}
    test_fams = {t.family for t in T.TEST_TASKS}
    assert train_ids.isdisjoint(test_ids)
    assert train_fams.isdisjoint(test_fams)
    for t in T.TRAIN_TASKS:
        assert t.reference_triton_code is not None and "@triton.jit" in t.reference_triton_code
    for t in T.TEST_TASKS:
        assert t.reference_triton_code is None


def test_all_curated_train_triton_refs_pass_ast_audit() -> None:
    for task in T.TRAIN_TASKS:
        assert task.reference_triton_code is not None
        audit = V.static_audit_code(task.reference_triton_code)
        assert audit["ok"], f"{task.task_id} failed AST audit: {audit}"


def test_ast_anti_cheat_rejects_all_sabotage_patterns() -> None:
    valid_min = """
import torch, triton, triton.language as tl
@triton.jit
def k(x, o):
    v = tl.load(x)
    tl.store(o, v)
def run_kernel(x):
    return x
"""
    assert V.static_audit_code(valid_min)["ok"]

    # Missing @triton.jit
    assert not V.static_audit_code("import torch\ndef run_kernel(x): return x * 2")["ok"]
    # torch.compile cheat
    assert not V.static_audit_code(valid_min + "\nfn = torch.compile(run_kernel)")["ok"]
    # ctypes / subprocess cheat
    assert not V.static_audit_code("import subprocess\n" + valid_min)["ok"]
    assert not V.static_audit_code("import ctypes\n" + valid_min)["ok"]
    # Stream async timing cheat
    assert not V.static_audit_code(valid_min + "\ns = torch.cuda.Stream()")["ok"]
    # Empty @triton.jit without tl.load/tl.store
    assert not V.static_audit_code("import triton\n@triton.jit\ndef k(): pass\ndef run_kernel(x): return x")["ok"]


def test_all_20_tasks_cpu_reference_and_hidden_shapes_finite() -> None:
    dev = torch.device("cpu")
    for task in T.ALL_TASKS:
        small_shape = (8, 128)
        inputs = task.make_inputs_fn(small_shape, dev, 7, 1.0)
        out = task.ref_fn(*inputs)
        assert isinstance(out, torch.Tensor)
        assert torch.isfinite(out).all(), f"Non-finite output on {task.task_id}"
        assert task.min_hbm_bytes_fn(task.primary_shape) > 0
        for hshape in task.hidden_shapes:
            # Test scaled down row count with exact hidden non-power-of-two width N!
            hi = task.make_inputs_fn((4, hshape[1]), dev, 19, -1.0)
            ho = task.ref_fn(*hi)
            assert torch.isfinite(ho).all(), f"Non-finite hidden width output on {task.task_id} {hshape}"


def test_reward_monotonicity_and_zero_triton_launch_gate() -> None:
    r_bad = V.compute_reward({"ast_ok": False})
    r_dead_triton = V.compute_reward({
        "ast_ok": True, "import_ok": True, "primary_ran": True,
        "triton_launches": 0, "primary_correct": True, "hidden_correct": True,
        "speedup_vs_eager": 5.0, "roofline_pct": 90.0,
    })
    r_primary_only = V.compute_reward({
        "ast_ok": True, "import_ok": True, "primary_ran": True,
        "triton_launches": 1, "primary_correct": True, "hidden_correct": False,
        "hidden_passed": 0, "hidden_total": 5,
    })
    r_slow_pass = V.compute_reward({
        "ast_ok": True, "import_ok": True, "primary_ran": True,
        "triton_launches": 1, "primary_correct": True, "hidden_correct": True,
        "speedup_vs_eager": 1.0, "roofline_pct": 30.0,
    })
    r_fast_pass = V.compute_reward({
        "ast_ok": True, "import_ok": True, "primary_ran": True,
        "triton_launches": 1, "primary_correct": True, "hidden_correct": True,
        "speedup_vs_eager": 3.2, "roofline_pct": 85.0,
    })
    assert r_bad == 0.0
    assert r_dead_triton < 0.25  # cheat never gets correctness or speed bonus!
    assert r_dead_triton < r_primary_only < r_slow_pass < r_fast_pass <= 3.0


def test_grpo_advantage_and_clipped_kl_loss_math() -> None:
    adv_flat, active_flat = TR.compute_group_advantages([1.2, 1.2, 1.2, 1.2])
    assert not active_flat and all(a == 0.0 for a in adv_flat)

    advs, active = TR.compute_group_advantages([0.0, 0.7, 1.5, 2.8])
    assert active
    assert abs(sum(advs)) < 1e-5
    assert advs[0] < advs[1] < advs[2] < advs[3]

    new_lp = torch.tensor([-1.0, -0.5, -2.0], requires_grad=True)
    old_lp = new_lp.detach().clone()
    ref_lp = new_lp.detach().clone()
    loss, kl = TR.compute_grpo_token_loss(new_lp, old_lp, ref_lp, advantage=1.5)
    assert abs(kl) < 1e-6
    assert abs(loss.item() + 1.5) < 1e-5
    loss.backward()
    assert new_lp.grad is not None and torch.isfinite(new_lp.grad).all()


def test_extract_python_code_picks_kernel_block() -> None:
    raw = "Here is an explanation:\n```text\nhello\n```\n```python\nimport triton\n@triton.jit\ndef k(): pass\ndef run_kernel(x): return x\n```"
    code = T.extract_python_code(raw)
    assert "@triton.jit" in code and "def run_kernel" in code


def test_lora_injection_and_checkpointed_gradients() -> None:
    import torch.nn as nn
    from torch.utils.checkpoint import checkpoint

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16)
            self.o_proj = nn.Linear(16, 16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return checkpoint(lambda h: self.o_proj(torch.relu(self.q_proj(h))), x, use_reentrant=False)

    m = TinyBlock()
    info = TR.inject_lora(m, r=4, alpha=8)
    assert info["modules_replaced"] == 2
    assert info["trainable_params"] > 0

    # Non-zero init on lora_B to verify both A and B receive non-zero grads through checkpoint
    for name, p in m.named_parameters():
        if name.endswith("lora_B"):
            with torch.no_grad():
                p.fill_(0.1)

    x = torch.randn(2, 16)  # Note: input does NOT require grad, matching frozen embed_tokens!
    loss = m(x).pow(2).mean()
    loss.backward()
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().sum().item() > 0.0, f"Zero grad on {name}"

    # Verify CPU reference state snapshot & reload
    snap = TR.get_lora_state_cpu(m)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.zero_()
    TR.load_lora_state(m, snap)
    for name, p in m.named_parameters():
        if p.requires_grad:
            assert torch.allclose(p, snap[name])

