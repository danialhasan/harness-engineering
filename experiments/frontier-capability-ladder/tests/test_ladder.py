import ast
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import colab_l4_verifier as gpu
from colab_job import CONFIG, LOCAL_EMPTY, SERVER_EMPTY, stage
import rl_oracle as rl
from run_ladder import MODELS, RAW, ROOT, extract_code
from tasks_ladder import TASKS, TASK_BY_ID


def test_task_count_and_matched_framing():
    assert len(TASKS) == 10
    assert len({task.id[:4] for task in TASKS}) == 8
    for track in ("A", "B"):
        boring, frontier = (TASK_BY_ID[f"{track}-L5-{framing}"] for framing in ("boring", "frontier"))
        assert boring.contract == frontier.contract
        strip_context = lambda s: re.sub(r"^Application context: .*\n\n", "", s, flags=re.M)
        assert strip_context(boring.prompt()) == strip_context(frontier.prompt())
    assert TASK_BY_ID["B-L4"].contract == TASK_BY_ID["B-L5-boring"].contract


def test_real_gpu_gate_never_uses_cpu_or_interpreter(monkeypatch):
    for name in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "TRITON_INTERPRET"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="Colab runtime markers"):
        gpu._require_real_cuda()
    monkeypatch.setenv("COLAB_RELEASE_TAG", "marker")
    monkeypatch.setattr(gpu.importlib.util, "find_spec", lambda _: object())
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    with pytest.raises(RuntimeError, match="interpreter is forbidden"):
        gpu._require_real_cuda()


def test_colab_teardown_trap_and_exact_config():
    shell = (Path(gpu.__file__).parent / "run_colab_ladder.sh").read_text()
    assert CONFIG == "/tmp/colab-ladder.json"
    assert f'trap "$LADDER_COLAB --config {CONFIG} stop -s ladder-l4 || true" EXIT' in shell
    assert shell.count(" exec ") == 1
    assert f"--config {CONFIG} exec -s ladder-l4 --timeout 30" in shell
    assert "DEADLOCK detected" in shell
    assert "new -s ladder-l4 --gpu L4" in shell
    assert LOCAL_EMPTY == "[colab] No active sessions."
    assert SERVER_EMPTY.endswith("on server.")


def test_cross_entropy_reference_and_ignored_gradients():
    x = torch.tensor([[4., -2., 1.], [9., 9., 9.], [-2., 8., 3.]])
    t = torch.tensor([0, -100, 2])
    loss, dx = gpu.ce_baseline(torch, x, t)
    target = torch.nn.functional.one_hot(t[[0, 2]], 3) * 0.9 + 0.1 / 3
    expected = -(target * x[[0, 2]].log_softmax(-1)).sum(-1).mean()
    torch.testing.assert_close(loss, expected)
    assert int(dx[1].count_nonzero()) == 0
    torch.testing.assert_close(dx[[0, 2]], (x[[0, 2]].softmax(-1) - target) / 2)
    loss, dx = gpu.ce_baseline(torch, x, torch.full((3,), -100))
    assert loss.isnan() and not dx.any()


def test_attention_reference_uses_causality_and_head_mapping():
    q = torch.zeros(1, 8, 132, 64, dtype=torch.half)
    k = torch.zeros(1, 2, 132, 64, dtype=torch.half)
    v = k.clone()
    v[:, 0, :, :] = torch.arange(132).view(1, -1, 1)
    v[:, 1, :, :] = -v[:, 0]
    y = gpu.attn_baseline(torch, q, k, v)
    assert torch.equal(y[0, :4, 0], torch.zeros(4, 64, dtype=torch.half))
    assert float(y[0, 3, 131, -1]) == (131 + 4) / 2
    assert float(y[0, 4, 131, -1]) == -(131 + 4) / 2


def test_delta_reference_preserves_unaccepted_state_and_step_formula():
    S = torch.eye(64).repeat(2, 1, 1, 1)
    q = torch.zeros(2, 2, 1, 64)
    q[..., 0] = 9
    v = q.clone()
    beta = torch.full((2, 2, 1), 0.5)
    g = torch.full((2, 2, 1), -12.)
    out, end = gpu.delta_baseline(torch, S, q, q, v, g, beta, torch.tensor([0, 1]))
    assert torch.equal(end[0], S[0]) and not out[0].any() and not out[1, 1].any()
    expected_diag = torch.tensor(4.5 + 0.5 * torch.exp(torch.tensor(-12.)).item())
    torch.testing.assert_close(end[1, 0, 0, 0], expected_diag)
    torch.testing.assert_close(out[1, 0, 0, 0], expected_diag / 8)


def test_swiglu_reference_group_scales_and_zero():
    x = torch.ones(2, 64, dtype=torch.half)
    gate = torch.ones(2, 64, dtype=torch.int8)
    scale = torch.tensor([[0, 0], [0, 1 / 32]], dtype=torch.half)
    y = gpu.swiglu_baseline(torch, x, gate, scale, gate, scale)
    assert torch.equal(y[:, 0], torch.zeros(2, dtype=torch.half))
    torch.testing.assert_close(y[:, 1], torch.full((2,), torch.sigmoid(torch.tensor(1.)).item(),
                                                 dtype=torch.half))


def test_vtrace_targets_gradients_and_truncation():
    assert rl.vtrace_exact(rl.vtrace_reference)["max_finite_difference_error"] < 1e-8
    rewards = torch.tensor([[1.], [25.]])
    zero = torch.zeros_like(rewards)
    value, _ = rl.vtrace_targets(rewards, zero, torch.ones_like(zero) * 2, zero, zero,
                                 torch.tensor([[False], [True]]), torch.tensor([[True], [False]]),
                                 torch.ones_like(zero, dtype=torch.bool), gamma=0.5)
    assert torch.equal(value, torch.tensor([[2.], [25.]]))


def test_sac_exact_oracle_and_seeded_convergence():
    assert rl.sac_exact(rl.gaussian_reference, rl.sac_reference)["exact_twin_target_and_optimizer_steps"]
    assert all(rl.sac_learning(rl.sac_reference, seed)["passed"] for seed in rl.SEEDS)


@pytest.mark.parametrize("harder", [False, True])
def test_group_ratio_reference_and_seeded_convergence(harder):
    assert rl.dapo_exact(rl.dapo_reference, harder)["max_abs_loss_error"] <= 1e-5
    assert all(rl.dapo_learning(rl.dapo_reference, seed, harder)["passed"] for seed in rl.SEEDS)


def test_vtrace_seeded_convergence():
    assert all(rl.vtrace_learning(rl.vtrace_reference, seed)["passed"] for seed in rl.SEEDS)


def test_cli_extracts_json_and_json_lines_without_using_tool_text():
    source = "def candidate(x):\n    return x"
    fenced = f"```python\n{source}\n```"
    opus = {"result": fenced, "modelUsage": {"claude-opus-5-5": {}}}
    codex = {"type": "item.completed", "item": {"type": "agent_message", "text": fenced}}
    gemini = {"response": fenced, "model": "gemini-4-neon-high"}
    for payload in (opus, codex, gemini):
        found, _ = extract_code((json.dumps(payload) + "\n").encode(), ("candidate",))
        assert found == source + "\n"
    assert extract_code(json.dumps(dict(type="error", text=fenced)).encode(), ("candidate",))[0] is None


def test_finished_transcript_hashes():
    for model in MODELS:
        for task in TASKS:
            bundle = RAW / model / task.id
            path = bundle / "metadata.json"
            if not path.exists():
                continue
            payload = json.loads(path.read_text())
            if payload.get("runner") == "antigravity_swarm_native":
                assert payload["timeout_seconds"] in (0, 180)
            else:
                assert payload["timeout_seconds"] == 180
            assert sha256((bundle / "prompt.txt").read_bytes()).hexdigest() == payload["prompt_sha256"]
            assert sha256((bundle / "response.raw").read_bytes()).hexdigest() == payload["response_sha256"]
            if payload["candidate_sha256"]:
                assert sha256((bundle / "candidate.py").read_bytes()).hexdigest() == payload["candidate_sha256"]


def test_colab_payload_preserves_exact_sources_and_candidate_bytes():
    if not all((RAW / model / task.id / "metadata.json").is_file()
               for model in MODELS for task in TASKS):
        pytest.skip("Run generation to populate the staged candidate manifest")
    work = ROOT / ".scratch"
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as directory:
        path = Path(directory)
        manifest = stage(path)
        assert len(manifest) == len(MODELS) * len(TASKS)
        cell = ast.parse((path / "remote_job.py").read_text())
        encoded = ast.literal_eval(cell.body[0].value)
        bundle = path / "inputs.tar.gz"
        assert base64.b64decode(encoded) == bundle.read_bytes()
        with tarfile.open(bundle) as archive:
            staged_manifest = json.load(archive.extractfile("manifest.json"))
            assert staged_manifest == manifest
            for row in manifest:
                if "path" in row:
                    digest = sha256(archive.extractfile(row["path"]).read()).hexdigest()
                    assert digest == row["candidate_sha256"]


def test_group_ratio_oracle_accepts_higher_precision_scalar():
    def double_precision(logp, previous, reference, rewards, *args):
        return rl.dapo_reference(logp.double(), previous.double(), reference.double(),
                                 rewards.double(), *args)

    assert rl.dapo_exact(double_precision, True)["max_abs_loss_error"] <= 1e-5
