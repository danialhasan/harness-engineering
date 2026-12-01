"""Real PyTorch gradient SFT + Live-Silicon Verifier-Guided GRPO for GPU kernels.

Runs on a single live CUDA GPU (24 GB L4, 40/80 GB A100, or 80 GB H100):
  Stage 0: Empirical HBM roofline calibration, PyTorch eager & torch.compile
           baselines, and live-GPU verification of all 12/12 curated train
           Triton references (isolated subprocess before model load).
  Stage 1: Base untuned Qwen2.5-Coder-3B-Instruct eval on 8 strictly held-out
           unseen kernel operator families (pass@1 greedy + pass@4 sampled).
  Stage 2: Curated execution-verified SFT warm-start (pure-PyTorch LoRA on
           the 12 train tasks only) + held-out eval on the 8 unseen test tasks.
  Stage 3: Live-silicon verifier-guided GRPO (group rollouts verified in
           isolated CUDA subprocesses with AST anti-cheat, Triton launch hooks,
           hidden non-power-of-two/scale checks, and empirical roofline rewards)
           + final held-out eval comparing Base vs SFT vs SFT+GRPO.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import tasks as T  # noqa: E402
import verifier as V  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA (zero peft/accelerate dependency drift, instant ref swap)
# ---------------------------------------------------------------------------

LORA_TARGET_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = float(alpha) / float(r)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        dev = base.weight.device
        # Keep LoRA adapters in float32 for clean AdamW precision on BF16 base weights
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        xd = self.dropout(x).to(torch.float32)
        delta = F.linear(F.linear(xd, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora(model: nn.Module, r: int = 16, alpha: int = 32) -> dict[str, int]:
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and name.endswith(LORA_TARGET_SUFFIXES):
            parent_name, _, child_name = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child_name, LoRALinear(module, r=r, alpha=alpha))
            replaced += 1
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "modules_replaced": replaced,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
    }


def get_lora_state_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if v.requires_grad
    }


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    param_map = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            param_map[k].copy_(v.to(device=param_map[k].device, dtype=param_map[k].dtype))


# ---------------------------------------------------------------------------
# GRPO Math Primitives (pure, unit-testable on CPU)
# ---------------------------------------------------------------------------

def compute_group_advantages(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Compute within-group normalized advantages. Returns (advantages, active_flag)."""
    if not rewards:
        return [], False
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < 1e-5:
        return [0.0 for _ in rewards], False
    return [(r - mean_r) / (std_r + eps) for r in rewards], True


def compute_grpo_token_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantage: float,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
) -> tuple[torch.Tensor, float]:
    """PPO-clipped GRPO surrogate + Schulman k3 unbiased KL penalty."""
    log_ratio = (new_logprobs - old_logprobs).clamp(-10.0, 10.0)
    ratio = torch.exp(log_ratio)
    adv = torch.tensor(advantage, device=new_logprobs.device, dtype=new_logprobs.dtype)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_obj = torch.minimum(surr1, surr2)

    ref_diff = (ref_logprobs - new_logprobs).clamp(-10.0, 10.0)
    kl_k3 = torch.exp(ref_diff) - ref_diff - 1.0
    loss = -(policy_obj - beta_kl * kl_k3).mean()
    return loss, float(kl_k3.mean().detach().item())


def geometric_mean(vals: list[float]) -> float | None:
    pos = [v for v in vals if v is not None and v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


# ---------------------------------------------------------------------------
# Prompt formatting, batched generation, and exact completion logprobs
# ---------------------------------------------------------------------------

def build_chat_prompt_ids(tokenizer, task: T.KernelTask, variant: int = 0) -> list[int]:
    messages = [
        {"role": "system", "content": T.SYSTEM_PROMPT},
        {"role": "user", "content": T.format_task_prompt(task, variant=variant)},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def completion_token_logprobs(
    model: nn.Module,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Compute differentiable per-token log-probabilities for comp_ids given prompt_ids."""
    full_ids = prompt_ids + comp_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits = model(input_ids=inp, use_cache=False).logits[0]  # (L, V)
    p_len = len(prompt_ids)
    c_len = len(comp_ids)
    # Logits at [p_len - 1 : p_len - 1 + c_len] predict tokens at [p_len : p_len + c_len]
    pred_logits = logits[p_len - 1 : p_len - 1 + c_len].float()
    targets = inp[0, p_len : p_len + c_len]
    log_probs = F.log_softmax(pred_logits, dim=-1)
    return log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def generate_completions(
    model: nn.Module,
    tokenizer,
    prompt_ids_list: list[list[int]],
    device: torch.device,
    *,
    max_new_tokens: int = 768,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    seed: int = 42,
    max_batch_size: int = 4,
) -> list[tuple[list[int], str]]:
    """Left-padded chunked batched generation returning (completion_token_ids, decoded_text)."""
    model.eval()
    prev_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    raw_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    eos_set = set(raw_eos) if isinstance(raw_eos, (list, tuple, set)) else ({raw_eos} if raw_eos is not None else set())
    if tokenizer.eos_token_id is not None:
        eos_set.add(tokenizer.eos_token_id)
    fallback_eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else next(iter(eos_set), 0)

    results: list[tuple[list[int], str]] = []
    for chunk_start in range(0, len(prompt_ids_list), max_batch_size):
        chunk_prompts = prompt_ids_list[chunk_start : chunk_start + max_batch_size]
        max_p = max(len(p) for p in chunk_prompts)
        input_ids = torch.full((len(chunk_prompts), max_p), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(chunk_prompts), max_p), dtype=torch.long, device=device)
        for i, pids in enumerate(chunk_prompts):
            input_ids[i, max_p - len(pids) :] = torch.tensor(pids, dtype=torch.long, device=device)
            attn_mask[i, max_p - len(pids) :] = 1

        torch.manual_seed(seed + chunk_start)
        torch.cuda.manual_seed_all(seed + chunk_start)
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": max_new_tokens,
            "pad_token_id": pad_id,
            "eos_token_id": tokenizer.eos_token_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
        else:
            gen_kwargs["do_sample"] = False

        out_ids = model.generate(**gen_kwargs)
        for i in range(len(chunk_prompts)):
            comp = out_ids[i, max_p:].tolist()
            trimmed: list[int] = []
            for tok in comp:
                trimmed.append(tok)
                if tok in eos_set:
                    break
            if not trimmed:
                trimmed = [fallback_eos]
            text = tokenizer.decode(trimmed, skip_special_tokens=True)
            results.append((trimmed, text))
        del input_ids, attn_mask, out_ids
    tokenizer.padding_side = prev_pad_side
    return results


# ---------------------------------------------------------------------------
# Held-Out Evaluation Suite (identical across Base, SFT, and SFT+GRPO)
# ---------------------------------------------------------------------------

def evaluate_heldout(
    stage_name: str,
    model: nn.Module,
    tokenizer,
    calibration: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    *,
    num_samples_passk: int = 4,
    max_new_tokens: int = 768,
    bench_iters: int = 20,
) -> dict[str, Any]:
    t0 = time.time()
    hbm_gbs = float(calibration["hardware"]["empirical_hbm_gbs"])
    baselines = calibration["baselines"]

    per_task: list[dict[str, Any]] = []
    p1_ast = p1_launch = p1_prim = p1_hidden = 0
    pk_hidden = 0
    p1_rewards: list[float] = []
    p1_speedups_eager: list[float] = []
    p1_speedups_compile: list[float] = []
    p1_roofs: list[float] = []
    pk_best_rewards: list[float] = []
    pk_best_speedups_eager: list[float] = []
    pk_best_speedups_compile: list[float] = []
    pk_best_roofs: list[float] = []

    for idx, task in enumerate(T.TEST_TASKS):
        base = baselines[task.task_id]
        prompt_ids = build_chat_prompt_ids(tokenizer, task, variant=0)

        # 1. Greedy pass@1
        (_, greedy_text) = generate_completions(
            model, tokenizer, [prompt_ids], device,
            max_new_tokens=max_new_tokens, do_sample=False, seed=42 + idx,
        )[0]
        greedy_code = T.extract_python_code(greedy_text)

        # 2. Sampled pass@k (batched)
        sampled_out = generate_completions(
            model, tokenizer, [prompt_ids] * num_samples_passk, device,
            max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.95, seed=1000 + idx * 17,
        )
        sampled_codes = [T.extract_python_code(txt) for _, txt in sampled_out]

        # Free cached activations before launching isolated CUDA verification subprocesses
        torch.cuda.empty_cache()

        g_res = V.verify_candidate_subprocess(
            task.task_id, greedy_code, hbm_gbs,
            eager_p50_ms=base["eager_p50_ms"],
            compile_p50_ms=base["compile_p50_ms"],
            bench_iters=bench_iters,
        )
        s_results = [
            V.verify_candidate_subprocess(
                task.task_id, scode, hbm_gbs,
                eager_p50_ms=base["eager_p50_ms"],
                compile_p50_ms=base["compile_p50_ms"],
                bench_iters=bench_iters,
            )
            for scode in sampled_codes
        ]

        # Track pass@1 stats
        p1_ast += int(g_res["ast_ok"])
        p1_launch += int(g_res["primary_ran"] and g_res["triton_launches"] > 0)
        p1_prim += int(g_res["primary_correct"])
        p1_hidden += int(g_res["hidden_correct"])
        p1_rewards.append(float(g_res["reward"]))
        if g_res["hidden_correct"]:
            if g_res.get("speedup_vs_eager"):
                p1_speedups_eager.append(float(g_res["speedup_vs_eager"]))
            if g_res.get("speedup_vs_compile"):
                p1_speedups_compile.append(float(g_res["speedup_vs_compile"]))
            if g_res.get("roofline_pct"):
                p1_roofs.append(float(g_res["roofline_pct"]))

        # Best across sampled pass@k (and greedy included in all_candidates summary)
        best_s_idx = max(range(len(s_results)), key=lambda i: (int(s_results[i]["hidden_correct"]), float(s_results[i]["reward"])))
        best_s = s_results[best_s_idx]
        pk_best_rewards.append(float(best_s["reward"]))
        if best_s["hidden_correct"]:
            pk_hidden += 1
            if best_s.get("speedup_vs_eager"):
                pk_best_speedups_eager.append(float(best_s["speedup_vs_eager"]))
            if best_s.get("speedup_vs_compile"):
                pk_best_speedups_compile.append(float(best_s["speedup_vs_compile"]))
            if best_s.get("roofline_pct"):
                pk_best_roofs.append(float(best_s["roofline_pct"]))

        all_cands = [(g_res, greedy_code)] + list(zip(s_results, sampled_codes))
        best_any_res, best_any_code = max(
            all_cands, key=lambda pair: (int(pair[0]["hidden_correct"]), float(pair[0]["reward"]))
        )

        per_task.append({
            "task_id": task.task_id,
            "title": task.title,
            "eager_p50_ms": base["eager_p50_ms"],
            "compile_p50_ms": base["compile_p50_ms"],
            "greedy": g_res,
            "sampled": s_results,
            "best_sampled": best_s,
            "best_any_code": best_any_code,
            "best_any_reward": best_any_res["reward"],
        })
        print(
            f"  [eval:{stage_name}] {task.task_id:30s} "
            f"p1_ok={g_res['hidden_correct']} p1_r={g_res['reward']:.2f} "
            f"p1_spd={g_res.get('speedup_vs_eager')}x p1_roof={g_res.get('roofline_pct')}% | "
            f"p{num_samples_passk}_ok={best_s['hidden_correct']} best_r={best_s['reward']:.2f} "
            f"best_spd={best_s.get('speedup_vs_eager')}x best_roof={best_s.get('roofline_pct')}%",
            flush=True,
        )

    n = len(T.TEST_TASKS)
    summary = {
        "stage": stage_name,
        "num_test_tasks": n,
        "num_samples_passk": num_samples_passk,
        "pass1_ast_rate": round(p1_ast / n, 4),
        "pass1_triton_launch_rate": round(p1_launch / n, 4),
        "pass1_primary_pass_rate": round(p1_prim / n, 4),
        "pass1_hidden_pass_count": p1_hidden,
        "pass1_hidden_pass_rate": round(p1_hidden / n, 4),
        "pass1_mean_reward": round(sum(p1_rewards) / n, 4),
        "pass1_geomean_speedup_eager": round(geometric_mean(p1_speedups_eager), 4) if p1_speedups_eager else None,
        "pass1_geomean_speedup_compile": round(geometric_mean(p1_speedups_compile), 4) if p1_speedups_compile else None,
        "pass1_mean_roofline_pct": round(sum(p1_roofs) / len(p1_roofs), 2) if p1_roofs else None,
        "passk_hidden_pass_count": pk_hidden,
        "passk_hidden_pass_rate": round(pk_hidden / n, 4),
        "passk_best_mean_reward": round(sum(pk_best_rewards) / n, 4),
        "passk_best_geomean_speedup_eager": round(geometric_mean(pk_best_speedups_eager), 4) if pk_best_speedups_eager else None,
        "passk_best_geomean_speedup_compile": round(geometric_mean(pk_best_speedups_compile), 4) if pk_best_speedups_compile else None,
        "passk_best_mean_roofline_pct": round(sum(pk_best_roofs) / len(pk_best_roofs), 2) if pk_best_roofs else None,
        "eval_wall_s": round(time.time() - t0, 2),
        "per_task": per_task,
    }
    out_file = out_dir / f"eval_{stage_name}.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[eval:{stage_name}] DONE in {summary['eval_wall_s']:.1f}s | "
        f"pass@1={p1_hidden}/{n} (mean_r={summary['pass1_mean_reward']:.3f}, spd={summary['pass1_geomean_speedup_eager']}x, roof={summary['pass1_mean_roofline_pct']}%) | "
        f"pass@{num_samples_passk}={pk_hidden}/{n} (mean_r={summary['passk_best_mean_reward']:.3f}, spd={summary['passk_best_geomean_speedup_eager']}x, roof={summary['passk_best_mean_roofline_pct']}%)",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Curated Execution-Verified SFT Warm-Start (Train Split ONLY)
# ---------------------------------------------------------------------------

def run_sft_warmstart(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    out_dir: Path,
    *,
    epochs: int = 5,
    lr: float = 2e-4,
    grad_accum: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.time()
    examples: list[tuple[list[int], list[int], str]] = []
    for task in T.TRAIN_TASKS:
        assert task.reference_triton_code is not None
        target_text = f"```python\n{task.reference_triton_code.strip()}\n```"
        target_ids = tokenizer.encode(target_text, add_special_tokens=False) + [tokenizer.eos_token_id]
        for variant in (0, 1):
            prompt_ids = build_chat_prompt_ids(tokenizer, task, variant=variant)
            examples.append((prompt_ids, target_ids, f"{task.task_id}_v{variant}"))

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, math.ceil((len(examples) * epochs) / grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)

    rng = random.Random(seed)
    epoch_logs: list[dict[str, Any]] = []
    model.train()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    opt_step = 0
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        order = list(range(len(examples)))
        rng.shuffle(order)
        ep_loss_sum = 0.0
        optimizer.zero_grad(set_to_none=True)

        for idx, ex_i in enumerate(order, 1):
            p_ids, c_ids, _ = examples[ex_i]
            full_ids = p_ids + c_ids
            labels = [-100] * len(p_ids) + c_ids
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            lbl = torch.tensor([labels], dtype=torch.long, device=device)
            logits = model(input_ids=inp, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = lbl[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
            ep_loss_sum += float(loss.detach().item())
            (loss / grad_accum).backward()

            if idx % grad_accum == 0 or idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

        mean_loss = ep_loss_sum / len(examples)
        rec = {
            "epoch": ep,
            "mean_loss": round(mean_loss, 5),
            "ppl": round(math.exp(min(mean_loss, 20.0)), 4),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "opt_steps": opt_step,
            "epoch_wall_s": round(time.time() - ep_t0, 2),
        }
        epoch_logs.append(rec)
        print(
            f"  [sft] epoch={ep}/{epochs} loss={rec['mean_loss']:.4f} ppl={rec['ppl']:.3f} lr={rec['lr']:.2e} wall={rec['epoch_wall_s']:.1f}s",
            flush=True,
        )

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    torch.cuda.empty_cache()

    sft_summary = {
        "num_examples": len(examples),
        "epochs": epochs,
        "lr": lr,
        "grad_accum": grad_accum,
        "wall_s": round(time.time() - t0, 2),
        "epoch_logs": epoch_logs,
    }
    (out_dir / "sft_train_log.json").write_text(json.dumps(sft_summary, indent=2) + "\n")
    return sft_summary


# ---------------------------------------------------------------------------
# Stage 3: Live-Silicon Verifier-Guided GRPO (Train Split ONLY)
# ---------------------------------------------------------------------------

def run_live_grpo(
    model: nn.Module,
    tokenizer,
    sft_ref_state: dict[str, torch.Tensor],
    calibration: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    *,
    num_steps: int = 18,
    tasks_per_step: int = 2,
    group_size: int = 4,
    grpo_epochs: int = 2,
    lr: float = 2.5e-5,
    clip_eps: float = 0.2,
    beta_kl: float = 0.04,
    max_new_tokens: int = 768,
    bench_iters: int = 15,
    seed: int = 123,
) -> dict[str, Any]:
    t0 = time.time()
    hbm_gbs = float(calibration["hardware"]["empirical_hbm_gbs"])
    baselines = calibration["baselines"]

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_steps), eta_min=lr * 0.2)

    rng = random.Random(seed)
    task_pool: list[T.KernelTask] = []
    step_logs: list[dict[str, Any]] = []
    total_verifications = 0

    for step in range(1, num_steps + 1):
        st0 = time.time()
        if len(task_pool) < tasks_per_step:
            shuffled = list(T.TRAIN_TASKS)
            rng.shuffle(shuffled)
            task_pool.extend(shuffled)
        batch_tasks = [task_pool.pop(0) for _ in range(tasks_per_step)]

        # 1. Generate G rollouts per task under current policy
        prompt_ids_batch: list[list[int]] = []
        prompt_task_map: list[tuple[int, T.KernelTask, list[int]]] = []
        for g_idx, task in enumerate(batch_tasks):
            pids = build_chat_prompt_ids(tokenizer, task, variant=(step + g_idx) % 2)
            for _ in range(group_size):
                prompt_ids_batch.append(pids)
                prompt_task_map.append((g_idx, task, pids))

        model.config.use_cache = True
        gen_out = generate_completions(
            model,
            tokenizer,
            prompt_ids_batch,
            device,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.85,
            top_p=0.95,
            seed=seed * 100 + step,
        )
        torch.cuda.empty_cache()

        # 2. Live-GPU isolated subprocess verification for all rollouts
        rollouts: list[dict[str, Any]] = []
        for (g_idx, task, pids), (comp_ids, comp_text) in zip(prompt_task_map, gen_out):
            base = baselines[task.task_id]
            code = T.extract_python_code(comp_text)
            vres = V.verify_candidate_subprocess(
                task.task_id,
                code,
                hbm_gbs,
                eager_p50_ms=base["eager_p50_ms"],
                compile_p50_ms=base["compile_p50_ms"],
                bench_iters=bench_iters,
            )
            total_verifications += 1
            rollouts.append({
                "group_idx": g_idx,
                "task_id": task.task_id,
                "prompt_ids": pids,
                "comp_ids": comp_ids,
                "reward": float(vres["reward"]),
                "ast_ok": bool(vres["ast_ok"]),
                "triton_launched": bool(vres["primary_ran"] and vres["triton_launches"] > 0),
                "hidden_correct": bool(vres["hidden_correct"]),
                "speedup_vs_eager": vres.get("speedup_vs_eager"),
                "roofline_pct": vres.get("roofline_pct"),
                "error": vres.get("error"),
            })

        # 3. Group-relative advantages
        active_groups = 0
        for g_idx in range(tasks_per_step):
            grp = [r for r in rollouts if r["group_idx"] == g_idx]
            advs, active = compute_group_advantages([r["reward"] for r in grp])
            if active:
                active_groups += 1
            for r, a in zip(grp, advs):
                r["advantage"] = a

        # 4. Precompute old_logprobs (current policy) and ref_logprobs (frozen SFT LoRA)
        model.eval()
        with torch.no_grad():
            for r in rollouts:
                r["old_lp"] = completion_token_logprobs(model, r["prompt_ids"], r["comp_ids"], device).detach()
            active_state_cpu = get_lora_state_cpu(model)
            load_lora_state(model, sft_ref_state)
            for r in rollouts:
                r["ref_lp"] = completion_token_logprobs(model, r["prompt_ids"], r["comp_ids"], device).detach()
            load_lora_state(model, active_state_cpu)

        # 5. PPO-clipped GRPO policy gradient epochs (real backward + AdamW step)
        step_loss = 0.0
        step_kl = 0.0
        step_grad_norm = 0.0
        active_rollouts = [r for r in rollouts if abs(r["advantage"]) > 1e-8]
        if active_rollouts:
            model.train()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
            for _ in range(grpo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_loss = 0.0
                ep_kl = 0.0
                for r in active_rollouts:
                    new_lp = completion_token_logprobs(model, r["prompt_ids"], r["comp_ids"], device)
                    loss_i, kl_i = compute_grpo_token_loss(
                        new_lp, r["old_lp"], r["ref_lp"], r["advantage"],
                        clip_eps=clip_eps, beta_kl=beta_kl,
                    )
                    (loss_i / len(active_rollouts)).backward()
                    ep_loss += float(loss_i.detach().item())
                    ep_kl += kl_i
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                step_loss = ep_loss / len(active_rollouts)
                step_kl = ep_kl / len(active_rollouts)
                step_grad_norm = grad_norm
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
        scheduler.step()
        torch.cuda.empty_cache()

        rewards = [r["reward"] for r in rollouts]
        passing = [r for r in rollouts if r["hidden_correct"]]
        spds = [float(r["speedup_vs_eager"]) for r in passing if r.get("speedup_vs_eager")]
        roofs = [float(r["roofline_pct"]) for r in passing if r.get("roofline_pct")]
        rec = {
            "step": step,
            "tasks": [t.task_id for t in batch_tasks],
            "rewards": [round(x, 3) for x in rewards],
            "mean_reward": round(sum(rewards) / len(rewards), 4),
            "max_reward": round(max(rewards), 4),
            "ast_rate": round(sum(r["ast_ok"] for r in rollouts) / len(rollouts), 4),
            "triton_launch_rate": round(sum(r["triton_launched"] for r in rollouts) / len(rollouts), 4),
            "hidden_pass_rate": round(len(passing) / len(rollouts), 4),
            "mean_speedup_eager": round(sum(spds) / len(spds), 3) if spds else None,
            "mean_roofline_pct": round(sum(roofs) / len(roofs), 2) if roofs else None,
            "active_groups": active_groups,
            "loss": round(step_loss, 5),
            "kl": round(step_kl, 5),
            "grad_norm": round(step_grad_norm, 4),
            "lr": round(scheduler.get_last_lr()[0], 7),
            "wall_s": round(time.time() - st0, 2),
        }
        step_logs.append(rec)
        print(
            f"  [grpo] step={step:2d}/{num_steps} tasks={rec['tasks']} "
            f"r={rec['mean_reward']:.3f} (max={rec['max_reward']:.2f}) "
            f"pass={rec['hidden_pass_rate']*100:4.0f}% spd={rec['mean_speedup_eager']}x "
            f"roof={rec['mean_roofline_pct']}% kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.3f} "
            f"wall={rec['wall_s']:.1f}s",
            flush=True,
        )
        # Incremental receipt save after every step
        (out_dir / "grpo_train_log.json").write_text(
            json.dumps({"steps_completed": step, "total_verifications": total_verifications, "step_logs": step_logs}, indent=2) + "\n"
        )

    grpo_summary = {
        "num_steps": num_steps,
        "tasks_per_step": tasks_per_step,
        "group_size": group_size,
        "grpo_epochs": grpo_epochs,
        "lr": lr,
        "clip_eps": clip_eps,
        "beta_kl": beta_kl,
        "total_live_verifications": total_verifications,
        "wall_s": round(time.time() - t0, 2),
        "step_logs": step_logs,
    }
    (out_dir / "grpo_train_log.json").write_text(json.dumps(grpo_summary, indent=2) + "\n")
    return grpo_summary


# ---------------------------------------------------------------------------
# Main End-to-End Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Live-silicon SFT + Verifier-Guided GRPO GPU Kernel Lab")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--out-dir", type=str, default="/content/kernel_grpo_lab/out")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--sft-epochs", type=int, default=5)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--grpo-steps", type=int, default=18)
    parser.add_argument("--grpo-group-size", type=int, default=4)
    parser.add_argument("--grpo-lr", type=float, default=2.5e-5)
    parser.add_argument("--eval-passk", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--bench-iters", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_t0 = time.time()

    # Stage 0: Clean subprocess calibration + 12/12 SFT reference verification BEFORE loading 3B model
    cal_path = out_dir / "calibration.json"
    print("=== STAGE 0: Empirical GPU Roofline Calibration & 12/12 SFT Reference Verification ===", flush=True)
    subprocess.run(
        [sys.executable, str(HERE / "verifier.py"), "--calibrate-out", str(cal_path), "--bench-iters", str(args.bench_iters)],
        check=True,
    )
    calibration = json.loads(cal_path.read_text())

    # Load base model in BF16 on CUDA
    device = V._require_real_cuda()
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    model_dtype = T.active_dtype()
    print(f"=== Loading {args.model} in {model_dtype} on {calibration['hardware']['gpu_name']} ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=model_dtype,
            device_map={"": 0},
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=model_dtype,
            device_map={"": 0},
        )
    model.eval()

    # Stage 1: Untuned Base Evaluation on 8 strictly held-out test tasks
    print("=== STAGE 1: Untuned Base Held-Out Evaluation (8 Unseen Operator Families) ===", flush=True)
    base_eval = evaluate_heldout(
        "base", model, tokenizer, calibration, device, out_dir,
        num_samples_passk=args.eval_passk, max_new_tokens=args.max_new_tokens, bench_iters=args.bench_iters,
    )

    # Inject Pure-PyTorch LoRA adapters
    lora_info = inject_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    print(f"=== Injected LoRA: {lora_info} ===", flush=True)

    # Stage 2: Curated Execution-Verified SFT Warm-Start (12 Train Tasks ONLY)
    print("=== STAGE 2: Curated Execution-Verified SFT Warm-Start (Train Split Only) ===", flush=True)
    sft_log = run_sft_warmstart(model, tokenizer, device, out_dir, epochs=args.sft_epochs, lr=args.sft_lr)
    sft_ref_state = get_lora_state_cpu(model)
    torch.save(sft_ref_state, out_dir / "lora_sft.pt")

    print("=== STAGE 2B: SFT Held-Out Evaluation (8 Unseen Operator Families) ===", flush=True)
    sft_eval = evaluate_heldout(
        "sft", model, tokenizer, calibration, device, out_dir,
        num_samples_passk=args.eval_passk, max_new_tokens=args.max_new_tokens, bench_iters=args.bench_iters,
    )

    # Stage 3: Live-Silicon Verifier-Guided GRPO (12 Train Tasks ONLY)
    print("=== STAGE 3: Live-Silicon Verifier-Guided GRPO (Train Split Only) ===", flush=True)
    grpo_log = run_live_grpo(
        model, tokenizer, sft_ref_state, calibration, device, out_dir,
        num_steps=args.grpo_steps, group_size=args.grpo_group_size, lr=args.grpo_lr,
        max_new_tokens=args.max_new_tokens, bench_iters=min(15, args.bench_iters),
    )
    torch.save(get_lora_state_cpu(model), out_dir / "lora_sft_grpo.pt")

    print("=== STAGE 3B: SFT+GRPO Held-Out Evaluation (8 Unseen Operator Families) ===", flush=True)
    grpo_eval = evaluate_heldout(
        "sft_grpo", model, tokenizer, calibration, device, out_dir,
        num_samples_passk=args.eval_passk, max_new_tokens=args.max_new_tokens, bench_iters=args.bench_iters,
    )

    master = {
        "experiment": "kernel_grpo_lab_v1",
        "model": args.model,
        "lora_info": lora_info,
        "train_task_ids": [t.task_id for t in T.TRAIN_TASKS],
        "test_task_ids": [t.task_id for t in T.TEST_TASKS],
        "hardware": calibration["hardware"],
        "baselines": calibration["baselines"],
        "train_ref_verifications": calibration["train_ref_verifications"],
        "sft_train_log": sft_log,
        "grpo_train_log": grpo_log,
        "heldout_comparison": {
            "base": {k: v for k, v in base_eval.items() if k != "per_task"},
            "sft": {k: v for k, v in sft_eval.items() if k != "per_task"},
            "sft_grpo": {k: v for k, v in grpo_eval.items() if k != "per_task"},
        },
        "eval_base": base_eval,
        "eval_sft": sft_eval,
        "eval_sft_grpo": grpo_eval,
        "total_wall_s": round(time.time() - run_t0, 2),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "kernel_grpo_master.json").write_text(json.dumps(master, indent=2) + "\n")
    print(f"=== COMPLETE in {master['total_wall_s']:.1f}s -> {out_dir / 'kernel_grpo_master.json'} ===", flush=True)


if __name__ == "__main__":
    main()
