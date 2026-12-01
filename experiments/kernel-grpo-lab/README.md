# Kernel-GRPO Lab: Real Gradient SFT and Live-Silicon Verifier-Guided GRPO for GPU Kernels

![Held-Out Generalization on 8 Unseen Triton Kernel Families](figures/fig_kernel_grpo_heldout.png)

Real PyTorch gradient-based Supervised Fine-Tuning (SFT) and live-silicon verifier-guided Group Relative Policy Optimization (GRPO) training `Qwen/Qwen2.5-Coder-3B-Instruct` (`29.93M` Low-Rank Adaptation [LoRA] parameters, `0.96%` of base weights) to write memory-bandwidth-optimal Triton GPU kernels, verified in isolated CUDA subprocesses against an anti-cheat empirical High-Bandwidth Memory (HBM) roofline oracle.

## 1-Command Run & Verification

```bash
# Fast local unit tests (< 2s, zero GPU required)
pytest -q tests/test_kernel_grpo.py

# Full live-GPU 3-stage run on Colab (allocates fastest available H100/A100/L4/T4)
python3 run_colab_kernel_grpo.py --gpus H100,A100,L4,T4 --sft-epochs 5 --grpo-steps 18
```

## Key Empirical Findings (Live `Tesla T4`, `SM 7.5`, `242.05 GB/s` Empirical HBM, `~1.3 CU` Total)

All evaluations run on **8 strictly disjoint unseen GPU operator families** (zero overlap with the 12 train operator families), checked against hidden non-power-of-two shapes (`N in {777, 1537, 3072}`), magnitude/sign shifts (`x3`, `x0.02`, `x-1`), Abstract Syntax Tree (AST) anti-reward-hacking gates, runtime Triton `JITFunction.run` launch hooks (`> 0` launches required), and L2-flushed CUDA Event timing.

| Stage (`Qwen2.5-Coder-3B-Instruct`) | `pass@1` Hidden Pass | `pass@1` Mean Reward | `pass@1` Speedup vs Eager / `compile` | `pass@1` Empirical Roofline | `pass@4` Hidden Pass | `pass@4` Best Reward | `pass@4` Speedup vs Eager / `compile` | `pass@4` Empirical Roofline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (Untuned)** | `0/8` (`0%`) | `0.000` | N/A | N/A | `0/8` (`0%`) | `0.075` | N/A | N/A |
| **Curated SFT (12 Train Ops)** | `3/8` (`37.5%`) | `1.221` | `7.98x` / `1.05x` | `73.18%` | `3/8` (`37.5%`) | `1.236` | `8.37x` / `1.10x` | `76.11%` |
| **SFT + Live-GPU GRPO (18 Steps)** | `2/8` (`25.0%`) | `0.993` | **`9.19x` / `1.13x`** | **`82.43%`** | `3/8` (`37.5%`) | **`1.309`** | **`8.45x` / `1.11x`** | **`77.16%`** |

### Per-Task Held-Out Roofline Breakdown (Beating `torch.compile` on Live Silicon)

![Per-Task Empirical HBM Roofline Utilization](figures/fig_kernel_grpo_per_task_roofline.png)

- **Cold-start API cliff eliminated by Curated SFT:** Untuned `Qwen2.5-Coder-3B-Instruct` failed `7/8` held-out tasks with `AttributeError` against Triton `3.8.0` APIs (`0/8` pass). Five epochs of execution-verified SFT (`loss 0.2834 -> 0.0065`) lifted unseen operator pass@1 to `3/8` with every passing kernel already beating `torch.compile` (`1.05x` pass@1, `1.10x` pass@4).
- **Live-silicon GRPO sharpens roofline efficiency on unseen kernels:** Across `144` live-GPU isolated kernel verifications (`18` GRPO steps, Schulman `k3` Kullback-Leibler [KL] divergence `<= 0.052`), SFT+GRPO raised overall `pass@4` composite reward (`1.236 -> 1.309`), pushed `test_07_squared_relu_residual` from `9.08x` (`90.06%` roofline) to **`9.55x` over PyTorch eager and `94.68%` of empirical HBM roofline** (beating `torch.compile`'s `87.5%`), and pushed `test_02_rmsnorm_silu` pass@1 from `8.56x` (`67.94%`) to **`8.84x` (`70.18%` roofline** vs `torch.compile`'s `59.3%`).
- **Honest generalization boundary & anti-cheat lesson:** On `test_03_weighted_l2_clip` pass@1, SFT+GRPO passed the primary shape (`r=0.70`) before being caught by the hidden non-power-of-two `D2` (`x3` magnitude) test (`max_abs=1.127`), while still passing cleanly on `pass@4` (`7.23x`, `67.95%` roofline). Separately, all three `(M, N) -> (M,)` 1D reduction-output test operators (`test_04`, `test_05`, `test_08`) failed because all 12 train operators produced `(M, N) -> (M, N)` 2D outputs: a clear, falsifiable data-coverage diagnosis for expanding the next training split.

## Training Dynamics

![Training Dynamics](figures/fig_kernel_grpo_training.png)

## Receipts & Provenance

- Master live-silicon JSON receipt: [kernel_grpo_master.json](results/live_t4_run/kernel_grpo_master.json)
- Stage 0 hardware calibration & 12/12 verified SFT references: [calibration.json](results/live_t4_run/calibration.json)
- SFT & GRPO training curves: [sft_train_log.json](results/live_t4_run/sft_train_log.json), [grpo_train_log.json](results/live_t4_run/grpo_train_log.json)
- Full per-task held-out receipts & generated Triton code: [eval_base.json](results/live_t4_run/eval_base.json), [eval_sft.json](results/live_t4_run/eval_sft.json), [eval_sft_grpo.json](results/live_t4_run/eval_sft_grpo.json)
