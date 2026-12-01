"""Generate visually clean publication figures for kernel-grpo-lab from live JSON receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figures(master_path: Path, fig_dir: Path) -> list[Path]:
    data = json.loads(master_path.read_text())
    fig_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = data["hardware"]["gpu_name"]
    hbm_gbs = data["hardware"]["empirical_hbm_gbs"]

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # Figure 1: Training dynamics (SFT loss + Live-Silicon GRPO reward & hidden pass rate)
    sft_logs = data["sft_train_log"]["epoch_logs"]
    grpo_logs = data["grpo_train_log"]["step_logs"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    ep_x = [e["epoch"] for e in sft_logs]
    ep_loss = [e["mean_loss"] for e in sft_logs]
    axes[0].plot(ep_x, ep_loss, marker="o", linewidth=2.2, color="#1f77b4")
    axes[0].set_title("Stage 2: Curated SFT Loss\n(12 Verified Train Operators)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss (Completion Tokens)")

    steps = [s["step"] for s in grpo_logs]
    mean_r = [s["mean_reward"] for s in grpo_logs]
    max_r = [s["max_reward"] for s in grpo_logs]
    pass_pct = [s["hidden_pass_rate"] * 100.0 for s in grpo_logs]
    kl_vals = [s["kl"] for s in grpo_logs]

    axes[1].plot(steps, mean_r, marker="o", linewidth=2.0, color="#2ca02c", label="Step Mean Reward")
    axes[1].plot(steps, max_r, linestyle="--", alpha=0.7, color="#ff7f0e", label="Step Max Reward")
    axes[1].set_title("Stage 3: Live-GPU GRPO Reward\n(Anti-Cheat Roofline Oracle)")
    axes[1].set_xlabel("GRPO Step")
    axes[1].set_ylabel("Reward [0, 3.0]")
    axes[1].set_ylim(0, 3.15)
    axes[1].legend(frameon=False, fontsize=8.5)

    ax2_r = axes[2].twinx()
    l1 = axes[2].plot(steps, pass_pct, marker="s", linewidth=2.0, color="#9467bd", label="Hidden Pass Rate (%)")
    l2 = ax2_r.plot(steps, kl_vals, linestyle=":", linewidth=2.0, color="#d62728", label="Schulman k3 KL")
    axes[2].set_title("GRPO Pass Rate & Reference KL")
    axes[2].set_xlabel("GRPO Step")
    axes[2].set_ylabel("Train Rollout Hidden Pass (%)", color="#9467bd")
    ax2_r.set_ylabel("Mean KL vs SFT Ref", color="#d62728")
    axes[2].set_ylim(-5, 108)
    lines = l1 + l2
    axes[2].legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(f"Real Gradient SFT + Live-Silicon Verifier-Guided GRPO ({data['model']} on {gpu_name}, {hbm_gbs:.0f} GB/s HBM)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p1 = fig_dir / "fig_kernel_grpo_training.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # Figure 2: Strictly Held-Out 8-Operator Comparison (Base vs SFT vs SFT+GRPO)
    comp = data["heldout_comparison"]
    stages = ["base", "sft", "sft_grpo"]
    labels = ["Base\n(Untuned)", "Curated SFT\n(Train Split)", "SFT + GRPO\n(Live Silicon)"]
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    x = np.arange(len(stages))
    w = 0.35

    p1_pass = [comp[s]["pass1_hidden_pass_rate"] * 100.0 for s in stages]
    pk_pass = [comp[s]["passk_hidden_pass_rate"] * 100.0 for s in stages]
    b1 = axes[0].bar(x - w / 2, p1_pass, width=w, color="#4c78a8", label="pass@1 (Greedy)")
    b2 = axes[0].bar(x + w / 2, pk_pass, width=w, color="#54a24b", label=f"pass@{comp['base']['num_samples_passk']} (Sampled)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 115)
    axes[0].set_ylabel("Strictly Held-Out Hidden Pass (%)")
    axes[0].set_title("Unseen Operator Correctness\n(8 Disjoint Test Families)")
    axes[0].legend(frameon=False, fontsize=8.5)

    p1_r = [comp[s]["pass1_mean_reward"] for s in stages]
    pk_r = [comp[s]["passk_best_mean_reward"] for s in stages]
    b3 = axes[1].bar(x - w / 2, p1_r, width=w, color="#4c78a8", label="pass@1 Mean Reward")
    b4 = axes[1].bar(x + w / 2, pk_r, width=w, color="#54a24b", label=f"pass@{comp['base']['num_samples_passk']} Best Reward")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 3.2)
    axes[1].set_ylabel("Mean Verifier Reward [0, 3.0]")
    axes[1].set_title("Held-Out Composite Reward\n(Correctness + Live Roofline)")
    axes[1].legend(frameon=False, fontsize=8.5)

    p1_spd = [comp[s]["pass1_geomean_speedup_eager"] or 0.0 for s in stages]
    pk_spd = [comp[s]["passk_best_geomean_speedup_eager"] or 0.0 for s in stages]
    b5 = axes[2].bar(x - w / 2, p1_spd, width=w, color="#4c78a8", label="pass@1 Geomean Speedup")
    b6 = axes[2].bar(x + w / 2, pk_spd, width=w, color="#54a24b", label=f"pass@{comp['base']['num_samples_passk']} Best Speedup")
    axes[2].axhline(1.0, linestyle="--", color="#333333", alpha=0.6, label="PyTorch Eager (1.0x)")
    for bars in (b5, b6):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5)
    axes[2].set_xticks(x, labels)
    axes[2].set_ylim(0, max(max(p1_spd + pk_spd, default=2.0) * 1.25, 2.2))
    axes[2].set_ylabel("Geomean Speedup vs PyTorch Eager")
    axes[2].set_title("Passing Held-Out Kernels\nLive-GPU Speedup vs Eager")
    axes[2].legend(frameon=False, fontsize=8.5)

    fig.suptitle(f"Strictly Held-Out Generalization on 8 Unseen Triton Kernel Families ({gpu_name})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = fig_dir / "fig_kernel_grpo_heldout.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    # Figure 3: Per-task held-out roofline % (PyTorch eager vs torch.compile vs best SFT+GRPO kernel)
    test_tasks = data["eval_sft_grpo"]["per_task"]
    t_names = [t["task_id"].replace("test_", "").replace("_", "\n") for t in test_tasks]
    eager_roof = [data["baselines"][t["task_id"]]["eager_roofline_pct"] for t in test_tasks]
    comp_roof = [data["baselines"][t["task_id"]].get("compile_roofline_pct") or 0.0 for t in test_tasks]
    grpo_roof = []
    for t in test_tasks:
        cands = []
        if t["greedy"]["hidden_correct"] and t["greedy"].get("roofline_pct"):
            cands.append(float(t["greedy"]["roofline_pct"]))
        if t["best_sampled"]["hidden_correct"] and t["best_sampled"].get("roofline_pct"):
            cands.append(float(t["best_sampled"]["roofline_pct"]))
        grpo_roof.append(max(cands) if cands else 0.0)

    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    tx = np.arange(len(t_names))
    tw = 0.26
    ax.bar(tx - tw, eager_roof, width=tw, color="#9e9e9e", label="PyTorch Eager")
    ax.bar(tx, comp_roof, width=tw, color="#4c78a8", label="torch.compile")
    g_bars = ax.bar(tx + tw, grpo_roof, width=tw, color="#2ca02c", label="SFT+GRPO Triton (Best Verified)")
    for bar in g_bars:
        h = bar.get_height()
        if h > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b6e1b")
    ax.axhline(100.0, linestyle="--", color="#d62728", alpha=0.5, label="Empirical HBM Roofline (100%)")
    ax.set_xticks(tx, t_names, fontsize=8.5)
    ax.set_ylabel("% of Empirical HBM Roofline Bandwidth")
    ax.set_ylim(0, max(112, max(eager_roof + comp_roof + grpo_roof, default=100) * 1.12))
    ax.set_title(f"Per-Task Empirical HBM Roofline Utilization on 8 Unseen Held-Out Kernels ({gpu_name}, {hbm_gbs:.0f} GB/s)")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    p3 = fig_dir / "fig_kernel_grpo_per_task_roofline.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)

    return [p1, p2, p3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", type=str, required=True)
    parser.add_argument("--fig-dir", type=str, required=True)
    args = parser.parse_args()
    paths = make_figures(Path(args.master), Path(args.fig_dir))
    for p in paths:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
