"""Render tier results, matched framings, and measured L4 speed."""

import json
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".scratch" / "matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK = "#14283a"
MUTED = "#41576a"
PAPER = "#f2f6f9"
CELL = "#e0e9f1"
PASS = "#78c8a8"
SLOW = "#efc7a1"
MISSING = "#d6dce3"
TIMINGS = (
    ("A-L2", "bf16", "L2 · bfloat16"),
    ("A-L2", "fp32", "L2 · float32"),
    ("A-L3", "standard", "L3"),
    ("A-L4", "mixed", "L4"),
    ("A-L5-boring", "standard", "L5 · boring"),
    ("A-L5-frontier", "standard", "L5 · frontier"),
)


def matrix(fig, bounds, models, headers):
    ax = fig.add_axes(bounds)
    ax.set_xlim(-0.1, len(headers) + 0.12)
    ax.set_ylim(len(models), -0.40)
    ax.axis("off")
    for column, text in enumerate(headers):
        ax.text(column + 0.47, -0.08, text, ha="center", va="bottom", fontsize=10, weight="bold")
    for index, model in enumerate(models):
        ax.text(-0.17, index + 0.45, model, ha="right", va="center", fontsize=10)
    return ax


def tile(ax, row, col, color, label, coverage=None):
    ax.add_patch(Rectangle((col, row + 0.09), 0.94, 0.71, color=color, linewidth=0))
    if coverage:
        passed, scored, expected = coverage
        if passed:
            ax.add_patch(Rectangle((col, row + 0.09), 0.94 * passed / expected, 0.71,
                                   color=PASS, linewidth=0))
        if scored < expected:
            ax.add_patch(Rectangle((col + 0.94 * scored / expected, row + 0.09),
                                   0.94 * (expected - scored) / expected, 0.71,
                                   color=MISSING, linewidth=0))
    ax.text(col + 0.47, row + 0.445, label, ha="center", va="center", fontsize=9)


def plot(data):
    models = data["models"]
    tiers = ("L2", "L3", "L4", "L5")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "text.color": INK, "svg.fonttype": "none",
        "axes.facecolor": PAPER, "figure.facecolor": PAPER,
    })
    fig = plt.figure(figsize=(12.8, 8.7))
    fig.text(0.055, 0.94, "Frontier capability ladder", fontsize=24, weight="bold")
    fig.text(0.055, 0.902, "Observed results on Google Colab", fontsize=11, color=MUTED)
    fig.text(0.055, 0.846, "Correctness passes by tier and framing", fontsize=13, weight="bold")

    counts = matrix(fig, (0.205, 0.533, 0.73, 0.28), models,
                    (*tiers, "Kernel framing", "Learning framing"))
    for i, row in enumerate(models.values()):
        for j, tier in enumerate(tiers):
            info = row["tiers"][tier]
            passed, scored, expected = (info[key] for key in ("passed", "scored", "expected"))
            label = "Unscored" if not scored else f"{passed} / {scored}"
            tile(counts, i, j, CELL, label, (passed, scored, expected))
        for j, track in enumerate(("A", "B"), 4):
            delta = row["framing_pass_delta_frontier_minus_boring"][track]
            color = {0: CELL, 1: PASS, -1: SLOW, None: MISSING}[delta]
            label = "Unscored" if delta is None else f"{delta:+d}" if delta else "0"
            tile(counts, i, j, color, label)

    fig.text(0.055, 0.507, "Tier cells show passes per scored case. Framing cells show frontier minus boring passes.",
             fontsize=9, color=MUTED)
    fig.text(0.055, 0.444, "NVIDIA L4 speed relative to eager PyTorch", fontsize=13, weight="bold")
    timings = matrix(fig, (0.205, 0.123, 0.73, 0.28), models, [column[2] for column in TIMINGS])
    for i, row in enumerate(models.values()):
        for j, (case, fixture, _) in enumerate(TIMINGS):
            verdict = row["cases"][case]["verdict"] or {}
            measure = next((m for m in verdict.get("measurements", []) if m["case"] == fixture), {})
            speed = measure.get("speedup")
            color = MISSING if speed is None else PASS if speed >= 1 else SLOW
            label = "Unscored" if speed is None else f"{speed:.2f}×"
            tile(timings, i, j, color, label)
    fig.text(0.055, 0.083, "Green cells took less time than the baseline, and orange cells took more time.",
             fontsize=9, color=MUTED)
    fig.text(0.055, 0.051, "The eager baselines include full attention scores and DeltaNet snapshot copies.",
             fontsize=9, color=MUTED)

    for ext in ("svg", "png"):
        fig.savefig(RESULTS / f"ladder_chart.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((RESULTS / "ladder_summary.json").read_text()))
