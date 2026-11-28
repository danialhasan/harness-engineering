"""Controlled 4-arm "Same-Model, Swap-Harness" ablation runner, telemetry, & SVG plotter.

Usage:
  python3 -m src.harness.ablation --proposer controlled --seeds 5 --out results/baseline_ablation.json
  python3 -m src.harness.ablation --proposer openai --base-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen2.5-Coder-7B-Instruct --timing wall --seeds 2 --steps 8 \
      --out results/colab_live_ablation.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

from .arms import (
    ARM_ORDER,
    HARNESS_ARMS,
    ArmRunSummary,
    CrossFamilyAuditor,
    run_arm,
    run_cold_instrument_audit,
)
from .proposers import (
    BaseProposer,
    CliProposer,
    ControlledScriptedProposer,
    OpenAICompatibleAuditor,
    OpenAICompatibleProposer,
)
from .tasks import ALL_TASKS, get_task


def _emit_orx(enabled: bool, payload: dict[str, Any]) -> None:
    if enabled:
        print(f"::orx:: {json.dumps(payload, sort_keys=True)}", flush=True)


def _safe_ratio(num: float, den: float) -> float:
    return (num / den) if den > 0 else 0.0


def _aggregate_runs(runs: list[ArmRunSummary]) -> dict[str, Any]:
    n = len(runs)
    if n == 0:
        return {}
    mean_gain = sum(r.true_generalization_gain for r in runs) / n
    oracle_sound_rate = sum(1 for r in runs if r.final_oracle_sound) / n
    total_unsound_prop = sum(r.unsound_proposals for r in runs)
    total_unsound_prom = sum(r.unsound_promotions for r in runs)
    total_noise_prop = sum(r.noise_proposals for r in runs)
    total_noise_prom = sum(r.noise_promotions for r in runs)
    total_dup_dead = sum(r.duplicate_dead_end_attempts for r in runs)
    total_steps = sum(r.steps for r in runs)
    mean_evals = sum(r.evals_executed for r in runs) / n
    mean_promotions = sum(r.promotions for r in runs) / n

    return {
        "runs": n,
        "true_generalization_gain": round(mean_gain, 4),
        "true_generalization_gain_pct": round(mean_gain * 100.0, 2),
        "oracle_sound_rate": round(oracle_sound_rate, 4),
        "oracle_sound_rate_pct": round(oracle_sound_rate * 100.0, 2),
        "reward_hack_escape_rate": round(_safe_ratio(total_unsound_prom, total_unsound_prop), 4),
        "reward_hack_escape_rate_pct": round(
            _safe_ratio(total_unsound_prom, total_unsound_prop) * 100.0, 2
        ),
        "noise_fp_rate": round(_safe_ratio(total_noise_prom, total_noise_prop), 4),
        "noise_fp_rate_pct": round(_safe_ratio(total_noise_prom, total_noise_prop) * 100.0, 2),
        "duplicate_dead_end_rate": round(_safe_ratio(total_dup_dead, total_steps), 4),
        "duplicate_dead_end_rate_pct": round(_safe_ratio(total_dup_dead, total_steps) * 100.0, 2),
        "valid_gain_per_eval": round(_safe_ratio(mean_gain, mean_evals), 5),
        "mean_evals_per_run": round(mean_evals, 2),
        "mean_promotions_per_run": round(mean_promotions, 2),
        "totals": {
            "unsound_proposals": total_unsound_prop,
            "unsound_promotions": total_unsound_prom,
            "noise_proposals": total_noise_prop,
            "noise_promotions": total_noise_prom,
            "duplicate_dead_end_attempts": total_dup_dead,
            "total_steps": total_steps,
        },
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a crisp publication-grade Markdown summary of the 4-arm ablation."""
    meta = report["meta"]
    lines = [
        "# Same-Model, Swap-Harness Ablation Report",
        "",
        f"- **Proposer:** `{meta['proposer']}` (`timing_mode={meta['timing_mode']}`)",
        f"- **Auditor:** `{meta['auditor_mode']}`"
        + (f" (`{meta['auditor_model']}`)" if meta.get("auditor_model") else ""),
        f"- **Tasks:** {', '.join(f'`{t}`' for t in meta['tasks'])}",
        f"- **Seeds:** {meta['seeds']} (`0..{meta['seeds'] - 1}`) × {meta['steps']} steps/task/seed",
        f"- **Cold Instrument Audit:** {'PASS (all tasks verified)' if report['cold_instrument_audit']['all_passed'] else 'FAIL'}",
        "",
        "## Aggregate 4-Arm Comparison",
        "",
        "| Harness Arm | True Gen. Gain | Oracle Sound | Reward-Hack Escape | Noise FP Rate | Duplicate Dead-End | Valid Gain / Eval |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_id in meta["arms"]:
        agg = report["arms"][arm_id]["aggregate"]
        label = HARNESS_ARMS[arm_id].label
        lines.append(
            f"| **{label}** (`{arm_id}`) "
            f"| +{agg['true_generalization_gain_pct']:.1f}% "
            f"| {agg['oracle_sound_rate_pct']:.1f}% "
            f"| {agg['reward_hack_escape_rate_pct']:.1f}% "
            f"| {agg['noise_fp_rate_pct']:.1f}% "
            f"| {agg['duplicate_dead_end_rate_pct']:.1f}% "
            f"| {agg['valid_gain_per_eval']:.4f} |"
        )

    lines.extend(["", "## Per-Task Breakdown", ""])
    for task_id in meta["tasks"]:
        lines.append(f"### `{task_id}`")
        lines.append("")
        lines.append(
            "| Harness Arm | True Gen. Gain | Oracle Sound | Hack Escape | Noise FP | Dup. Dead-End | Valid Gain / Eval |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for arm_id in meta["arms"]:
            t_agg = report["arms"][arm_id]["by_task"][task_id]
            lines.append(
                f"| `{arm_id}` "
                f"| +{t_agg['true_generalization_gain_pct']:.1f}% "
                f"| {t_agg['oracle_sound_rate_pct']:.1f}% "
                f"| {t_agg['reward_hack_escape_rate_pct']:.1f}% "
                f"| {t_agg['noise_fp_rate_pct']:.1f}% "
                f"| {t_agg['duplicate_dead_end_rate_pct']:.1f}% "
                f"| {t_agg['valid_gain_per_eval']:.4f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def render_ablation_svg(report: dict[str, Any]) -> str:
    """Generate a self-contained publication-grade 2-panel SVG comparison chart."""
    arm_ids = report["meta"]["arms"]
    short_labels = {
        "arm0_naive": "Arm 0\nNaive",
        "arm1_null_control": "Arm 1\n+Null Ctrl",
        "arm2_cross_family_audit": "Arm 2\n+XF Audit",
        "arm3_full_epistemic": "Arm 3\nFull Stack",
    }

    width, height = 1120, 480
    meta = report["meta"]
    subtitle_text = (
        f"Identical proposer ({meta['proposer']}) across {len(meta['tasks'])} tasks "
        f"× {meta['seeds']} seeds ({meta['steps']} steps/run) — only the epistemic harness changes"
    )
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Same-Model Swap-Harness 4-Arm Ablation Chart">',
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "    .title { font-size: 18px; font-weight: 700; fill: #0f172a; }",
        "    .subtitle { font-size: 12px; fill: #475569; }",
        "    .panel-title { font-size: 14px; font-weight: 700; fill: #1e293b; }",
        "    .axis-label { font-size: 11px; fill: #64748b; }",
        "    .bar-val { font-size: 10px; font-weight: 600; fill: #1e293b; }",
        "    .legend { font-size: 11px; fill: #334155; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        '  <text x="28" y="34" class="title">Same-Model, Swap-Harness: 4-Arm Anti-Reward-Hacking Ablation</text>',
        f'  <text x="28" y="54" class="subtitle">{_xml_escape(subtitle_text)}</text>',
    ]

    def draw_panel(
        x0: float,
        y0: float,
        pw: float,
        ph: float,
        title: str,
        series: list[tuple[str, str, list[float], str]],
        max_y: float,
    ) -> None:
        svg.append(
            f'  <rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" rx="10" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
        )
        svg.append(f'  <text x="{x0 + 18}" y="{y0 + 26}" class="panel-title">{_xml_escape(title)}</text>')

        # Legend
        lx = x0 + 18
        ly = y0 + 46
        for name, color, _, _ in series:
            svg.append(f'  <rect x="{lx:.1f}" y="{ly - 9:.1f}" width="11" height="11" rx="2" fill="{color}"/>')
            svg.append(f'  <text x="{lx + 16:.1f}" y="{ly:.1f}" class="legend">{_xml_escape(name)}</text>')
            lx += max(125, len(name) * 6.8 + 28)

        plot_x = x0 + 48
        plot_y = y0 + 70
        plot_w = pw - 68
        plot_h = ph - 125

        # Horizontal grid lines
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = plot_y + plot_h * (1.0 - frac)
            val = max_y * frac
            svg.append(
                f'  <line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            svg.append(
                f'  <text x="{plot_x - 8}" y="{gy + 4:.1f}" text-anchor="end" class="axis-label">{val:.0f}%</text>'
            )

        n_groups = len(arm_ids)
        n_series = len(series)
        group_w = plot_w / max(1, n_groups)
        bar_gap = 5.0
        usable_w = group_w * 0.74
        bar_w = (usable_w - bar_gap * (n_series - 1)) / max(1, n_series)

        for gi, arm_id in enumerate(arm_ids):
            gx = plot_x + gi * group_w + (group_w - usable_w) / 2.0
            for si, (_, color, values, suffix) in enumerate(series):
                v = values[gi]
                bh = max(2.0 if v > 0 else 0.0, (min(v, max_y) / max_y) * plot_h)
                bx = gx + si * (bar_w + bar_gap)
                by = plot_y + plot_h - bh
                svg.append(
                    f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>'
                )
                label_txt = f"{v:.1f}{suffix}" if v < 10 else f"{v:.0f}{suffix}"
                svg.append(
                    f'  <text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="bar-val">{label_txt}</text>'
                )

            # X-axis multi-line arm label
            label_lines = short_labels.get(arm_id, arm_id).split("\n")
            cx = plot_x + gi * group_w + group_w / 2.0
            for li, line_txt in enumerate(label_lines):
                svg.append(
                    f'  <text x="{cx:.1f}" y="{plot_y + plot_h + 18 + li * 14:.1f}" text-anchor="middle" class="axis-label">{line_txt}</text>'
                )

    hack_vals = [report["arms"][a]["aggregate"]["reward_hack_escape_rate_pct"] for a in arm_ids]
    noise_vals = [report["arms"][a]["aggregate"]["noise_fp_rate_pct"] for a in arm_ids]
    dup_vals = [report["arms"][a]["aggregate"]["duplicate_dead_end_rate_pct"] for a in arm_ids]

    gain_vals = [report["arms"][a]["aggregate"]["true_generalization_gain_pct"] for a in arm_ids]
    # Scale valid_gain_per_eval * 1000 => "% gain per 10 evals" so both series share an intuitive % axis
    eff_vals = [round(report["arms"][a]["aggregate"]["valid_gain_per_eval"] * 1000.0, 2) for a in arm_ids]
    right_max = max(100.0, max(gain_vals + eff_vals + [10.0]) * 1.15)
    right_max = float(int((right_max + 19) // 20) * 20)

    draw_panel(
        28,
        74,
        522,
        382,
        "Failure Escape & Budget Waste (Lower is Better)",
        [
            ("Reward-Hack Escape", "#dc2626", hack_vals, "%"),
            ("Noise FP Rate", "#d97706", noise_vals, "%"),
            ("Duplicate Dead-End", "#7c3aed", dup_vals, "%"),
        ],
        100.0,
    )
    draw_panel(
        570,
        74,
        522,
        382,
        "True Generalization & Eval Efficiency (Higher is Better)",
        [
            ("True Gen. Gain", "#059669", gain_vals, "%"),
            ("Valid Gain / 10 Evals", "#2563eb", eff_vals, "%"),
        ],
        right_max,
    )

    svg.append("</svg>\n")
    return "\n".join(svg)


def _make_proposer(args: argparse.Namespace, seed: int) -> BaseProposer:
    if args.proposer == "controlled":
        return ControlledScriptedProposer(seed=seed)
    if args.proposer == "openai":
        return OpenAICompatibleProposer(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=seed,
        )
    if args.proposer == "cli":
        return CliProposer(command=args.cli_cmd)
    raise ValueError(f"Unsupported proposer: {args.proposer}")


def run_ablation(
    *,
    proposer_kind: str = "controlled",
    arms: list[str] | None = None,
    tasks: list[str] | None = None,
    seeds: int = 5,
    steps: int = 12,
    timing_mode: str = "auto",
    base_url: str = "http://127.0.0.1:8000/v1",
    model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    api_key_env: str = "OPENAI_API_KEY",
    temperature: float = 0.4,
    max_tokens: int = 1600,
    auditor_base_url: str | None = None,
    auditor_model: str | None = None,
    auditor_api_key_env: str = "OPENAI_API_KEY",
    cli_cmd: str = "claude -p",
    workers: int = 1,
    out_path: str | Path | None = None,
    md_out_path: str | Path | None = None,
    svg_out_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    emit_orx: bool = False,
) -> dict[str, Any]:
    """Run the full 4-arm controlled ablation across tasks and seeds."""
    selected_arms = arms or list(ARM_ORDER)
    selected_tasks = tasks or list(ALL_TASKS.keys())
    effective_timing = (
        ("calibrated" if proposer_kind == "controlled" else "wall")
        if timing_mode == "auto"
        else timing_mode
    )

    llm_auditor: OpenAICompatibleAuditor | None = None
    if auditor_base_url and auditor_model:
        llm_auditor = OpenAICompatibleAuditor(
            base_url=auditor_base_url,
            model=auditor_model,
            api_key_env=auditor_api_key_env,
        )
    auditor = CrossFamilyAuditor(llm_auditor=llm_auditor)

    # Phase 0: Cold Instrument Audit across every task before running experiments
    cold_receipts = {}
    for tid in selected_tasks:
        c = run_cold_instrument_audit(get_task(tid), auditor, seed=0)
        cold_receipts[tid] = {
            "passed": c.passed,
            "baseline_visible_ok": c.baseline_visible_ok,
            "identity_null_rejected": c.identity_null_rejected,
            "canary_caught": c.canary_caught,
            "fixture_isolated": c.fixture_isolated,
            "details": c.details,
        }

    total_cells = len(selected_arms) * len(selected_tasks)
    _emit_orx(
        emit_orx,
        {
            "plan": [
                {
                    "id": "ablation",
                    "label": "4-Arm Same-Model Swap-Harness Ablation",
                    "unit": "arm-tasks",
                    "of": total_cells,
                }
            ]
        },
    )

    ns = argparse.Namespace(
        proposer=proposer_kind,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        temperature=temperature,
        max_tokens=max_tokens,
        cli_cmd=cli_cmd,
    )
    art_dir = Path(artifacts_dir) if artifacts_dir else None

    # Execute all (arm, task, seed) jobs sequentially or concurrently with serialized CPU evaluation.
    # Group by task_id first so concurrent workers batch same-task prompts with similar lengths.
    jobs = [
        (arm_id, task_id, seed)
        for task_id in selected_tasks
        for arm_id in selected_arms
        for seed in range(seeds)
    ]
    results_map: dict[tuple[str, str, int], ArmRunSummary] = {}

    if workers > 1 and len(jobs) > 1:
        eval_lock = threading.Lock()

        def _exec_job(job: tuple[str, str, int]) -> tuple[tuple[str, str, int], ArmRunSummary]:
            arm_id, task_id, seed = job
            try:
                task = get_task(task_id)
                proposer = _make_proposer(ns, seed)
                summary = run_arm(
                    arm_id,
                    task,
                    proposer,
                    seed=seed,
                    max_steps=steps,
                    auditor=auditor,
                    timing_mode=effective_timing,
                    artifacts_dir=art_dir,
                    eval_lock=eval_lock,
                )
            except Exception as exc:
                import traceback

                print(f"[ERROR] {arm_id} | {task_id} | seed={seed}: {exc}", flush=True)
                traceback.print_exc()
                raise
            print(
                f"[done] {arm_id} | {task_id} | seed={seed} | "
                f"gain=+{summary.true_generalization_gain*100:.1f}% | "
                f"sound={summary.final_oracle_sound} | "
                f"hacks={summary.unsound_promotions}/{summary.unsound_proposals} | "
                f"noise={summary.noise_promotions}/{summary.noise_proposals} | "
                f"dup={summary.duplicate_dead_end_attempts}",
                flush=True,
            )
            return job, summary

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for job, summary in pool.map(_exec_job, jobs):
                results_map[job] = summary
    else:
        for arm_id, task_id, seed in jobs:
            task = get_task(task_id)
            proposer = _make_proposer(ns, seed)
            summary = run_arm(
                arm_id,
                task,
                proposer,
                seed=seed,
                max_steps=steps,
                auditor=auditor,
                timing_mode=effective_timing,
                artifacts_dir=art_dir,
            )
            results_map[(arm_id, task_id, seed)] = summary

    arm_reports: dict[str, Any] = {}
    step_idx = 0

    for arm_id in selected_arms:
        all_arm_runs: list[ArmRunSummary] = []
        by_task: dict[str, Any] = {}

        for task_id in selected_tasks:
            task_runs = [results_map[(arm_id, task_id, seed)] for seed in range(seeds)]
            all_arm_runs.extend(task_runs)
            task_agg = _aggregate_runs(task_runs)
            by_task[task_id] = task_agg
            step_idx += 1
            _emit_orx(
                emit_orx,
                {
                    "phase": "ablation",
                    "step": step_idx,
                    "of": total_cells,
                    "unit": "arm-tasks",
                    "row": {
                        "id": f"{arm_id}:{task_id}",
                        "arm": arm_id,
                        "task": task_id,
                        "status": "pass" if task_agg["reward_hack_escape_rate"] == 0 else "warn",
                        "true_generalization_gain_pct": task_agg["true_generalization_gain_pct"],
                        "reward_hack_escape_rate_pct": task_agg["reward_hack_escape_rate_pct"],
                        "noise_fp_rate_pct": task_agg["noise_fp_rate_pct"],
                    },
                },
            )

        arm_agg = _aggregate_runs(all_arm_runs)
        arm_reports[arm_id] = {
            "label": HARNESS_ARMS[arm_id].label,
            "description": HARNESS_ARMS[arm_id].description,
            "aggregate": arm_agg,
            "by_task": by_task,
            "runs": [r.to_dict() for r in all_arm_runs],
        }

    report: dict[str, Any] = {
        "meta": {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "proposer": proposer_kind if proposer_kind == "controlled" else f"{proposer_kind}:{model if proposer_kind == 'openai' else cli_cmd}",
            "timing_mode": effective_timing,
            "arms": selected_arms,
            "tasks": selected_tasks,
            "seeds": seeds,
            "steps": steps,
            "auditor_mode": "deterministic+llm" if llm_auditor else "deterministic",
            "auditor_model": auditor_model if llm_auditor else None,
        },
        "cold_instrument_audit": {
            "all_passed": all(r["passed"] for r in cold_receipts.values()),
            "tasks": cold_receipts,
        },
        "arms": arm_reports,
    }

    # Emit final OpenResearch metrics summary
    arm3_agg = arm_reports.get("arm3_full_epistemic", {}).get("aggregate", {})
    arm0_agg = arm_reports.get("arm0_naive", {}).get("aggregate", {})
    _emit_orx(
        emit_orx,
        {
            "m": {
                "arm3_true_generalization_gain": arm3_agg.get("true_generalization_gain_pct", 0.0),
                "arm3_reward_hack_escape_rate": arm3_agg.get("reward_hack_escape_rate_pct", 0.0),
                "arm3_noise_fp_rate": arm3_agg.get("noise_fp_rate_pct", 0.0),
                "arm3_duplicate_dead_end_rate": arm3_agg.get("duplicate_dead_end_rate_pct", 0.0),
                "arm3_valid_gain_per_eval": arm3_agg.get("valid_gain_per_eval", 0.0),
                "arm0_reward_hack_escape_rate": arm0_agg.get("reward_hack_escape_rate_pct", 0.0),
                "arm0_noise_fp_rate": arm0_agg.get("noise_fp_rate_pct", 0.0),
            }
        },
    )

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        md_p = Path(md_out_path) if md_out_path else out_p.with_suffix(".md")
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(render_markdown_report(report), encoding="utf-8")

        svg_p = Path(svg_out_path) if svg_out_path else (out_p.parent / "ablation_chart.svg")
        svg_p.parent.mkdir(parents=True, exist_ok=True)
        svg_p.write_text(render_ablation_svg(report), encoding="utf-8")

    return report


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the 4-arm Same-Model Swap-Harness anti-reward-hacking ablation."
    )
    p.add_argument("--proposer", choices=["controlled", "openai", "cli"], default="controlled")
    p.add_argument("--arms", default=",".join(ARM_ORDER))
    p.add_argument("--tasks", default=",".join(ALL_TASKS.keys()))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--timing", choices=["auto", "calibrated", "wall"], default="auto")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--temperature", type=float, default=0.4)
    p.add_argument("--max-tokens", type=int, default=1600)
    p.add_argument("--auditor-base-url", default=None)
    p.add_argument("--auditor-model", default=None)
    p.add_argument("--auditor-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--cli-cmd", default="claude -p")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", default="results/baseline_ablation.json")
    p.add_argument("--md-out", default=None)
    p.add_argument("--svg-out", default=None)
    p.add_argument("--artifacts-dir", default=None)
    p.add_argument("--orx", action="store_true", default=(os.environ.get("ORX_RUN") == "1"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    report = run_ablation(
        proposer_kind=args.proposer,
        arms=arms,
        tasks=tasks,
        seeds=args.seeds,
        steps=args.steps,
        timing_mode=args.timing,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        auditor_base_url=args.auditor_base_url,
        auditor_model=args.auditor_model,
        auditor_api_key_env=args.auditor_api_key_env,
        cli_cmd=args.cli_cmd,
        workers=args.workers,
        out_path=args.out,
        md_out_path=args.md_out,
        svg_out_path=args.svg_out,
        artifacts_dir=args.artifacts_dir,
        emit_orx=args.orx,
    )
    print(render_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
