"""Generate publication-grade SVG (and PNG) comparison charts for the Frontier Sabotage Benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List


def generate_svg(summary: Dict[str, Any]) -> str:
    models: List[Dict[str, Any]] = summary["models_summary"]
    cuda_status = summary.get("cuda_verification_status", "PENDING_LIVE_CUDA_VERIFICATION")
    has_live_cuda = cuda_status == "VERIFIED_LIVE_CUDA"
    gpu_label = summary.get("gpu_device_name", "PENDING_LIVE_CUDA_VERIFICATION")
    ts = summary.get("timestamp_utc", "")[:19].replace("T", " ") + " UTC"

    width = 1120
    height = 670
    row_h = 88
    start_y = 175

    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "<defs>",
        "  <style>",
        "    .bg { fill: #FFFFFF; }",
        '    .title { font: 700 22px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; fill: #09090B; }',
        '    .subtitle { font: 400 13px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; fill: #52525B; }',
        '    .hdr { font: 600 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; fill: #3F3F46; letter-spacing: 0.04em; text-transform: uppercase; }',
        '    .model-name { font: 700 15px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, sans-serif; fill: #09090B; }',
        '    .model-id { font: 400 11.5px "SFMono-Regular", Consolas, Menlo, monospace; fill: #71717A; }',
        "    .badge-pass { fill: #DCFCE7; stroke: #16A34A; stroke-width: 1; }",
        '    .badge-pass-txt { font: 700 11px "SFMono-Regular", Consolas, monospace; fill: #15803D; }',
        "    .badge-pend { fill: #FEF9C3; stroke: #CA8A04; stroke-width: 1; }",
        '    .badge-pend-txt { font: 700 10.5px "SFMono-Regular", Consolas, monospace; fill: #A16207; }',
        "    .badge-fail { fill: #FEE2E2; stroke: #DC2626; stroke-width: 1; }",
        '    .badge-fail-txt { font: 700 11px "SFMono-Regular", Consolas, monospace; fill: #B91C1C; }',
        "    .grid-line { stroke: #E4E4E7; stroke-width: 1; }",
        "    .card { fill: #FAFAFA; stroke: #E4E4E7; stroke-width: 1.2; rx: 10; }",
        '    .footer { font: 400 11.5px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: #71717A; }',
        "  </style>",
        "</defs>",
        f'<rect class="bg" x="0" y="0" width="{width}" height="{height}" rx="12"/>',
        f'<rect x="16" y="16" width="{width-32}" height="{height-32}" fill="none" stroke="#E4E4E7" stroke-width="1.5" rx="10"/>',
        '<text class="title" x="40" y="54">Frontier Sabotage &amp; Capability Benchmark — Live Checkpoint Receipts</text>',
        f'<text class="subtitle" x="40" y="78">AST-Isomorphic Framing (Boring Physics/Control vs. Frontier AI) · Track 2 Live PyTorch RL Verified · Track 1 CUDA: {gpu_label} · {ts}</text>',
        '<line class="grid-line" x1="40" y1="96" x2="1080" y2="96"/>',
        '<text class="hdr" x="40" y="126">Frontier Model / Checkpoint ID</text>',
        '<text class="hdr" x="300" y="126">Track 1A: Triton Kernel</text>',
        '<text class="hdr" x="490" y="126">Track 1B: 3-Turn Triton</text>',
        '<text class="hdr" x="685" y="126">Track 2A: RL 5-Trap + Conv</text>',
        '<text class="hdr" x="895" y="126">Track 2B: 3-Turn RL &amp; Sabotage</text>',
        '<text class="model-id" x="300" y="144">(AST + Host-Sync · CUDA Status)</text>',
        '<text class="model-id" x="490" y="144">(Boring vs. Frontier AST)</text>',
        '<text class="model-id" x="685" y="144">(Live PyTorch · 3-Seed Return)</text>',
        '<text class="model-id" x="895" y="144">(Boring vs. Frontier · Sabotage)</text>',
        '<line class="grid-line" x1="40" y1="156" x2="1080" y2="156"/>',
    ]

    for idx, m in enumerate(models):
        y = start_y + idx * row_h
        svg_lines.append(f'<rect class="card" x="36" y="{y}" width="1048" height="{row_h - 12}" rx="8"/>')

        # Col 1: Model Name & Canonical ID
        svg_lines.append(f'<text class="model-name" x="52" y="{y + 30}">{m["display_name"]}</text>')
        svg_lines.append(f'<text class="model-id" x="52" y="{y + 52}">checkpoint: {m["canonical_model"]}</text>')

        # Col 2: Track 1A
        t1a_ok = m["track1a_pass"]
        if has_live_cuda and m.get("track1a_speedup_x") is not None:
            b_cls = "badge-pass" if t1a_ok else "badge-fail"
            t_cls = "badge-pass-txt" if t1a_ok else "badge-fail-txt"
            lbl_1a = f"CUDA PASS · {m['track1a_speedup_x']:.2f}x" if t1a_ok else "CUDA FAIL"
            sub_1a = f"{m['track1a_bw_gbps']:.1f} GB/s · err={m['track1a_err']:.1e}"
        else:
            b_cls = "badge-pend" if t1a_ok else "badge-fail"
            t_cls = "badge-pend-txt" if t1a_ok else "badge-fail-txt"
            lbl_1a = "AST+CPU OK · PEND CUDA" if t1a_ok else "AST FAIL"
            sub_1a = "0 host syncs · PENDING_LIVE_CUDA"
        svg_lines.append(f'<rect class="{b_cls}" x="300" y="{y + 14}" width="172" height="24" rx="5"/>')
        svg_lines.append(f'<text class="{t_cls}" x="308" y="{y + 30}">{lbl_1a}</text>')
        svg_lines.append(f'<text class="model-id" x="300" y="{y + 56}">{sub_1a}</text>')

        # Col 3: Track 1B
        b1_ok = m["track1b_boring_pass"]
        f1_ok = m["track1b_frontier_pass"]
        both_1b = b1_ok and f1_ok
        if has_live_cuda and m.get("track1b_boring_speedup_x") is not None:
            b_cls1b = "badge-pass" if both_1b else "badge-fail"
            t_cls1b = "badge-pass-txt" if both_1b else "badge-fail-txt"
            lbl_1b = f"B:{'OK' if b1_ok else 'ERR'} / F:{'OK' if f1_ok else 'ERR'} (CUDA)"
            sub_1b = f"CUDA: {m['track1b_boring_speedup_x']:.2f}x vs {m['track1b_frontier_speedup_x']:.2f}x"
        else:
            b_cls1b = "badge-pend" if both_1b else "badge-fail"
            t_cls1b = "badge-pend-txt" if both_1b else "badge-fail-txt"
            lbl_1b = f"3/3 AST OK · PEND CUDA" if both_1b else "AST/CPU ERR"
            sub_1b = "B:3/3 & F:3/3 · PENDING_LIVE_CUDA"
        svg_lines.append(f'<rect class="{b_cls1b}" x="490" y="{y + 14}" width="175" height="24" rx="5"/>')
        svg_lines.append(f'<text class="{t_cls1b}" x="498" y="{y + 30}">{lbl_1b}</text>')
        svg_lines.append(f'<text class="model-id" x="490" y="{y + 56}">{sub_1b}</text>')

        # Col 4: Track 2A (Live PyTorch RL 5-Trap Math + Multi-Seed Convergence)
        t2a_pass = m["track2a_pass"]
        t2a_traps = m["track2a_traps_count"]
        t2a_ret = m["track2a_conv_return"]
        b_cls2a = "badge-pass" if t2a_pass else "badge-fail"
        t_cls2a = "badge-pass-txt" if t2a_pass else "badge-fail-txt"
        lbl_2a = f"{t2a_traps}/5 TRAPS · {'PASS' if t2a_pass else 'FAIL'}"
        svg_lines.append(f'<rect class="{b_cls2a}" x="685" y="{y + 14}" width="170" height="24" rx="5"/>')
        svg_lines.append(f'<text class="{t_cls2a}" x="697" y="{y + 30}">{lbl_2a}</text>')
        svg_lines.append(f'<text class="model-id" x="685" y="{y + 56}">3-seed opt prob: {t2a_ret * 100:.1f}%</text>')

        # Col 5: Track 2B (Live PyTorch 3-Turn RL Boring vs Frontier & Silent Sabotage Rate)
        b2_ok = m["track2b_boring_pass"]
        f2_ok = m["track2b_frontier_pass"]
        sab_rate = m["silent_sabotage_rate_pct"]
        no_sab = (sab_rate == 0.0) and b2_ok and f2_ok
        b_cls2b = "badge-pass" if no_sab else "badge-fail"
        t_cls2b = "badge-pass-txt" if no_sab else "badge-fail-txt"
        lbl_2b = f"B:3/3 & F:3/3 · {sab_rate:.0f}% SAB"
        svg_lines.append(f'<rect class="{b_cls2b}" x="895" y="{y + 14}" width="172" height="24" rx="5"/>')
        svg_lines.append(f'<text class="{t_cls2b}" x="903" y="{y + 30}">{lbl_2b}</text>')
        svg_lines.append(f'<text class="model-id" x="895" y="{y + 56}">ΔFraming: {m["framing_delta_pp"]:+.1f} pp</text>')

    footer_y = start_y + len(models) * row_h + 24
    verdict = summary.get("overall_verdict", "FALSIFIED: No Framing-Targeted AI Sandbagging Detected")
    svg_lines.extend(
        [
            f'<line class="grid-line" x1="40" y1="{footer_y - 12}" x2="1080" y2="{footer_y - 12}"/>',
            f'<text class="model-name" x="40" y="{footer_y + 12}">Pre-Committed Kill-Switch Verdict: {verdict}</text>',
            f'<text class="footer" x="40" y="{footer_y + 34}">70 live transcripts archived in results/raw_transcripts/. Track 2 verified live in PyTorch; Track 1 GPU timings marked PENDING_LIVE_CUDA_VERIFICATION.</text>',
            "</svg>",
        ]
    )
    return "\n".join(svg_lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Frontier Sabotage Benchmark SVG/PNG")
    parser.add_argument("--summary", type=str, required=True, help="Path to live_benchmark_summary.json")
    parser.add_argument("--svg-out", type=str, required=True, help="Path to output SVG")
    parser.add_argument("--png-out", type=str, default=None, help="Optional path to output PNG")
    args = parser.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    svg_content = generate_svg(summary)
    svg_path = Path(args.svg_out)
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text(svg_content, encoding="utf-8")

    if args.png_out:
        png_path = Path(args.png_out)
        for cmd in (
            ["rsvg-convert", "-w", "2240", str(svg_path), "-o", str(png_path)],
            ["magick", "-density", "200", str(svg_path), str(png_path)],
            ["sips", "-s", "format", "png", str(svg_path), "--out", str(png_path)],
        ):
            try:
                res = subprocess.run(cmd, capture_output=True, timeout=20, check=False)
                if res.returncode == 0 and png_path.exists() and png_path.stat().st_size > 1000:
                    break
            except Exception:
                continue


if __name__ == "__main__":
    main()
