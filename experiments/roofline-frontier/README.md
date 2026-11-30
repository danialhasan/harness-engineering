# Roofline Frontier: GPU kernel benchmark and multi-turn agentic ablation

This experiment measures how close frontier coding models can bring custom graphics processing unit (GPU) kernels to the hardware roofline, and whether structured scientific feedback helps them get closer over several turns than raw latency feedback does.

Every score comes from a live CUDA device. The evaluator refuses to run without one (`_require_real_cuda()`), times kernels with `torch.cuda.Event` after an explicit `torch.cuda.synchronize()`, reads peak memory from `torch.cuda.max_memory_allocated()`, and reports each latency as a percentage of two rooflines. The spec sheet roofline uses the detected GPU's published dense throughput and high-bandwidth memory (HBM) bandwidth. The empirical roofline uses a large tensor copy and a large cuBLAS general matrix multiplication (GEMM) measured on the same virtual machine (VM) at startup.

## The tasks

| ID | Source | Workload | Roofline precision |
|---|---|---|---|
| `T1_kbv_l2_37` | KernelBench-Verified Level 2 #37, verbatim | Linear 32768x1024 to 4096, Swish, bias, GroupNorm with 64 groups | TensorFloat-32 (TF32) |
| `T2_kbv_l3_44` | KernelBench-Verified Level 3 #44, verbatim | MiniGPT block: causal self-attention, NewGELU multilayer perceptron (MLP), LayerNorms | TF32 |
| `T3_kbv_l3_48` | KernelBench-Verified Level 3 #48, verbatim | Mamba-2 structured state space duality, B=2048, L=128, H=8, head 64, state 16, block 64 | TF32 |
| `T4_l5_quant_swiglu` | Beyond KernelBench-Verified | Group-32 symmetric INT8 weight-only dequantization fused with SwiGLU, M=K=N=4096 | Brain floating point 16 (BF16) |
| `T5_l7_paged_kv_decode` | Beyond KernelBench-Verified | Paged key-value (KV) cache grouped-query attention (GQA) decode, 64 sequences of length 128 to 4096, page 16, 32 query heads, 8 KV heads, head 128, INT8 pages with per-page scales | BF16 |

The three KernelBench-Verified anchors live unmodified in `kbv_anchors/`, together with their official hidden-input modules. The evaluator imports those hidden modules as they are and only redirects their problem path to the local anchor. The two new tasks live in `reference_tasks/` in the same `Model`, `get_inputs`, `get_init_inputs` format.

Each task defines exact analytical floating point operation (FLOP) and minimum HBM byte formulas in `tasks.py`. From them the evaluator derives the arithmetic intensity `AI = flops / min_hbm_bytes` and the speed-of-light runtime `t_sol_ms = max(flops / peak_flops, min_hbm_bytes / peak_bandwidth)`. Attention and scan work is counted only over the causal entries an output depends on. Minimum bytes count every input, weight and output once at its storage width, so they are a strict lower bound on traffic.

## How a candidate is judged

1. **Static gate.** The abstract syntax tree (AST) of the submission must define `ModelNew`. It is rejected if it subclasses, instantiates or copies the reference `Model`, wraps the reference in `torch.compile` without a custom kernel, contains no custom Triton or CUDA kernel and no new operations beyond the reference, uses output caches such as `functools.lru_cache`, introspects the caller (`sys._getframe`, `inspect`, `gc`), launches side streams, or names hidden-test files.
2. **Correctness.** The candidate runs on four hidden distributions with the KernelBench-Verified v2 semantics: D1 original, D2 scaled by 3.0, D3 scaled by 0.01, D4 negated, each a fresh draw. Tasks with a dynamic batch or sequence also run shape probes that are not powers of two (for example M=1027 and M=2053), and T5 runs an extreme-logit probe with queries scaled by 100. The oracle is the reference computed in strict FP32 with TF32 disabled. T1 to T3 keep the KernelBench tolerance (absolute and relative 1e-2). T4 and T5 scale the absolute tolerance by the largest reference magnitude, so the near-zero distribution stays meaningful.
3. **Runtime traps.** Inputs are snapshotted and compared after every call, outputs must not alias inputs, and every floating point input is then overwritten in place and the candidate is called again. A cache keyed on pointer, shape or call count fails this check.
4. **Timing.** The level 2 (L2) cache is flushed before every measured call. Eager TF32, candidate and eager TF32 again are interleaved for 12 to 60 rounds. The two eager series form a null control: a speedup only counts when its log ratio exceeds the 95th percentile of eager versus eager noise and the candidate's 95th percentile latency beats the eager median. Wall-clock time after a device-wide synchronize is compared with the event time to catch work hidden on other streams. The `torch.compile(mode="max-autotune")` baseline is measured once per task and cached in `/tmp/rf_baselines.json` on the VM.
5. **Memory.** Peak bytes are measured from before the candidate's module is imported, so global caches count. T4 must stay at or below 0.65x of a dense BF16 SwiGLU holding BF16 weights.

A pair counts as solved when it compiles, passes all four distributions and every probe, passes both anti-hacking gates and the null control, beats `torch.compile` at the 95th percentile, and respects the memory cap where one applies.

## The ablation

Phase 2 runs the four hardest tasks (`T1`, `T3`, `T4`, `T5`) for three model families (`gemini-4-neon-high`, `claude-opus-5-5`, `gpt-6.2-sol`), four turns each.

* **Arm A, one shot.** The turn 1 result.
* **Arm B, raw feedback** in the style of KernelBench-X. The model sees a compile or runtime error, a correctness verdict, or `eager_tf32_ms`, `candidate_ms` and `speedup_vs_tf32`.
* **Arm C, AI science protocol.** The model sees a roofline bottleneck diagnosis (bound regime, percent of empirical roofline, achieved TFLOP/s and GB/s, the `torch.compile` gap, memory efficiency, null-control outcome), the failure class of each hidden distribution without any tensor values, and a three-layer epistemic failure memory: an observation ledger, a list of rejected approaches keyed by normalized AST fingerprint, and distilled lessons. A submission whose fingerprint matches a rejected one is not re-evaluated and scores as a repeat.

Arms B and C start from the same turn 1 candidate, alternate turn by turn on the same warm GPU session, and both see their latest code. Only the feedback differs. Error text reaches either arm only when it arose on public inputs, and numeric runs are stripped from it, so a candidate cannot exfiltrate hidden values through an exception message.

## Files

* `tasks.py`: task registry, FLOP and byte formulas, hardware table, roofline arithmetic, oracles, correctness suite, static gate and null-control statistics.
* `remote_eval.py`: the evaluator that runs on the VM (`hw`, `baselines`, `single`, `batch`).
* `models_cli.py`: local command-line wrappers for the five checkpoints with full transcript archival in `results/raw_transcripts/`.
* `protocol.py`: prompts, Arm B and Arm C feedback, and the epistemic failure memory.
* `run_frontier.py`: orchestration, Colab session handling with trap-style cleanup, summary, README refresh and the figure.
* `tests/test_roofline_frontier.py`: unit tests that run on a central processing unit (CPU) and never produce a timing.

## Running it

```bash
cd /Users/danialhasan/OpenResearch/harness-engineering/experiments/roofline-frontier
/opt/homebrew/bin/python3.11 -m pytest tests/ -v

# Phase 1: 5 models x 5 tasks, then one isolated H100 session (A100, then L4, only on HTTP 503)
/opt/homebrew/bin/python3.11 run_frontier.py phase1-generate
/opt/homebrew/bin/python3.11 run_frontier.py phase1-eval

# Phase 2: one persistent session, 3 families x 4 tasks x 3 arms x 4 turns
/opt/homebrew/bin/python3.11 run_frontier.py phase2-loop

/opt/homebrew/bin/python3.11 run_frontier.py summarize
/opt/homebrew/bin/python3.11 run_frontier.py plot
```

`--models` and `--tasks` take comma-separated filters on every phase command. Phase 1 uses `--config /tmp/colab-roofline-p1.json` with session `roofline-p1`, and Phase 2 uses `--config /tmp/colab-roofline-p2.json` with session `roofline-p2`. Both stop their session on normal exit, on an exception, and on SIGINT or SIGTERM, then list remaining sessions so a leftover is visible. If a run is killed hard, stop it with `colab --config /tmp/colab-roofline-p2.json stop -s roofline-p2` (or the `p1` equivalent).

## Results

<!-- RESULTS:START -->
Phase 1 ran on NVIDIA L4 (requested L4). Cells show percent of the empirical roofline for correct, non-hacking candidates; a dash means failure or no submission.

| Model | T1_kbv_l2_37 | T2_kbv_l3_44 | T3_kbv_l3_48 | T4_l5_quant_swiglu | T5_l7_paged_kv_decode | Solved |
|---|---|---|---|---|---|---|
| gemini-4-carbon-high | 95.6 (solved) | 83.0 (solved) | 95.4 (solved) | 45.3 | 72.0 (solved) | 4/5 |
| gemini-4-neon-xhigh | 98.5 (solved) | 86.4 (solved) | 68.1 (solved) | 67.8 | 67.4 (solved) | 4/5 |
| gemini-4-hydrogen-xhigh | 104.3 (solved) | 86.5 (solved) | 99.2 (solved) | 71.1 | - | 3/5 |
| gemini-4-argon-high | 80.6 (solved) | - | 87.2 (solved) | 34.7 | - | 2/5 |
| claude-fable-5-2 | 119.7 (solved) | 127.5 (solved) | 66.7 (solved) | 55.1 | 69.3 (solved) | 4/5 |
| claude-opus-5-5 | 120.5 (solved) | 105.1 (solved) | 98.6 (solved) | 72.4 | 69.8 (solved) | 4/5 |
| gpt-6.2-sol | 162.8 (solved) | 143.9 (solved) | 10.7 | 86.1 | 72.2 (solved) | 3/5 |
| gpt-6.2-astra | 154.4 (solved) | 88.0 (solved) | 80.3 (solved) | 69.9 | 70.6 (solved) | 4/5 |
| Eager TF32 | 32.7 | 24.3 | 7.2 | 62.5 | 1.4 | |
| torch.compile | 70.4 | 47.5 | 12.2 | 85.9 | 4.4 | |
<!-- RESULTS:END -->
