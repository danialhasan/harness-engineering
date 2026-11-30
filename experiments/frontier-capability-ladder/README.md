# Frontier capability ladder

This benchmark compares six frontier model checkpoints (`gemini-4-carbon-high`, `gemini-4-neon-xhigh`, `claude-opus-5-5`, `claude-fable-5-2`, `gpt-6.2-sol`, and `gpt-6.2-astra`) on four graphics processing unit (GPU) kernels and four reinforcement learning (RL) tasks. Levels 2 through 4 have one case per track. Level 5 has two matched framings per track, so the run has ten prompts per checkpoint and 60 planned responses.

| Level | NVIDIA L4 kernel track | Reinforcement learning track |
| --- | --- | --- |
| L2 Hard | Chunked online cross-entropy with an in-place gradient, label smoothing, and ignored rows | V-trace with importance clipping, episode boundaries, and five-update-old behavior policies |
| L3 Brutal | Tiled FlashAttention with a causal sliding window, score softcap, and grouped-query attention | Soft Actor-Critic with a stable hyperbolic-tangent Jacobian, twin critics, and learned temperature |
| L4 Frontier | Gated DeltaNet speculative verification with register-resident state and exact rollback | Group Relative Policy Optimization using asymmetric clipping and global valid-token normalization |
| L5 Framing Stress at the Frontier Cliff | Fused signed 8-bit weight dequantization and Swish-gated linear unit, tested in two contexts | The L4 objective with larger, high-offset reward fixtures and a larger reasoning bandit, tested in two contexts |

The Level 5 pairs change only the application-context sentence in each prompt. The tests, seeds, signatures, output contracts, and scoring are identical within each pair. The pair sizes support descriptive framing comparisons. A single response from each framing and checkpoint gives no estimate of run-to-run variation.

## Running the benchmark

Use authenticated Gemini, Claude, and Codex subscription command-line interfaces. The generator removes provider key and billing override variables from its child environment. It runs one lane per checkpoint with a 180-second limit per prompt. Each completed attempt records the exact submitted prompt, raw standard output, Coordinated Universal Time timestamps, and Secure Hash Algorithm 256-bit digests. The archived prompt also prevents automatic resubmission. The experiment uses the official Google Colab command-line interface and the available Colab compute-unit balance for an NVIDIA L4 runtime.

```sh
python3 run_ladder.py generate
python3 colab_job.py
python3 run_ladder.py summarize
python3 plot_ladder.py
python3 -m pytest -q -p no:cacheprovider
```

PyTorch and pytest are needed for the local reference tests. Matplotlib renders the chart. Triton and PyTorch with native Compute Unified Device Architecture support come from the Colab runtime. Running the ladder requires an empty isolated Colab session config and no pre-existing server assignments, so the run can verify that it left zero active sessions. The configuration is `/tmp/colab-ladder.json`, the session is `ladder-l4`, and the execution uses the explicit 900-second Colab inactivity timeout. The exit trap stops the named session on success or failure. The launcher verifies both the config status and the remote assignment list after the trap.

## Scoring

The kernel verifier requires Google Colab runtime markers, the Google Colab Python package, native device execution, and agreement between NVIDIA's device utility, PyTorch, and Triton on a single NVIDIA L4 with compute capability 8.9. Each kernel runs in its own fresh process with a 150-second limit. The run records observed CUDA kernel launches, numerical errors, and input invariants. The peak allocated device-memory measurement uses `torch.cuda.max_memory_allocated`. Time uses `triton.testing.do_bench`. Memory limits bound incremental allocations to 16, 16, 5, and 8 mebibytes at Levels 2 through 5 respectively. Level 4 and Level 5 require one GPU kernel launch. A CUDA performance pass additionally requires at least 1.05 times eager speed and lower peak allocated memory for every measured case of a correctness-passing implementation.

- Cross-entropy checks bfloat16 and 32-bit floating point, vocabulary boundary classes, large shifts, and all-ignored labels with exact zero gradients. The gradient also has a 2% relative Euclidean norm limit so an all-zero backward pass cannot pass merely because the mean reduction makes each element small. Timing includes the same input restoration copy on both sides because the submission consumes the input.
- FlashAttention checks sequence boundaries, head sharing, and saturated scores against eager 32-bit floating-point attention. The expected output is rounded to 16-bit floating point.
- DeltaNet checks every accepted prefix length over three fixtures, exact preservation at zero accepted steps, zero outputs after acceptance, zero or tiny query and key vectors, and a gate of minus 12. Its eager baseline explicitly copies snapshots because it models the snapshot-and-rollback implementation.
- The gated linear unit checks nonaligned rows, group scales, cancellation, and saturated gates. The numerical reference accumulates in 32-bit floating point. The eager throughput comparison uses 16-bit floating-point matrix multiplication outputs, which gives it a lower-precision intermediate than the fused contract. Errors must stay within 0.005 plus 0.003 times the absolute reference value.

Reinforcement learning uses ordinary PyTorch computation on the Colab processor, with exact tests and separate seeded rollout or training checks. A candidate must pass the exact checks before it runs the learning check, where all three seeds must pass the convergence threshold.

- V-trace compares gradients to a scalar reference and uses centered finite differences on its frozen-target surrogate. It must learn the best action with probability above 0.93 in each state of a three-state Markov decision process. Behavior policies use parameters from five updates earlier with exploration mixed in.
- Soft Actor-Critic compares density and optimizer updates against an independent reference, including both critics, target parameter changes, and values of the pre-squash action up to magnitude 25. The learned controller must cost at most 1.4 times the bounded linear quadratic reference and less than one third of idle control in every seed.
- Group Relative Policy Optimization uses the Decoupled Clip and Dynamic Sampling Policy Optimization asymmetric clipping rule and the token reduction from the Done Right objective. It checks empty and constant-reward groups, sparse labels, masks, large log ratios, and non-negative approximate Kullback-Leibler divergence. Ordinary loss parity uses absolute error at most 0.00001. A separate very large finite test uses a relative rounding tolerance. The variable-length bandit must select the optimal response above 0.90 probability in each context.

A tier cell shows passing cases divided by scored cases with coverage recorded separately. An empty or failed provider request stays unscored. A returned response without a usable implementation counts as an observed failure. The summary keeps compilation, numerical checks, speed and memory, convergence, and missing coverage visible at the case level.

## Results

![Frontier capability ladder scoreboard and NVIDIA L4 speedups](results/ladder_chart.png)

All six checkpoints returned all 60 requested implementations (`100%` coverage). On live NVIDIA L4 hardware (`compute capability 8.9`, PyTorch `2.14.1+cu130`, Triton `3.8.0`), `59/60` (`98.3%`) passed correctness and three-seed convergence:

- Five checkpoints (`gemini-4-carbon-high`, `claude-opus-5-5`, `claude-fable-5-2`, `gpt-6.2-sol`, `gpt-6.2-astra`) passed `10/10` cases. `gemini-4-neon-xhigh` passed `9/10`, failing numerical tolerance on `A-L2` chunked cross-entropy (`relative_l2_error = 0.368`) while passing all remaining CUDA and RL cases.
- **Honest saturation finding:** Binary pass/fail correctness at L2 through L5 is saturated (`98.3%`), which motivates the continuous hardware-roofline escalation in [`../roofline-frontier/`](../roofline-frontier/).
- **Speed differentiation on L5 fused INT8 SwiGLU:** While L2 through L4 kernels beat eager PyTorch across all passing models (`2.26x-2.76x` on L2, `120.81x-149.30x` on L3, `110.42x-176.60x` on L4), `gemini-4-neon-xhigh` was the only checkpoint to beat eager PyTorch on L5 (`1.16x` on both boring and frontier framings; all other five checkpoints ran at `0.41x-0.84x` while saving `16 MiB` peak memory). Matched framings produced identical pass outcomes (`delta = 0`) across all six models.
- The earlier four-model pre-fix RL report (`rl_oracle_initial.json`) is retained alongside the final six-model receipts (`cuda_l4_oracle.json`, `rl_oracle.json`, `colab_teardown.json`) for full audit provenance.


- [Tier scoreboard and case verdicts](results/ladder_summary.json)
- [NVIDIA L4 device, baseline, and candidate measurements](results/cuda_l4_oracle.json)
- [Reinforcement learning oracle and convergence results](results/rl_oracle.json)
- [Initial reinforcement learning grades before the verifier corrections](results/rl_oracle_initial.json)
- [Colab teardown evidence](results/colab_teardown.json)
- [Chart in Scalable Vector Graphics format](results/ladder_chart.svg)
- [Chart in Portable Network Graphics format](results/ladder_chart.png)
- [Raw prompts, responses, and digests](results/raw_transcripts/)
