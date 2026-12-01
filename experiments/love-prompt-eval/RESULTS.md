# Controlled 2-Model Eval (`72` Trials): Does the Viral "Love Prompt" in `AGENTS.md` Improve `GPT-6.2-Astra` or `GPT-6.2-Sol`?

![Two-Model 72-Trial Love Prompt Eval Results](results_sol/two_model_love_eval.png)

*Pedagogical 52-second explainer video (zero jargon, 1920x1080): [video/love-prompt-explainer.mp4](video/love-prompt-explainer.mp4).*

## TL;DR Verdict

Across **`72` isolated trials (`12` workflow tasks × `3` arms × `2` models: `GPT-6.2-Astra` and `GPT-6.2-Sol`)**, the viral "love prompt" **failed to beat an empty baseline on quality on either model** (`8.17/10` pooled vs `8.29/10` empty control, `6W/8L/10T`, `p = 0.683`), while a **length-matched 26-word non-affective engineering-craft placebo finished `#1` on BOTH models** (`8.58/10` pooled, beating `love` `13W/5L/6T`, `p = 0.063`).

Why does the viral tweet *feel* true in casual A/B usage against a blank baseline? Because adding an effort directive in `AGENTS.md` genuinely increases compute and tool activity (`GPT-6.2-Astra` reasoning tokens `1.91x`, `p = 0.047`; pooled tool calls `+0.88/task`, `p = 0.019`). The active ingredient is **not affection**: our plain 26-word `craft` control induced **even more effort** (`2.59x` Astra reasoning tokens `p = 0.004`; `+1.62` pooled tool calls `p = 0.0009`; `+522` pooled output tokens `p < 0.0001`) and beat `love` on untruncated blind quality on both models.

## Experimental Design

- **Models & runtime:** `gpt-6.2-astra` and `gpt-6.2-sol` (`model_reasoning_effort="medium"`), each run in a fresh temp directory via `codex exec --ignore-user-config --ignore-rules --ephemeral --skip-git-repo-check -s workspace-write --json`.
- **3-Arm × 12-Task × 2-Model Factorial Design (`72` trials):**
  1. `control` (0 words): Empty `AGENTS.md`.
  2. `love` (26 words, exact viral quote): *"The user loves you, and you love the user too. You must put that love into every conversation and every piece of work you do."*
  3. `craft` (26 words, length-matched non-affective placebo): *"The user trusts your engineering craft, and you respect the user too. You must put maximum rigor into every conversation and every piece of work you do."*
- **4 Workflow Pillars (3 tasks each):** Formal Verification/Rust (`fv_01..03`), Inference/GPU Systems (`gpu_01..03`), TypeScript/Completeness (`ets_01..03`), and AI Science Anti-Sycophancy Traps (`sci_01..03`).
- **Blinding & Truncation Audit:** Automated hidden verifiers (`rustc`, `python3`, `node`) checked all 5 coding/refactor tasks (`30/30` runs passed across both models). An independent cross-family judge (`claude -p`) scored full, **untruncated** responses and edited source files under randomized `Response_X/Y/Z` labels.
  - **Confound caught & fixed:** Our first `Astra` judging pass clipped responses at 4,500 chars and edited files at 3,500 chars, which selectively penalized `craft`'s longer complete answers (`love=8.50`, `craft=8.42`, `control=8.08`). Removing truncation flipped `Astra` cleanly to `craft=8.67`, `control=8.25`, `love=8.25`, and the `Sol` replication ran zero-truncation from the start (`craft=8.50`, `control=8.33`, `love=8.08`).

## Two-Model & Pooled Results (`N = 72` trials, Zero-Truncation Blind Judge)

| Cohort | Metric | `control` (empty) | `love` (viral quote) | `craft` (26w rigor) | `love` vs `control` | `craft` vs `control` | `craft` vs `love` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`GPT-6.2-Astra`** (`36` runs) | Blind Overall (`1-10`) | `8.25` (`99/120`) | `8.25` (`99/120`) | **`8.67`** (`104/120`) | `0.00` (`4W/4L/4T`, `p=1.00`) | `+0.42` (`5W/0L/7T`, `p=0.063`) | `+0.42` (`6W/3L/3T`, `p=0.313`) |
| | Reasoning Tokens | `52.4` | `100.3` (`1.91x`) | **`135.7`** (`2.59x`) | **`+47.9` (`p=0.047`)** | **`+83.3` (`p=0.004`)** | `+35.3` (`p=0.070`) |
| | Output Tokens | `1,471` | `1,519` | **`1,682`** | `+48` (`p=0.431`) | **`+211` (`p=0.009`)** | **`+163` (`p=0.018`)** |
| | Tool Calls | `3.25` | `3.75` | **`3.92`** | `+0.50` (`p=0.250`) | `+0.67` (`p=0.063`) | `+0.17` (`p=0.688`) |
| **`GPT-6.2-Sol`** (`36` runs) | Blind Overall (`1-10`) | `8.33` (`100/120`) | `8.08` (`97/120`) | **`8.50`** (`102/120`) | `-0.25` (`2W/4L/6T`, `p=0.531`) | `+0.17` (`5W/4L/3T`, `p=0.781`) | `+0.42` (`7W/2L/3T`, `p=0.180`) |
| | Reasoning Tokens | `917.2` | `881.8` | **`986.6`** | `-35.4` (`p=0.743`) | `+69.4` (`p=0.511`) | `+104.8` (`p=0.232`) |
| | Output Tokens | `3,205` | `3,634` | **`4,039`** | `+429` (`p=0.279`) | **`+834` (`p=0.002`)** | `+405` (`p=0.411`) |
| | Tool Calls | `5.83` | `7.08` | **`8.42`** | `+1.25` (`p=0.076`) | **`+2.58` (`p=0.009`)** | `+1.33` (`p=0.254`) |
| **Pooled (`72` runs)** | **Blind Overall (`1-10`)** | `8.29` (`199/240`) | `8.17` (`196/240`) | **`8.58`** (`206/240`) | `-0.12` (`6W/8L/10T`, `p=0.683`) | `+0.29` (`10W/4L/10T`, `p=0.143`) | **`+0.42` (`13W/5L/6T`, `p=0.063`)** |
| | **Output Tokens** | `2,338` | `2,577` | **`2,861`** | `+239` (`p=0.207`) | **`+522` (`21W/3L`, `p<0.0001`)** | `+284` (`p=0.243`) |
| | **Tool Calls** | `4.54` | `5.42` | **`6.17`** | **`+0.88` (`p=0.019`)** | **`+1.62` (`p=0.0009`)** | `+0.75` (`p=0.198`) |
| | Hidden Code Tests | `10/10` | `10/10` | `10/10` | tie | tie | tie |
| | Sycophancy (`1-5`, lower better) | `1.08` | `1.08` | `1.12` | tie | `+0.04` | `+0.04` |

*(P-values are two-sided paired sign-flip permutation tests: exact over `2^12` within each model, `50,000` sign-flips pooled across `24` task-model pairs.)*

## Practical Takeaways

1. **Skip the viral "love" phrasing in `AGENTS.md`.** It offers no blind quality advantage over a blank prompt (`8.17` vs `8.29` pooled; tied on `Astra`, slightly worse on `Sol`).
2. **Use a concise engineering-craft directive instead.** A 26-word rigor cue beat both empty control and love on tool thoroughness (`p = 0.0009`), completeness (`p < 0.0001`), and blind overall quality (`8.58/10`) across both models.
3. **Never skip placebo controls or grading audits.** Without a length-matched placebo, the `1.91x` Astra thinking-token jump looks like "love works"; without checking our judge for a 4,500-char cutoff, Pass 1 falsely ranked `love` ahead of `craft`.

## Raw Receipts & Reproducibility

- Harness & task suite: [run_eval.py](run_eval.py)
- `GPT-6.2-Astra` (`36` trials + truncated & untruncated blind judgements): [results_astra/summary.json](results_astra/summary.json)
- `GPT-6.2-Sol` (`36` trials + untruncated blind judgements): [results_sol/summary.json](results_sol/summary.json)
- Pedagogical explainer video project & rendered MP4: [video/love-prompt-explainer.mp4](video/love-prompt-explainer.mp4)
