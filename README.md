# Power-LESS GradAlign (V2 Review-Hardened Edition)

Minimal incremental V2 upgrade on top of V1 (`../power_gradalign_v1`), designed to resolve all 4 reviewer-critical diagnostics in 48 hours without modifying the downstream VERL GRPO training loop.

## What's New in V2 (Incremental over V1)

1. **Killer Baseline `val_pos_sft`** (`scripts/gen_val_pos_sft.py` + `--ref_grad_mode val_pos_sft`)
   - Standard rejection sampling (`temperature=1.0`, `N=16` or `32`) on the validation set, verifier-filtered to `reward == 1`, saved to `val_pos.jsonl` with problem coverage statistics.
   - `scripts/gen_val_power.py` supports both `--filter_correct True` and `--filter_correct False`.
2. **Gradient Mean-Centering** (`--center_grads {False, True}`)
   - Strips out the common language-modeling direction shared across Forward-KL/NLL gradients:
     $$\bar{g} = \frac{1}{|V|}\sum_{i \in V} g_i, \quad \tilde{g}_i = g_i - \bar{g}, \quad \tilde{g}_{\text{val}} = g_{\text{val}} - \bar{g}$$
   - Operates directly in the low-dimensional projected space (`--proj_dim`, zero extra VRAM).
3. **Softer SNIS + ESS Monitoring** (`--snis_alpha`, default `2.0`, tested at `1.5` and `2.0`)
   - Strictly uses length-normalized average log-prob $\bar{\ell}_{ij}$.
   - Tracks per-problem $\text{ESS} = 1 / \sum_j w_{ij}^2$ and logs pool-wide `mean_ESS`, `median_ESS`, `min_ESS`.
4. **5-Line 48-Hour Diagnostic Suite** (`scripts/eval_grad_stability.py`)
   - Runs 2 startup sanity assertions (sign consistency $\cos(g_{\text{sft}}, g_{\text{grpo+}}) > 0$ and centering norm $\|\text{mean}(\tilde{g}_i)\|_2 < 10^{-5}$).
   - Evaluates **L1–L5** across `center_grads in {False, True}` and `learnability_gate in {none, var_weight}`, outputting a ready-to-paste Markdown table (`stability_summary.md`).

## Quickstart (48-Hour Diagnostic Workflow)

### Step 1: Generate Offline Validation Trajectories (Base Model Recommended)

```bash
# 1a. Killer baseline: standard rejection sampling (Val-Pos-SFT)
python scripts/gen_val_pos_sft.py \
  --model_path /path/to/Qwen2.5-Math-1.5B-Base \
  --val_path /path/to/countdown_val.jsonl \
  --output_path val_pos.jsonl \
  --num_samples 16 --temperature 1.0

# 1b. Verifier-free Power Sampling (also auto-filterable to reward==1 for L5)
python scripts/gen_val_power.py \
  --model_path /path/to/Qwen2.5-Math-1.5B-Base \
  --val_path /path/to/countdown_val.jsonl \
  --output_path val_power_unfilt.jsonl \
  --alpha 4.0 --num_samples 4 --filter_correct False
```

### Step 2: Run 5-Line Diagnostic (`L1`–`L5`)

```bash
python scripts/eval_grad_stability.py \
  --model_path /path/to/Qwen2.5-Math-1.5B-Base \
  --val_rollouts_path /path/to/val_rollouts.jsonl \
  --val_pos_path val_pos.jsonl \
  --val_power_unfiltered_path val_power_unfilt.jsonl \
  --candidate_problems_path /path/to/countdown25_dapo75_400.jsonl \
  --max_candidates 400 \
  --G 16 --seed1 42 --seed2 123 \
  --snis_alphas 1.5 2.0 \
  --proj_dim 4096 \
  --output_dir stability_eval_v2_out
```

Optional: pass `--ref_scores_path` or `--ref_rollouts_path` to include `Corr vs G=128`.

### Step 3: Unit Tests

```bash
python3 tests/test_power_gradalign.py
```
