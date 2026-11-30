#!/usr/bin/env python3
"""Module 3 (V2 Upgrade): 48-Hour Review-Grade Gradient Stability & Purity Diagnostic.

Fixes initial model weights (Base or Instruct) and a Countdown (25%) + DAPO (75%)
mixed candidate pool (e.g., 200-400 problems), runs two independent G=16 candidate
rollouts (seed1, seed2) — or loads pre-generated rollouts — plus an optional G=128
original GradAlign reference, and evaluates all 5 lines in one pass:

  - L1: ref=grpo,                               cand=grpo (G=16; optional G=128 ref)
  - L2: ref=val_pos_sft,                        cand=pos_sft
  - L3: ref=power_sft (filter_correct=False),   cand=pos_sft
  - L4: ref=power_sft (filter_correct=False),   cand=power_snis (snis_alpha=1.5 & 2.0)
  - L5: ref=power_sft (filter_correct=True),    cand=pos_sft

For L2-L5, evaluates BOTH:
  - center_grads in {False, True}
  - learnability_gate in {none, var_weight}

Runs 2 startup Sanity Checks before scoring:
  1. Sign consistency: cos(g_sft, g_grpo_pos) > 0 on the same positive trajectory.
  2. Mean-centering correctness: ||mean(g_i_centered)||_2 < 1e-5.

Prints and saves a Markdown summary table with columns:
  Method | Centered | Gate | Top-25% Countdown Purity (seed1 / seed2) |
  Global Spearman rho | In-Domain Countdown Spearman rho | Corr vs G=128 | Mean/Median ESS
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.loss_and_grads import (
    GradientProjector,
    build_tokenized_sample,
    compute_candidate_gradient,
    compute_grpo_advantages_group,
    compute_grpo_loss,
    compute_ref_gradient,
    compute_sft_loss,
    compute_token_log_probs,
    format_prompt_text,
    summarize_ess,
)
from core.scoring import (
    center_gradients,
    compute_cosine_similarity,
    compute_mean_gradient,
    compute_stability_metrics,
    gradient_l2_norm,
    score_candidates_from_grads,
)
from core.verifiers import verify_response


def load_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text[0] == "[":
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def extract_reward(item: Dict[str, Any]) -> float:
    if "reward" in item and item["reward"] is not None:
        return float(item["reward"])
    if "passed" in item and item["passed"] is not None:
        return 1.0 if bool(item["passed"]) else 0.0
    if "is_correct" in item and item["is_correct"] is not None:
        return 1.0 if bool(item["is_correct"]) else 0.0
    return 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Startup Sanity Checks (Mandatory V2 Assertions)
# ---------------------------------------------------------------------------

def run_startup_sanity_checks(
    model,
    tokenizer,
    sample_prompt: str,
    sample_response: str,
    projector: GradientProjector,
    max_length: int = 512,
) -> None:
    """Run the two mandatory lightweight startup assertions before full evaluation.

    Assertion 1 (Sign Consistency):
        On the same positive trajectory, cos(g_sft, g_grpo_pos) > 0 (expected ~ +1.0).
    Assertion 2 (Mean-Centering Correctness):
        When center_grads=True, ||mean(g_i_centered)||_2 < 1e-5.
    """
    print("\n[Sanity Check] Running startup assertions...")
    device = next(model.parameters()).device
    sample = build_tokenized_sample(
        tokenizer=tokenizer,
        prompt=sample_prompt,
        response=sample_response,
        max_length=max_length,
        reward=1.0,
        group_id=0,
        advantage=0.5,
    )
    input_ids = sample["input_ids"].unsqueeze(0).to(device)
    attn_mask = sample["attention_mask"].unsqueeze(0).to(device)
    resp_mask = sample["response_mask"].unsqueeze(0).to(device)

    # Assertion 1: Sign consistency between SFT and positive-advantage GRPO
    model.zero_grad(set_to_none=True)
    lp_grpo = compute_token_log_probs(model, input_ids, attn_mask, resp_mask)
    loss_grpo = compute_grpo_loss(lp_grpo, torch.tensor([0.5], device=device), resp_mask)
    loss_grpo.backward()
    g_grpo, _ = projector.extract(model, normalize=True)

    model.zero_grad(set_to_none=True)
    lp_sft = compute_token_log_probs(model, input_ids, attn_mask, resp_mask)
    loss_sft = compute_sft_loss(lp_sft, resp_mask, length_normalize=True)
    loss_sft.backward()
    g_sft, _ = projector.extract(model, normalize=True)
    model.zero_grad(set_to_none=True)

    cos_sign = compute_cosine_similarity(g_sft, g_grpo, already_normalized=False)
    print(f"  [Assertion 1] Sign consistency cos(g_sft, g_grpo_pos) = {cos_sign:.6f} (must be > 0)")
    assert cos_sign > 0.0, f"FATAL SIGN MISMATCH: cos(g_sft, g_grpo_pos) = {cos_sign} <= 0!"

    # Assertion 2: Mean-centering residual norm < 1e-5
    rng = torch.Generator().manual_seed(0)
    dim = projector.proj_dim if projector.proj_dim else 64
    dummy_cand = {i: torch.randn(dim, generator=rng) + 3.0 for i in range(8)}
    dummy_ref = torch.randn(dim, generator=rng) + 3.0
    centered_cand, _, _ = center_gradients(dummy_cand, dummy_ref)
    mean_centered = compute_mean_gradient(list(centered_cand.values()))
    mean_norm = gradient_l2_norm(mean_centered)
    print(f"  [Assertion 2] Mean-centering ||mean(g_i_centered)||_2 = {mean_norm:.2e} (must be < 1e-5)")
    assert mean_norm < 1e-5, f"FATAL CENTERING BUG: ||mean(g_i_centered)||_2 = {mean_norm} >= 1e-5!"
    print("[Sanity Check] Both assertions PASSED!\n")


@torch.no_grad()
def generate_candidate_rollouts_hf(
    model,
    tokenizer,
    problems: List[Dict[str, Any]],
    G: int,
    seed: int,
    temperature: float,
    max_new_tokens: int,
    device: str,
) -> List[Dict[str, Any]]:
    set_seed(seed)
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    rollouts: List[Dict[str, Any]] = []

    for prob in tqdm(problems, desc=f"Generating G={G} rollouts (seed={seed})"):
        formatted = format_prompt_text(prob["prompt"], tokenizer)
        enc = tokenizer(formatted, return_tensors="pt").to(device)
        prompt_len = enc["input_ids"].shape[1]

        outputs = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            num_return_sequences=G,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_id,
        )
        for sample_id in range(G):
            resp_ids = outputs[sample_id, prompt_len:]
            resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            reward = verify_response(
                response=resp_text,
                ground_truth=prob["ground_truth"],
                data_source=prob["data_source"],
                prompt=formatted,
                extra_info=prob.get("extra_info"),
            )
            rollouts.append(
                {
                    "group_id": prob["group_id"],
                    "sample_id": sample_id,
                    "data_source": prob["data_source"],
                    "prompt": formatted,
                    "response": resp_text,
                    "reward": float(reward),
                }
            )
    model.train()
    return rollouts


def load_problems_file(path: str, max_candidates: Optional[int] = None) -> List[Dict[str, Any]]:
    raw = load_json_or_jsonl(path)
    if max_candidates is not None:
        raw = raw[:max_candidates]
    problems: List[Dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        extra_info = entry.get("extra_info") or {}
        reward_model = entry.get("reward_model") or {}
        problems.append(
            {
                "group_id": int(extra_info.get("index", entry.get("group_id", idx))),
                "prompt": entry.get("prompt", entry.get("problem", "")),
                "ground_truth": reward_model.get("ground_truth", entry.get("ground_truth", "")),
                "data_source": str(entry.get("data_source", extra_info.get("data_source", ""))),
                "extra_info": extra_info,
            }
        )
    return problems


def extract_candidate_gradients_once(
    model,
    tokenizer,
    cand_rollouts: List[Dict[str, Any]],
    cand_grad_mode: str,
    snis_alpha: float,
    pos_sft_weighting: str,
    mini_batch_size: int,
    max_length: int,
    projector: GradientProjector,
    allowed_group_ids: Optional[set] = None,
) -> Tuple[Dict[int, Any], Dict[int, Dict[str, Any]], Dict[str, float]]:
    """Compute & cache per-problem candidate gradients + metadata + ESS stats once."""
    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in cand_rollouts:
        gid = int(item["group_id"])
        if allowed_group_ids is not None and gid not in allowed_group_ids:
            continue
        groups[gid].append(item)

    grad_map: Dict[int, Any] = {}
    meta_map: Dict[int, Dict[str, Any]] = {}
    ess_list: List[float] = []

    desc = f"Cand={cand_grad_mode}" + (f"(a={snis_alpha})" if cand_grad_mode == "power_snis" else "")
    for gid in tqdm(sorted(groups.keys()), desc=desc, leave=False):
        items = groups[gid]
        samples = [
            build_tokenized_sample(
                tokenizer=tokenizer,
                prompt=it["prompt"],
                response=it["response"],
                max_length=max_length,
                reward=extract_reward(it),
                group_id=gid,
            )
            for it in items
        ]
        res = compute_candidate_gradient(
            model=model,
            group_samples=samples,
            cand_grad_mode=cand_grad_mode,
            power_alpha=snis_alpha,
            pos_sft_weighting=pos_sft_weighting,
            mini_batch_size=mini_batch_size,
            pad_token_id=tokenizer.pad_token_id,
            projector=projector,
            normalize=True,
        )
        grad_map[gid] = res.grad if res.valid else None
        if res.ess is not None:
            ess_list.append(res.ess)
        meta_map[gid] = {
            "group_id": gid,
            "valid": bool(res.valid) if cand_grad_mode != "grpo" else True,
            "pass_rate": res.pass_rate,
            "num_samples": res.num_samples,
            "num_positive": res.num_positive,
            "ess": res.ess,
            "data_source": items[0].get("data_source", ""),
        }

    ess_stats = summarize_ess(ess_list) if cand_grad_mode == "power_snis" else {}
    if cand_grad_mode == "power_snis" and ess_list:
        print(
            f"  [SNIS ESS | alpha={snis_alpha}] "
            f"mean_ESS={ess_stats['mean_ess']:.3f}, "
            f"median_ESS={ess_stats['median_ess']:.3f}, "
            f"min_ESS={ess_stats['min_ess']:.3f}"
        )
    return grad_map, meta_map, ess_stats


def build_records_from_cached_grads(
    cand_grad_map: Dict[int, Any],
    cand_meta_map: Dict[int, Dict[str, Any]],
    ref_grad: Any,
    cand_grad_mode: str,
    center_grads: bool,
) -> List[Dict[str, Any]]:
    sims = score_candidates_from_grads(cand_grad_map, ref_grad, center_grads=center_grads)
    records: List[Dict[str, Any]] = []
    for gid in sorted(cand_meta_map.keys()):
        meta = dict(cand_meta_map[gid])
        sim = sims.get(gid)
        if sim is None:
            meta["similarity"] = 0.0 if cand_grad_mode == "grpo" else None
        else:
            meta["similarity"] = sim
        records.append(meta)
    return records


def _fmt(v: Optional[float], digits: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "N/A"
    return f"{float(v):.{digits}f}"


def render_markdown_table(rows: List[Dict[str, Any]]) -> str:
    header = (
        "| Method | Centered | Gate | Top-25% Countdown Purity (seed1 / seed2) | "
        "Global Spearman rho | In-Domain Countdown Spearman rho | Corr vs G=128 | Mean/Median ESS |"
    )
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        purity = f"{_fmt(r['top25_countdown_frac_s1'], 3)} / {_fmt(r['top25_countdown_frac_s2'], 3)}"
        ess_str = (
            f"{_fmt(r.get('mean_ess'), 2)} / {_fmt(r.get('median_ess'), 2)}"
            if r.get("mean_ess") is not None
            else "-"
        )
        lines.append(
            f"| {r['method']} | {r['centered']} | {r['gate']} | {purity} | "
            f"{_fmt(r['global_spearman'])} | {_fmt(r['countdown_spearman'])} | "
            f"{_fmt(r.get('ref_spearman_avg'))} | {ess_str} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V2 48-Hour Stability & Purity Diagnostic (L1-L5)")
    parser.add_argument("--model_path", type=str, required=True, help="Initial model weights (Base or Instruct)")

    # Validation reference files for L1..L5
    parser.add_argument("--val_rollouts_path", type=str, required=True, help="Val rollouts for L1 (ref=grpo)")
    parser.add_argument("--val_pos_path", type=str, required=True, help="val_pos.jsonl for L2 (ref=val_pos_sft)")
    parser.add_argument(
        "--val_power_unfiltered_path",
        type=str,
        required=True,
        help="val_power.jsonl generated with --filter_correct False (used for L3 & L4; also auto-filtered for L5 if --val_power_filtered_path omitted)",
    )
    parser.add_argument(
        "--val_power_filtered_path",
        type=str,
        default=None,
        help="Optional val_power.jsonl generated with --filter_correct True for L5 (defaults to reward==1 subset of --val_power_unfiltered_path)",
    )

    # Candidate pool & two-seed rollouts
    parser.add_argument("--cand_rollouts_seed1", type=str, default=None, help="Pre-generated G=16 candidate rollouts (seed 1)")
    parser.add_argument("--cand_rollouts_seed2", type=str, default=None, help="Pre-generated G=16 candidate rollouts (seed 2)")
    parser.add_argument("--candidate_problems_path", type=str, default=None, help="Mixed Countdown (25%) + DAPO (75%) candidate pool (.jsonl)")
    parser.add_argument("--max_candidates", type=int, default=400, help="Candidate pool size (recommended: 200-400)")

    # On-the-fly rollout params
    parser.add_argument("--G", type=int, default=16)
    parser.add_argument("--seed1", type=int, default=42)
    parser.add_argument("--seed2", type=int, default=123)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)

    # Optional G=128 original GradAlign reference上界
    parser.add_argument("--ref_scores_path", type=str, default=None, help="Optional JSONL {group_id, similarity} from original GradAlign G=128")
    parser.add_argument("--ref_rollouts_path", type=str, default=None, help="Optional G=128 rollouts to compute original GradAlign reference on the fly")

    # V2 SNIS & projection controls
    parser.add_argument("--snis_alphas", type=float, nargs="+", default=[1.5, 2.0], help="SNIS alphas to evaluate in L4 (default: 1.5 2.0)")
    parser.add_argument("--pos_sft_weighting", type=str, default="uniform", choices=["uniform", "softmax"])
    parser.add_argument("--top_ratio", type=float, default=0.25)
    parser.add_argument("--mini_batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--proj_dim", type=int, default=4096, help="Random projection dim for low-RAM centering (set 0 for full-param grads)")
    parser.add_argument("--proj_seed", type=int, default=42)
    parser.add_argument("--param_name_filter", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="stability_eval_v2_out")
    return parser.parse_args()


def _build_val_samples(tokenizer, raw_items: List[Dict[str, Any]], max_length: int, is_grpo: bool) -> List[Dict[str, Any]]:
    if is_grpo:
        by_g = defaultdict(list)
        for idx, it in enumerate(raw_items):
            by_g[int(it["group_id"])].append((idx, extract_reward(it)))
        advs = [0.0] * len(raw_items)
        for gid, pairs in by_g.items():
            g_adv = compute_grpo_advantages_group([r for _, r in pairs], norm_by_std=False)
            for (idx, _), a in zip(pairs, g_adv.tolist()):
                advs[idx] = a
    else:
        advs = [1.0] * len(raw_items)

    return [
        build_tokenized_sample(
            tokenizer=tokenizer,
            prompt=it["prompt"],
            response=it["response"],
            max_length=max_length,
            reward=extract_reward(it),
            group_id=int(it.get("group_id", i)),
            advantage=advs[i],
        )
        for i, it in enumerate(raw_items)
    ]


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        trust_remote_code=True,
    ).to(args.device)
    model.train()
    if args.use_gradient_checkpointing:
        model.gradient_checkpointing_enable()

    proj_dim = args.proj_dim if (args.proj_dim and args.proj_dim > 0) else None
    projector = GradientProjector(
        proj_dim=proj_dim,
        proj_seed=args.proj_seed,
        param_name_filter=args.param_name_filter,
    )

    # Load validation datasets first (also provides a real positive trajectory for Sanity Check 1)
    val_grpo_raw = load_json_or_jsonl(args.val_rollouts_path)
    val_pos_raw = load_json_or_jsonl(args.val_pos_path)
    val_power_unfilt_raw = load_json_or_jsonl(args.val_power_unfiltered_path)
    if args.val_power_filtered_path:
        val_power_filt_raw = load_json_or_jsonl(args.val_power_filtered_path)
    else:
        val_power_filt_raw = [x for x in val_power_unfilt_raw if extract_reward(x) >= 0.5]

    # Mandatory startup Sanity Checks (Assertions 1 & 2)
    sanity_src = val_pos_raw[0] if val_pos_raw else val_power_unfilt_raw[0]
    run_startup_sanity_checks(
        model=model,
        tokenizer=tokenizer,
        sample_prompt=sanity_src["prompt"],
        sample_response=sanity_src["response"],
        projector=projector,
        max_length=min(512, args.max_length),
    )

    # 1. Load or generate two-seed candidate rollouts
    domain_map: Dict[int, str] = {}
    allowed_gids: Optional[set] = None
    problems: List[Dict[str, Any]] = []

    if args.candidate_problems_path:
        problems = load_problems_file(args.candidate_problems_path, max_candidates=args.max_candidates)
        for p in problems:
            domain_map[p["group_id"]] = p["data_source"]
        allowed_gids = {p["group_id"] for p in problems}

    if args.cand_rollouts_seed1 and args.cand_rollouts_seed2:
        rollouts_s1 = load_json_or_jsonl(args.cand_rollouts_seed1)
        rollouts_s2 = load_json_or_jsonl(args.cand_rollouts_seed2)
    else:
        if not problems:
            raise ValueError("Provide either (--cand_rollouts_seed1 & --cand_rollouts_seed2) or --candidate_problems_path")
        rollouts_s1 = generate_candidate_rollouts_hf(
            model, tokenizer, problems, args.G, args.seed1, args.temperature, args.max_new_tokens, args.device
        )
        rollouts_s2 = generate_candidate_rollouts_hf(
            model, tokenizer, problems, args.G, args.seed2, args.temperature, args.max_new_tokens, args.device
        )
        with open(os.path.join(args.output_dir, f"rollouts_seed{args.seed1}.jsonl"), "w", encoding="utf-8") as f:
            for r in rollouts_s1:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.output_dir, f"rollouts_seed{args.seed2}.jsonl"), "w", encoding="utf-8") as f:
            for r in rollouts_s2:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if not domain_map:
        gids_seen: List[int] = []
        for item in rollouts_s1:
            gid = int(item["group_id"])
            if gid not in domain_map:
                domain_map[gid] = str(item.get("data_source", ""))
                gids_seen.append(gid)
        if args.max_candidates is not None and len(gids_seen) > args.max_candidates:
            allowed_gids = set(gids_seen[: args.max_candidates])

    # 2. Compute all 4 validation reference gradients once on fixed theta_0
    print("Computing validation reference gradients (grpo, val_pos_sft, power_unfiltered, power_filtered)...")
    g_val_grpo = compute_ref_gradient(
        model, _build_val_samples(tokenizer, val_grpo_raw, args.max_length, is_grpo=True),
        "grpo", args.mini_batch_size, tokenizer.pad_token_id, projector, normalize=True,
    ).grad
    g_val_pos = compute_ref_gradient(
        model, _build_val_samples(tokenizer, val_pos_raw, args.max_length, is_grpo=False),
        "val_pos_sft", args.mini_batch_size, tokenizer.pad_token_id, projector, normalize=True,
    ).grad
    g_val_power_unfilt = compute_ref_gradient(
        model, _build_val_samples(tokenizer, val_power_unfilt_raw, args.max_length, is_grpo=False),
        "power_sft", args.mini_batch_size, tokenizer.pad_token_id, projector, normalize=True,
    ).grad
    g_val_power_filt = compute_ref_gradient(
        model, _build_val_samples(tokenizer, val_power_filt_raw, args.max_length, is_grpo=False),
        "power_sft", args.mini_batch_size, tokenizer.pad_token_id, projector, normalize=True,
    ).grad

    # 3. Optional G=128 original GradAlign reference scores
    ref_scores: Optional[Dict[int, float]] = None
    if args.ref_scores_path:
        ref_scores = {
            int(r["group_id"]): float(r["similarity"])
            for r in load_json_or_jsonl(args.ref_scores_path)
            if r.get("similarity") is not None
        }
    elif args.ref_rollouts_path:
        print("Computing G=128 reference GradAlign scores...")
        ref_rollouts = load_json_or_jsonl(args.ref_rollouts_path)
        ref_gmap, ref_meta, _ = extract_candidate_gradients_once(
            model, tokenizer, ref_rollouts, "grpo", 2.0, args.pos_sft_weighting,
            args.mini_batch_size, args.max_length, projector, allowed_gids,
        )
        ref_recs = build_records_from_cached_grads(ref_gmap, ref_meta, g_val_grpo, "grpo", center_grads=False)
        ref_scores = {int(r["group_id"]): float(r["similarity"]) for r in ref_recs if r["similarity"] is not None}

    # 4. Extract & cache candidate gradients ONCE per unique candidate mode across seed1 & seed2
    print("\nExtracting candidate gradients for seed1 & seed2...")
    cand_cache: Dict[str, Tuple[Any, Any, Any, Any, Dict[str, float]]] = {}

    # grpo (L1)
    g1, m1, _ = extract_candidate_gradients_once(
        model, tokenizer, rollouts_s1, "grpo", 2.0, args.pos_sft_weighting,
        args.mini_batch_size, args.max_length, projector, allowed_gids,
    )
    g2, m2, _ = extract_candidate_gradients_once(
        model, tokenizer, rollouts_s2, "grpo", 2.0, args.pos_sft_weighting,
        args.mini_batch_size, args.max_length, projector, allowed_gids,
    )
    cand_cache["grpo"] = (g1, m1, g2, m2, {})

    # pos_sft (shared across L2, L3, L5)
    g1, m1, _ = extract_candidate_gradients_once(
        model, tokenizer, rollouts_s1, "pos_sft", 2.0, args.pos_sft_weighting,
        args.mini_batch_size, args.max_length, projector, allowed_gids,
    )
    g2, m2, _ = extract_candidate_gradients_once(
        model, tokenizer, rollouts_s2, "pos_sft", 2.0, args.pos_sft_weighting,
        args.mini_batch_size, args.max_length, projector, allowed_gids,
    )
    cand_cache["pos_sft"] = (g1, m1, g2, m2, {})

    # power_snis for each requested snis_alpha (L4)
    for alpha in args.snis_alphas:
        key = f"power_snis_{alpha}"
        g1, m1, ess1 = extract_candidate_gradients_once(
            model, tokenizer, rollouts_s1, "power_snis", alpha, args.pos_sft_weighting,
            args.mini_batch_size, args.max_length, projector, allowed_gids,
        )
        g2, m2, ess2 = extract_candidate_gradients_once(
            model, tokenizer, rollouts_s2, "power_snis", alpha, args.pos_sft_weighting,
            args.mini_batch_size, args.max_length, projector, allowed_gids,
        )
        ess_avg = {
            "mean_ess": 0.5 * (ess1.get("mean_ess", float("nan")) + ess2.get("mean_ess", float("nan"))),
            "median_ess": 0.5 * (ess1.get("median_ess", float("nan")) + ess2.get("median_ess", float("nan"))),
            "min_ess": min(ess1.get("min_ess", float("nan")), ess2.get("min_ess", float("nan"))),
        }
        cand_cache[key] = (g1, m1, g2, m2, ess_avg)

    # 5. Evaluate L1-L5 across center_grads in {False, True} and gate in {none, var_weight}
    lines_spec: List[Tuple[str, Any, str, str, List[bool], List[str]]] = [
        ("L1: grpo + grpo (G=16)", g_val_grpo, "grpo", "grpo", [False], ["none", "var_weight"]),
        ("L2: val_pos_sft + pos_sft", g_val_pos, "pos_sft", "pos_sft", [False, True], ["none", "var_weight"]),
        ("L3: power_sft(unfilt) + pos_sft", g_val_power_unfilt, "pos_sft", "pos_sft", [False, True], ["none", "var_weight"]),
    ]
    for alpha in args.snis_alphas:
        lines_spec.append(
            (f"L4: power_sft(unfilt) + snis(a={alpha})", g_val_power_unfilt, f"power_snis_{alpha}", "power_snis", [False, True], ["none", "var_weight"])
        )
    lines_spec.append(
        ("L5: power_sft(filt) + pos_sft", g_val_power_filt, "pos_sft", "pos_sft", [False, True], ["none", "var_weight"])
    )

    table_rows: List[Dict[str, Any]] = []
    for method_name, ref_grad, cache_key, cand_mode, center_opts, gate_opts in lines_spec:
        g1, m1, g2, m2, ess_stats = cand_cache[cache_key]
        for centered in center_opts:
            recs1 = build_records_from_cached_grads(g1, m1, ref_grad, cand_mode, center_grads=centered)
            recs2 = build_records_from_cached_grads(g2, m2, ref_grad, cand_mode, center_grads=centered)
            for gate in gate_opts:
                metrics = compute_stability_metrics(
                    recs1, recs2, domain_map, gate=gate, top_ratio=args.top_ratio, ref_scores=ref_scores
                )
                row = {
                    "method": method_name,
                    "centered": str(centered),
                    "gate": gate,
                    **metrics,
                    "mean_ess": ess_stats.get("mean_ess"),
                    "median_ess": ess_stats.get("median_ess"),
                    "min_ess": ess_stats.get("min_ess"),
                }
                table_rows.append(row)

    md_table = render_markdown_table(table_rows)
    print("\n" + md_table + "\n")

    md_path = os.path.join(args.output_dir, "stability_summary.md")
    json_path = os.path.join(args.output_dir, "stability_summary.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_table + "\n")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2)
    print(f"Saved Markdown summary -> {md_path}")
    print(f"Saved JSON summary     -> {json_path}")


if __name__ == "__main__":
    main()
