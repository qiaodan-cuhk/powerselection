#!/usr/bin/env python3
"""Module 2 (Standalone Runner): Power-GradAlign gradient scoring & data selection.

Supports all 3 switches with original GradAlign (grpo + grpo + none) as default:
  --ref_grad_mode      {grpo, power_sft}
  --cand_grad_mode     {grpo, power_snis, pos_sft}
  --learnability_gate  {none, filter_silent, var_weight}

Outputs:
  - scores_path (JSONL): per-problem similarity, pass_rate, valid, gated score
  - selected_output_dir (optional): train.jsonl (and train.parquet if datasets installed)
    containing ONLY the selected candidate problems, ready for downstream VERL GRPO
    training without touching the training loop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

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
    compute_ref_gradient,
    summarize_ess,
)
from core.scoring import (
    apply_learnability_gate,
    compute_cosine_similarity,
    score_candidates_from_grads,
    select_top_k,
    str2bool,
)


def load_records(path: str) -> List[Dict[str, Any]]:
    """Load JSON list or JSONL file."""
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Power-GradAlign Gradient Scoring & Data Selection")
    parser.add_argument("--model_path", type=str, required=True, help="Model checkpoint path (theta_t)")
    parser.add_argument("--cand_rollouts_path", type=str, required=True, help="Candidate rollouts (.json or .jsonl)")
    parser.add_argument("--val_rollouts_path", type=str, default=None, help="Val rollouts (.json or .jsonl) for ref_grad_mode=grpo")
    parser.add_argument("--val_power_path", type=str, default=None, help="Offline val_power.jsonl for ref_grad_mode=power_sft")
    parser.add_argument("--val_pos_path", type=str, default=None, help="Offline val_pos.jsonl for ref_grad_mode=val_pos_sft")
    parser.add_argument("--output_scores_path", type=str, required=True, help="Output JSONL for per-problem scores")

    # Optional: write selected subset for downstream GRPO training
    parser.add_argument("--problem_set_path", type=str, default=None, help="Original train.jsonl to filter into selected subset")
    parser.add_argument("--selected_output_dir", type=str, default=None, help="Directory to write selected train.jsonl/parquet")
    parser.add_argument("--top_k", type=int, default=None, help="Explicit number of problems to select")
    parser.add_argument("--top_ratio", type=float, default=0.25, help="Selection ratio if --top_k not set (default: 0.25)")

    # Core switches (original GradAlign grpo+grpo+none+center_grads=False as default)
    parser.add_argument("--ref_grad_mode", type=str, default="grpo", choices=["grpo", "power_sft", "val_pos_sft"])
    parser.add_argument("--cand_grad_mode", type=str, default="grpo", choices=["grpo", "power_snis", "pos_sft"])
    parser.add_argument("--learnability_gate", type=str, default="none", choices=["none", "filter_silent", "var_weight"])
    parser.add_argument(
        "--center_grads",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="Mean-center candidate and val gradients before cosine similarity (True/False, default: False)",
    )

    # Power / SNIS / Pos-SFT hyperparameters
    parser.add_argument("--snis_alpha", type=float, default=None, help="SNIS alpha for power_snis (e.g. 1.5, 2.0, 4.0; overrides --power_alpha)")
    parser.add_argument("--power_alpha", type=float, default=2.0, help="Fallback alpha for power_snis / softmax pos_sft (default: 2.0)")
    parser.add_argument("--pos_sft_weighting", type=str, default="uniform", choices=["uniform", "softmax"])

    # Compute & projection options
    parser.add_argument("--mini_batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--proj_dim", type=int, default=None, help="Optional random projection dim (None = full grad)")
    parser.add_argument("--proj_seed", type=int, default=42)
    parser.add_argument("--param_name_filter", type=str, default=None, help="Optional substring filter on parameter names (e.g. 'lora' or 'layers.27')")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.ref_grad_mode == "power_sft" and not args.val_power_path:
        raise ValueError("--val_power_path is required when --ref_grad_mode power_sft")
    if args.ref_grad_mode == "val_pos_sft" and not (args.val_pos_path or args.val_power_path):
        raise ValueError("--val_pos_path is required when --ref_grad_mode val_pos_sft")
    if args.ref_grad_mode == "grpo" and not args.val_rollouts_path:
        raise ValueError("--val_rollouts_path is required when --ref_grad_mode grpo")

    effective_alpha = args.snis_alpha if args.snis_alpha is not None else args.power_alpha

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

    projector = GradientProjector(
        proj_dim=args.proj_dim,
        proj_seed=args.proj_seed,
        param_name_filter=args.param_name_filter,
    )

    # 1. Build validation samples & compute g_val
    if args.ref_grad_mode == "power_sft":
        val_src = args.val_power_path
    elif args.ref_grad_mode == "val_pos_sft":
        val_src = args.val_pos_path or args.val_power_path
    else:
        val_src = args.val_rollouts_path
    val_raw = load_records(val_src)
    print(f"[Ref={args.ref_grad_mode}] Loaded {len(val_raw)} validation trajectories from {val_src}")

    if args.ref_grad_mode == "grpo":
        by_group = defaultdict(list)
        for idx, item in enumerate(val_raw):
            by_group[int(item["group_id"])].append((idx, extract_reward(item)))
        val_advs = [0.0] * len(val_raw)
        for gid, pairs in by_group.items():
            advs = compute_grpo_advantages_group([r for _, r in pairs], norm_by_std=False)
            for (idx, _), a in zip(pairs, advs.tolist()):
                val_advs[idx] = a
    else:
        val_advs = [1.0] * len(val_raw)

    val_samples = [
        build_tokenized_sample(
            tokenizer=tokenizer,
            prompt=item["prompt"],
            response=item["response"],
            max_length=args.max_length,
            reward=extract_reward(item),
            group_id=int(item.get("group_id", i)),
            advantage=val_advs[i],
        )
        for i, item in enumerate(val_raw)
    ]

    ref_res = compute_ref_gradient(
        model=model,
        samples=val_samples,
        ref_grad_mode=args.ref_grad_mode,
        mini_batch_size=args.mini_batch_size,
        pad_token_id=tokenizer.pad_token_id,
        projector=projector,
        normalize=True,
    )
    if not ref_res.valid:
        raise RuntimeError("Validation reference gradient g_val is invalid / zero norm!")
    print(f"[Ref={args.ref_grad_mode}] g_val computed: loss={ref_res.loss:.4f}, norm={ref_res.grad_norm:.4f}")

    # 2. Load candidate rollouts grouped by group_id
    cand_raw = load_records(args.cand_rollouts_path)
    cand_groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for item in cand_raw:
        cand_groups[int(item["group_id"])].append(item)

    print(
        f"[Cand={args.cand_grad_mode}, alpha={effective_alpha}, center_grads={args.center_grads}] "
        f"Scoring {len(cand_groups)} candidate problems..."
    )
    raw_records: List[Dict[str, Any]] = []
    cand_grad_map: Dict[int, Any] = {}
    ess_values: List[float] = []

    for gid in tqdm(sorted(cand_groups.keys()), desc=f"Scoring ({args.ref_grad_mode}+{args.cand_grad_mode})"):
        items = cand_groups[gid]
        group_samples = [
            build_tokenized_sample(
                tokenizer=tokenizer,
                prompt=it["prompt"],
                response=it["response"],
                max_length=args.max_length,
                reward=extract_reward(it),
                group_id=gid,
            )
            for it in items
        ]

        cand_res = compute_candidate_gradient(
            model=model,
            group_samples=group_samples,
            cand_grad_mode=args.cand_grad_mode,
            power_alpha=effective_alpha,
            pos_sft_weighting=args.pos_sft_weighting,
            mini_batch_size=args.mini_batch_size,
            pad_token_id=tokenizer.pad_token_id,
            projector=projector,
            normalize=True,
        )

        if cand_res.ess is not None:
            ess_values.append(cand_res.ess)

        if args.center_grads:
            cand_grad_map[gid] = cand_res.grad if cand_res.valid else None
            sim = None  # populated after pool-wide mean-centering below
        else:
            if not cand_res.valid:
                sim = 0.0 if args.cand_grad_mode == "grpo" else None
            else:
                sim = compute_cosine_similarity(cand_res.grad, ref_res.grad, already_normalized=True)

        raw_records.append(
            {
                "group_id": gid,
                "similarity": sim,
                "valid": bool(cand_res.valid) if args.cand_grad_mode != "grpo" else True,
                "pass_rate": cand_res.pass_rate,
                "num_samples": cand_res.num_samples,
                "num_positive": cand_res.num_positive,
                "loss": cand_res.loss,
                "grad_norm": cand_res.grad_norm,
                "ess": cand_res.ess,
                "data_source": items[0].get("data_source", ""),
            }
        )

    if args.center_grads:
        centered_sims = score_candidates_from_grads(cand_grad_map, ref_res.grad, center_grads=True)
        for rec in raw_records:
            gid = rec["group_id"]
            c_sim = centered_sims.get(gid)
            if c_sim is None:
                rec["similarity"] = 0.0 if args.cand_grad_mode == "grpo" else None
            else:
                rec["similarity"] = c_sim

    if args.cand_grad_mode == "power_snis" and ess_values:
        ess_stats = summarize_ess(ess_values)
        print(
            f"[SNIS ESS | alpha={effective_alpha}] "
            f"mean_ESS={ess_stats['mean_ess']:.3f}, "
            f"median_ESS={ess_stats['median_ess']:.3f}, "
            f"min_ESS={ess_stats['min_ess']:.3f}"
        )

    # 3. Apply learnability gate & write scores
    gated_records = apply_learnability_gate(raw_records, gate=args.learnability_gate)
    out_dir = os.path.dirname(os.path.abspath(args.output_scores_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_scores_path, "w", encoding="utf-8") as f:
        for rec in gated_records:
            out_rec = dict(rec)
            if out_rec["score"] is not None and not math.isfinite(out_rec["score"]):
                out_rec["score"] = None
            f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
    print(f"Saved {len(gated_records)} gated scores to {args.output_scores_path}")

    # 4. Optional Top-K selection output for downstream GRPO training
    if args.selected_output_dir and args.problem_set_path:
        selected = select_top_k(
            raw_records,
            top_k=args.top_k,
            top_ratio=args.top_ratio,
            gate=args.learnability_gate,
        )
        selected_ids = {int(r["group_id"]) for r in selected}
        os.makedirs(args.selected_output_dir, exist_ok=True)
        out_jsonl = os.path.join(args.selected_output_dir, "train.jsonl")
        selected_objs: List[Dict[str, Any]] = []
        with open(args.problem_set_path, "r", encoding="utf-8") as f_in, open(out_jsonl, "w", encoding="utf-8") as f_out:
            for line in f_in:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                idx = int(obj["extra_info"]["index"])
                if idx in selected_ids:
                    selected_objs.append(obj)
                    f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        try:
            import datasets as hfds

            if selected_objs:
                hfds.Dataset.from_list(selected_objs).to_parquet(out_jsonl.replace(".jsonl", ".parquet"))
        except ImportError:
            pass
        print(f"Selected {len(selected_objs)} problems -> {out_jsonl}")


if __name__ == "__main__":
    main()
