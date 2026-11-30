#!/usr/bin/env python3
"""Module 1: Offline Power Sampling trajectory generation for the validation set.

Reads GradAlign's validation set (VERL-style JSONL or Parquet, e.g., Countdown val),
runs standard MCMC / block Metropolis-Hastings Power Sampling (default alpha=4.0)
adapted from reasoning-with-sampling to generate M trajectories y* per problem,
verifies each trajectory with GradAlign's verifier, and writes ``val_power.jsonl``.

Each output line contains:
  - group_id
  - sample_id
  - data_source
  - prompt          (formatted prompt string)
  - response        (y*)
  - ground_truth
  - reward          (1.0 or 0.0 from GradAlign verifier)
  - avg_logprob     (length-normalized base-model avg log-prob of response tokens)
  - acceptance_ratio

IMPORTANT: Run this ONLY ONCE offline on the small validation set, NEVER on the
tens-of-thousands candidate training pool.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Allow running directly as `python scripts/gen_val_power.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.loss_and_grads import format_prompt_text
from core.power_sampling import AutoregressiveSampler, mcmc_power_samp
from core.scoring import str2bool
from core.verifiers import verify_response


def load_validation_problems(val_path: str, max_problems: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load GradAlign validation problems from JSONL or Parquet."""
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation file not found: {val_path}")

    raw_records: List[Dict[str, Any]] = []
    if val_path.endswith(".parquet"):
        import datasets as hfds

        ds = hfds.load_dataset("parquet", data_files=val_path, split="train")
        raw_records = ds.to_list()
    else:
        with open(val_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    raw_records.append(json.loads(s))

    if max_problems is not None:
        raw_records = raw_records[:max_problems]

    problems: List[Dict[str, Any]] = []
    for idx, entry in enumerate(raw_records):
        prompt = entry.get("prompt", entry.get("problem", entry.get("question", "")))
        extra_info = entry.get("extra_info") or {}
        reward_model = entry.get("reward_model") or {}
        group_id = extra_info.get("index", entry.get("group_id", idx))
        ground_truth = reward_model.get("ground_truth", entry.get("ground_truth", entry.get("answer", "")))
        data_source = entry.get("data_source", extra_info.get("data_source", ""))
        problems.append(
            {
                "group_id": int(group_id),
                "prompt": prompt,
                "ground_truth": ground_truth,
                "data_source": str(data_source),
                "extra_info": extra_info,
            }
        )
    return problems


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline MCMC Power Sampling on GradAlign validation set -> val_power.jsonl"
    )
    parser.add_argument("--model_path", type=str, required=True, help="HF model path / name")
    parser.add_argument("--val_path", type=str, required=True, help="Validation set path (.jsonl or .parquet)")
    parser.add_argument("--output_path", type=str, default="val_power.jsonl", help="Output JSONL path")
    parser.add_argument(
        "--unfiltered_output_path",
        type=str,
        default=None,
        help="Optional path to also save ALL trajectories before --filter_correct filtering",
    )
    parser.add_argument("--alpha", type=float, default=4.0, help="Power exponent alpha (default: 4.0)")
    parser.add_argument("--proposal_temp", type=float, default=None, help="Proposal temperature (default: 1/alpha)")
    parser.add_argument("--num_samples", "-M", type=int, default=1, help="Number of trajectories M per val problem (default: 1; e.g. 1 or 4)")
    parser.add_argument("--mcmc_steps", type=int, default=10, help="MH resampling steps per block (default: 10)")
    parser.add_argument("--block_num", type=int, default=16, help="Number of progressive blocks (default: 16)")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Max new tokens per trajectory")
    parser.add_argument("--max_problems", type=int, default=None, help="Optional cap on validation problems")
    parser.add_argument(
        "--filter_correct",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="Keep only trajectories with reward == 1 (True/False, default: True; pass --filter_correct False for verifier-free pure Power Sampling)",
    )
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    problems = load_validation_problems(args.val_path, max_problems=args.max_problems)
    if len(problems) > 2000:
        print(
            f"[WARNING] Validation set has {len(problems)} problems. "
            "Power Sampling MCMC is intended for a small validation set, not large training pools!"
        )

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    print(f"Loading model from {args.model_path} (dtype={args.dtype}, device={args.device})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

    sampler = AutoregressiveSampler(model=model, tokenizer=tokenizer, device=args.device)

    out_dir = os.path.dirname(os.path.abspath(args.output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if args.unfiltered_output_path:
        unfilt_dir = os.path.dirname(os.path.abspath(args.unfiltered_output_path))
        if unfilt_dir:
            os.makedirs(unfilt_dir, exist_ok=True)

    total_generated = 0
    total_correct = 0
    total_written = 0

    f_out = open(args.output_path, "w", encoding="utf-8")
    f_unfilt = open(args.unfiltered_output_path, "w", encoding="utf-8") if args.unfiltered_output_path else None

    try:
        for prob in tqdm(problems, desc=f"Power Sampling (alpha={args.alpha}, M={args.num_samples})"):
            formatted_prompt = format_prompt_text(prob["prompt"], tokenizer)
            context_ids = tokenizer.encode(formatted_prompt, add_special_tokens=True)

            for m_idx in range(args.num_samples):
                res = mcmc_power_samp(
                    sampler=sampler,
                    context=context_ids,
                    alpha=args.alpha,
                    mcmc_steps=args.mcmc_steps,
                    max_new_tokens=args.max_new_tokens,
                    block_num=args.block_num,
                    proposal_temp=args.proposal_temp,
                )

                reward = verify_response(
                    response=res.response_text,
                    ground_truth=prob["ground_truth"],
                    data_source=prob["data_source"],
                    prompt=formatted_prompt,
                    extra_info=prob["extra_info"],
                )

                record = {
                    "group_id": prob["group_id"],
                    "sample_id": m_idx,
                    "data_source": prob["data_source"],
                    "prompt": formatted_prompt,
                    "response": res.response_text,
                    "ground_truth": prob["ground_truth"],
                    "reward": float(reward),
                    "avg_logprob": float(res.avg_logprob),
                    "sum_logprob": float(res.sum_logprob),
                    "response_len": len(res.response_token_ids),
                    "acceptance_ratio": float(res.acceptance_ratio),
                    "alpha": float(args.alpha),
                }

                total_generated += 1
                if reward >= 0.5:
                    total_correct += 1

                if f_unfilt is not None:
                    f_unfilt.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f_unfilt.flush()

                if (not args.filter_correct) or (reward >= 0.5):
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f_out.flush()
                    total_written += 1
    finally:
        f_out.close()
        if f_unfilt is not None:
            f_unfilt.close()

    pass_rate = (total_correct / total_generated) if total_generated > 0 else 0.0
    print(
        f"\nDone! Generated {total_generated} trajectories across {len(problems)} val problems "
        f"(correct={total_correct}, pass_rate={pass_rate:.3f})."
    )
    print(f"Wrote {total_written} trajectories to {args.output_path} (filter_correct={args.filter_correct}).")


if __name__ == "__main__":
    main()
