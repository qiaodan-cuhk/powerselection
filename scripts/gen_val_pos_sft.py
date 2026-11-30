#!/usr/bin/env python3
"""V2 Killer Baseline (改动 1): Offline Rejection Sampling for Validation Set (Val-Pos-SFT).

Runs standard autoregressive sampling (temperature=1.0, N=16 or 32) on each validation
problem, verifies every trajectory with GradAlign's verifier, keeps ONLY ``reward == 1``
trajectories, and writes ``val_pos.jsonl`` (same schema as ``val_power.jsonl``).

Also computes and logs validation coverage: the fraction of validation problems for which
standard rejection sampling found at least 1 correct trajectory.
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
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.loss_and_grads import format_prompt_text
from core.verifiers import verify_response
from scripts.gen_val_power import load_validation_problems


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def compute_response_avg_logprob(
    model,
    prompt_ids: torch.Tensor,
    full_ids: torch.Tensor,
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
) -> tuple[float, float, int]:
    """Compute base-model length-normalized avg log-prob over response tokens only."""
    prompt_len = int(prompt_ids.shape[0])
    resp_ids = full_ids[prompt_len:]
    # Trim trailing pad tokens
    if pad_token_id is not None and pad_token_id != eos_token_id:
        non_pad = (resp_ids != pad_token_id).nonzero(as_tuple=False)
        if non_pad.numel() > 0:
            last_idx = int(non_pad[-1].item()) + 1
            resp_ids = resp_ids[:last_idx]
            full_ids = full_ids[: prompt_len + last_idx]
    if resp_ids.numel() == 0:
        return float("-inf"), 0.0, 0

    inp = full_ids.unsqueeze(0)
    logits = model(input_ids=inp).logits[0, prompt_len - 1 : -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    token_lps = torch.gather(log_probs, dim=-1, index=resp_ids.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(token_lps.sum().item())
    length = int(resp_ids.numel())
    return sum_lp / float(length), sum_lp, length


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline Rejection Sampling (Val-Pos-SFT killer baseline) -> val_pos.jsonl"
    )
    parser.add_argument("--model_path", type=str, required=True, help="HF model path (Base or Instruct)")
    parser.add_argument("--val_path", type=str, required=True, help="Validation set path (.jsonl or .parquet)")
    parser.add_argument("--output_path", type=str, default="val_pos.jsonl", help="Output JSONL path")
    parser.add_argument("--summary_path", type=str, default=None, help="Optional JSON summary path (coverage stats)")
    parser.add_argument("--num_samples", "-N", type=int, default=16, help="Samples per validation problem (default: 16; e.g. 16 or 32)")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0)")
    parser.add_argument("--max_new_tokens", type=int, default=1024, help="Max new tokens per trajectory")
    parser.add_argument("--gen_batch_size", type=int, default=16, help="Max return sequences per generate() call")
    parser.add_argument(
        "--max_correct_per_problem",
        type=int,
        default=None,
        help="Optional cap on kept correct trajectories per problem (default: None = keep all correct)",
    )
    parser.add_argument("--max_problems", type=int, default=None, help="Optional cap on validation problems")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    problems = load_validation_problems(args.val_path, max_problems=args.max_problems)
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

    print(f"Loading model from {args.model_path} (dtype={args.dtype}, device={args.device})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.dtype],
        trust_remote_code=True,
    ).to(args.device)
    model.eval()

    out_dir = os.path.dirname(os.path.abspath(args.output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    total_problems = len(problems)
    covered_problems = 0
    total_generated = 0
    total_correct = 0
    total_written = 0
    per_problem_correct: Dict[int, int] = {}

    with open(args.output_path, "w", encoding="utf-8") as f_out:
        for prob in tqdm(problems, desc=f"Val-Pos-SFT Rejection Sampling (N={args.num_samples}, T={args.temperature})"):
            formatted_prompt = format_prompt_text(prob["prompt"], tokenizer)
            enc = tokenizer(formatted_prompt, return_tensors="pt").to(args.device)
            prompt_ids = enc["input_ids"][0]
            prompt_len = int(prompt_ids.shape[0])

            kept_for_prob = 0
            correct_for_prob = 0
            remaining = args.num_samples
            sample_idx = 0

            while remaining > 0:
                cur_n = min(remaining, args.gen_batch_size)
                with torch.no_grad():
                    sequences = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        num_return_sequences=cur_n,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=pad_id,
                    )

                for b in range(cur_n):
                    full_ids = sequences[b]
                    resp_ids = full_ids[prompt_len:]
                    resp_text = tokenizer.decode(resp_ids, skip_special_tokens=True)
                    reward = verify_response(
                        response=resp_text,
                        ground_truth=prob["ground_truth"],
                        data_source=prob["data_source"],
                        prompt=formatted_prompt,
                        extra_info=prob["extra_info"],
                    )
                    total_generated += 1

                    if reward >= 0.5:
                        total_correct += 1
                        correct_for_prob += 1
                        if args.max_correct_per_problem is None or kept_for_prob < args.max_correct_per_problem:
                            avg_lp, sum_lp, resp_len = compute_response_avg_logprob(
                                model, prompt_ids, full_ids, tokenizer.eos_token_id, pad_id
                            )
                            record = {
                                "group_id": prob["group_id"],
                                "sample_id": sample_idx,
                                "data_source": prob["data_source"],
                                "prompt": formatted_prompt,
                                "response": resp_text,
                                "ground_truth": prob["ground_truth"],
                                "reward": float(reward),
                                "avg_logprob": float(avg_lp),
                                "sum_logprob": float(sum_lp),
                                "response_len": resp_len,
                                "temperature": float(args.temperature),
                            }
                            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                            f_out.flush()
                            kept_for_prob += 1
                            total_written += 1
                    sample_idx += 1
                remaining -= cur_n

            per_problem_correct[prob["group_id"]] = correct_for_prob
            if correct_for_prob > 0:
                covered_problems += 1

    coverage = (covered_problems / total_problems) if total_problems > 0 else 0.0
    pass_rate = (total_correct / total_generated) if total_generated > 0 else 0.0

    summary = {
        "total_problems": total_problems,
        "covered_problems": covered_problems,
        "coverage_rate": coverage,
        "num_samples_per_problem": args.num_samples,
        "temperature": args.temperature,
        "total_generated": total_generated,
        "total_correct": total_correct,
        "overall_pass_rate": pass_rate,
        "total_written": total_written,
        "output_path": args.output_path,
    }

    summary_path = args.summary_path or args.output_path.replace(".jsonl", "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2)

    print(
        f"\n[Val-Pos-SFT] Coverage: {covered_problems}/{total_problems} ({coverage * 100:.1f}%) "
        f"| Overall pass rate: {total_correct}/{total_generated} ({pass_rate * 100:.1f}%) "
        f"| Written: {total_written} -> {args.output_path}"
    )
    print(f"[Val-Pos-SFT] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
