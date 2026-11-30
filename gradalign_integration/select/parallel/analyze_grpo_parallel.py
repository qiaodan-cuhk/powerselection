#!/usr/bin/env python3
"""Drop-in replacement for GradAlign/select/parallel/analyze_grpo_parallel.py.

Adds CLI switches:
  --ref_grad_mode      {grpo, power_sft}            (default: grpo)
  --cand_grad_mode     {grpo, power_snis, pos_sft}  (default: grpo)
  --val_power_path     PATH                         (required when ref_grad_mode=power_sft)
  --power_alpha        FLOAT                        (default: 4.0)
  --pos_sft_weighting  {uniform, softmax}           (default: uniform)

When --ref_grad_mode=power_sft, skips loading validation rollouts/shards and directly
tokenizes & shards val_power.jsonl across ranks.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from accelerate import Accelerator

from grpo_grad_analyze_parallel import GRPOGradientAnalyzerParallel
from grpo_loss import compute_grpo_advantages
from grpo_utils import create_response_mask


def load_already_processed_groups(output_path: str, accelerator: Accelerator) -> set:
    processed_groups = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    res = json.loads(line.strip())
                    if "group_id" in res:
                        processed_groups.add(res["group_id"])
                except json.JSONDecodeError:
                    continue
    return processed_groups


def load_ground_truth_mapping(problem_set_path: str) -> Dict[int, Any]:
    gt_map: Dict[int, Any] = {}
    with open(problem_set_path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line.strip())
            gt_map[entry["extra_info"]["index"]] = entry["reward_model"]["ground_truth"]
    return gt_map


def load_dataset_responses(
    responses_dir: str,
    ground_truth_map: Optional[Dict[int, Any]] = None,
    max_num_samples: Optional[int] = None,
) -> Tuple[List[Any], List[str], List[int], List[str], List[bool]]:
    responses_file = os.path.join(responses_dir, "responses_sorted.json")
    with open(responses_file, "r", encoding="utf-8") as f:
        responses_data = json.load(f)

    prompts, responses, group_indices, expected_answers, passed_flags = [], [], [], [], []
    iterable = responses_data if max_num_samples is None else responses_data[:max_num_samples]
    for item in iterable:
        gid = item["group_id"]
        if ground_truth_map and gid not in ground_truth_map:
            continue
        prompts.append(item["prompt"])
        responses.append(item["response"])
        group_indices.append(gid)
        expected_answers.append(ground_truth_map[gid] if ground_truth_map else item.get("expected_answer", ""))
        passed_value = item.get("passed")
        if passed_value is None:
            passed_value = item.get("is_correct", False)
        passed_flags.append(bool(passed_value))
    return prompts, responses, group_indices, expected_answers, passed_flags


def load_and_shard_val_power(
    val_power_path: str,
    tokenizer,
    max_length: int,
    world_size: int,
    rank: int,
) -> List[Dict[str, Any]]:
    """Load offline val_power.jsonl, tokenize with strict prompt masking, and shard across ranks."""
    records: List[Dict[str, Any]] = []
    with open(val_power_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                records.append(json.loads(s))

    shard: List[Dict[str, Any]] = []
    for idx, item in enumerate(records):
        if (idx % world_size) != rank:
            continue
        prompt = item["prompt"]
        response = item["response"]
        full_text = prompt + response
        enc = tokenizer(full_text, return_tensors="pt", padding=False, truncation=True, max_length=max_length)
        rmask = create_response_mask(tokenizer, prompt, full_text)
        if rmask.shape[1] > enc["input_ids"].shape[1] - 1:
            rmask = rmask[:, : enc["input_ids"].shape[1] - 1]
        shard.append(
            {
                "input_ids": enc["input_ids"].squeeze(0).to(dtype=torch.long),
                "attention_mask": enc["attention_mask"].squeeze(0).to(dtype=torch.long),
                "response_mask": rmask.squeeze(0).to(dtype=torch.long),
                "group_id": int(item.get("group_id", idx)),
                "global_index": idx,
                "reward": float(item.get("reward", 1.0)),
                "advantages": torch.tensor(1.0, dtype=torch.float32),
            }
        )
    return shard


def load_shard(responses_dir: str, rank: int) -> List[Dict[str, Any]]:
    npz_path = os.path.join(responses_dir, "data", f"data_{rank}.npz")
    pt_path = os.path.join(responses_dir, "data", f"data_{rank}.pt")
    if os.path.exists(npz_path):
        arrs = np.load(npz_path, allow_pickle=True)
        n = len(arrs["group_id"])
        return [
            {
                "input_ids": torch.from_numpy(arrs["input_ids"][i]).to(dtype=torch.long),
                "attention_mask": torch.from_numpy(arrs["attention_mask"][i]).to(dtype=torch.long),
                "response_mask": torch.from_numpy(arrs["response_mask"][i]).to(dtype=torch.long),
                "group_id": int(arrs["group_id"][i]),
                "global_index": int(arrs["global_index"][i]),
            }
            for i in range(n)
        ]
    if os.path.exists(pt_path):
        return torch.load(pt_path, map_location="cpu")
    raise FileNotFoundError(f"Prepared shard not found: {npz_path} or {pt_path}")


def main():
    parser = argparse.ArgumentParser(description="GRPO / Power-GradAlign Parallel Gradient Analysis")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_responses_dir", type=str, required=True)
    parser.add_argument("--val_responses_dir", type=str, default=None)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--problem_set_path", type=str, required=True)
    parser.add_argument("--kl_loss_coef", type=float, default=0.001)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--mini_batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--mixed_precision", type=str, default="bf16")
    parser.add_argument("--fsdp_auto_wrap_policy", type=str, default="transformer_auto_wrap_policy")
    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=True)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--distribute_val_data", action="store_true")
    parser.add_argument("--max_num_samples", type=int, default=None)
    parser.add_argument("--norm_before_accumlation", action="store_true", default=False)
    parser.add_argument("--use_optimizer", action="store_true", default=False)
    parser.add_argument("--optimizer_state_path", type=str, default=None)
    parser.add_argument("--mode", default="sim", type=str)

    # New Power-GradAlign switches
    parser.add_argument("--ref_grad_mode", type=str, default="grpo", choices=["grpo", "power_sft", "val_pos_sft"])
    parser.add_argument("--cand_grad_mode", type=str, default="grpo", choices=["grpo", "power_snis", "pos_sft"])
    parser.add_argument("--val_power_path", type=str, default=None, help="Path to offline val_power.jsonl")
    parser.add_argument("--val_pos_path", type=str, default=None, help="Path to offline val_pos.jsonl (for val_pos_sft)")
    parser.add_argument("--snis_alpha", type=float, default=None, help="SNIS alpha for power_snis (overrides --power_alpha)")
    parser.add_argument("--power_alpha", type=float, default=2.0)
    parser.add_argument("--pos_sft_weighting", type=str, default="uniform", choices=["uniform", "softmax"])
    parser.add_argument("--center_grads", type=lambda x: str(x).lower() in {"true", "1", "yes"}, nargs="?", const=True, default=False)

    args = parser.parse_args()

    if args.ref_grad_mode == "power_sft" and not args.val_power_path:
        parser.error("--val_power_path is required when --ref_grad_mode power_sft")
    if args.ref_grad_mode == "val_pos_sft" and not (args.val_pos_path or args.val_power_path):
        parser.error("--val_pos_path is required when --ref_grad_mode val_pos_sft")
    if args.ref_grad_mode == "grpo" and not args.val_responses_dir:
        parser.error("--val_responses_dir is required when --ref_grad_mode grpo")

    effective_alpha = args.snis_alpha if args.snis_alpha is not None else args.power_alpha

    analyzer = GRPOGradientAnalyzerParallel(
        model_path=args.model_path,
        kl_loss_coef=args.kl_loss_coef,
        clip_ratio=args.clip_ratio,
        norm_adv_by_std=False,
        max_length=args.max_length,
        mini_batch_size=args.mini_batch_size,
        mixed_precision=args.mixed_precision,
        fsdp_auto_wrap_policy=args.fsdp_auto_wrap_policy,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        cpu_offload=args.cpu_offload,
        distribute_val_data=args.distribute_val_data,
        use_optimizer=args.use_optimizer,
        optimizer_state_path=args.optimizer_state_path,
        mode=args.mode,
        ref_grad_mode=args.ref_grad_mode,
        cand_grad_mode=args.cand_grad_mode,
        power_alpha=effective_alpha,
        pos_sft_weighting=args.pos_sft_weighting,
        center_grads=args.center_grads,
    )
    accelerator = analyzer.accelerator
    if accelerator.is_main_process:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    accelerator.wait_for_everyone()

    processed_groups = load_already_processed_groups(args.output_path, accelerator)
    gt_map = load_ground_truth_mapping(args.problem_set_path)

    _, _, train_gids_full, _, train_passed_full = load_dataset_responses(
        args.train_responses_dir, gt_map, max_num_samples=args.max_num_samples
    )
    train_rewards_full = [1.0 if flag else 0.0 for flag in train_passed_full]

    rank = accelerator.process_index
    world_size = accelerator.num_processes

    train_data = load_shard(args.train_responses_dir, rank)
    if args.max_num_samples is not None:
        train_data = train_data[: args.max_num_samples // world_size]

    train_advantages_full = compute_grpo_advantages(
        torch.tensor(train_rewards_full, dtype=torch.float32),
        np.array(train_gids_full),
        False,
        1e-6,
    ).detach()

    for entry in train_data:
        gi = entry["global_index"]
        entry["advantages"] = train_advantages_full[gi]
        entry["reward"] = float(train_rewards_full[gi])

    # Load validation data according to --ref_grad_mode
    if args.ref_grad_mode in {"power_sft", "val_pos_sft"}:
        val_jsonl_path = args.val_power_path if args.ref_grad_mode == "power_sft" else (args.val_pos_path or args.val_power_path)
        val_data = load_and_shard_val_power(
            val_jsonl_path, analyzer.tokenizer, args.max_length, world_size, rank
        )
    else:
        _, _, val_gids_full, _, val_passed_full = load_dataset_responses(
            args.val_responses_dir, max_num_samples=args.max_num_samples
        )
        val_rewards_full = [1.0 if flag else 0.0 for flag in val_passed_full]
        val_advantages_full = compute_grpo_advantages(
            torch.tensor(val_rewards_full, dtype=torch.float32),
            np.array(val_gids_full),
            False,
            1e-6,
        ).detach()
        val_data = load_shard(args.val_responses_dir, rank)
        if args.max_num_samples is not None:
            val_data = val_data[: args.max_num_samples // world_size]
        for entry in val_data:
            gi = entry["global_index"]
            entry["advantages"] = val_advantages_full[gi]
            entry["reward"] = float(val_rewards_full[gi])

    analyzer.analyze_gradients(
        train_data, val_data, args.output_path, processed_groups, args.norm_before_accumlation
    )
    analyzer.cleanup()


if __name__ == "__main__":
    main()
