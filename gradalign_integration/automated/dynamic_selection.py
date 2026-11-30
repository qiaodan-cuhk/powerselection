#!/usr/bin/env python3
"""Drop-in replacement for GradAlign/automated/dynamic_selection.py.

Exposes the 3 Power-GradAlign switches (with original GradAlign baseline as default):
  --ref_grad_mode      {grpo, power_sft}            (default: grpo)
  --cand_grad_mode     {grpo, power_snis, pos_sft}  (default: grpo)
  --learnability_gate  {none, filter_silent, var_weight} (default: none)
plus:
  --val_power_path     PATH                         (required if ref_grad_mode=power_sft)
  --power_alpha        FLOAT                        (default: 4.0)
  --pos_sft_weighting  {uniform, softmax}           (default: uniform)

Key behaviors:
- When --ref_grad_mode=power_sft, SKIPS online validation rollout (Step 3b) and uses
  the offline val_power.jsonl directly.
- Candidate rollout (Step 3) is unchanged (keeps fast vLLM/Ray batch rollout).
- Downstream GRPO training (Step 5: launch_verl_training.py) is 100% UNTOUCHED.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import List, Tuple

import datasets as hfds  # type: ignore[import-not-found]

from config import get_dataset_dir
from launch_verl_training import build_exp_name


def _load_train_dataset(train_dir: str, train_parquet: str):
    parquet_path = os.path.join(train_dir, train_parquet)
    jsonl_path = os.path.join(train_dir, "train.jsonl")
    if os.path.isfile(parquet_path):
        return hfds.load_dataset("parquet", data_files=parquet_path, split="train")
    if os.path.isfile(jsonl_path):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        return hfds.Dataset.from_list(records)
    raise SystemExit(f"No train parquet or jsonl found in {train_dir}")


def write_jsonl(records: List[dict], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for obj in records:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def chunk_dataset(train_dir: str, exp_root: str, train_parquet: str, chunk_size: int, seed: int) -> Tuple[int, List[str]]:
    ds = _load_train_dataset(train_dir, train_parquet)
    total = len(ds)
    if total == 0:
        raise SystemExit("Empty training dataset; nothing to chunk")
    ds = ds.shuffle(seed=seed)

    num_chunks = max(1, total // chunk_size)
    effective_chunk_size = chunk_size if total >= chunk_size else total
    chunk_dirs: List[str] = []
    for i in range(num_chunks):
        start = i * effective_chunk_size
        end = min(start + effective_chunk_size, total)
        chunk = ds.select(list(range(start, end)))
        chunk_dir = os.path.join(exp_root, f"chunk_{i}")
        os.makedirs(chunk_dir, exist_ok=True)
        chunk.to_parquet(os.path.join(chunk_dir, "train.parquet"))
        write_jsonl(chunk.to_list(), os.path.join(chunk_dir, "train.jsonl"))
        chunk_dirs.append(chunk_dir)
    return num_chunks, chunk_dirs


def _kill_other_pythons() -> None:
    try:
        my_pid = str(os.getpid())
        awk_expr = f"$2~/(python|python3)/ && $1!={my_pid} {{print $1}}"
        shell_cmd = f"ps -eo pid,comm,cmd | awk '{awk_expr}' | xargs -r -n1 -P1 kill -9"
        subprocess.run(["bash", "-lc", shell_cmd], check=False)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="Power-GradAlign Dynamic Selection Orchestrator")
    parser.add_argument("--prefix", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--train_dataset", required=True, type=str)
    parser.add_argument("--val_dataset", required=True, type=str)
    parser.add_argument("--train_dir", default=None, type=str)
    parser.add_argument("--val_dir", default=None, type=str)
    parser.add_argument("--train_parquet", default="train.parquet", type=str)
    parser.add_argument("--chunk_size", required=True, type=int)
    parser.add_argument("--k", required=True, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--mode", choices=["sim", "simacc", "acc", "rand", "accgreedy", "align", "negsim", "norm", "dot"], required=True)
    parser.add_argument("--acc_low", type=float, default=0.2)
    parser.add_argument("--acc_high", type=float, default=0.8)
    parser.add_argument("--epochs_per_select", type=int, default=1)
    parser.add_argument("--num_selections", type=int, required=True)
    parser.add_argument("--train_batch_size", type=int, required=True)
    parser.add_argument("--iters_per_select", type=int, required=True)
    parser.add_argument("--minibatch_size", type=int, default=8)
    parser.add_argument("--n_samples_train", type=int, default=32)
    parser.add_argument("--n_samples_val", type=int, default=128)
    parser.add_argument("--min_problems", type=int, default=1)
    parser.add_argument("--max_problems", type=int, default=40000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--pipeline_parallel_size", type=int, default=1)
    parser.add_argument("--train_infer_batch_size", type=int, default=512)
    parser.add_argument("--val_infer_batch_size", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--use_optimizer", action="store_true", default=False)
    parser.add_argument("--reward_manager", type=str, default=None)
    parser.add_argument("--reward_path", type=str, default=None)
    parser.add_argument("--ckpt_root", type=str, default="")
    parser.add_argument("--merge_backend", type=str, default="megatron")
    parser.add_argument("--verl_val_set", type=str, default="amc_mc_aime_amc_mmlupro")

    # The Power-GradAlign switches (defaults preserve original GradAlign baseline)
    parser.add_argument("--ref_grad_mode", default="grpo", choices=["grpo", "power_sft", "val_pos_sft"])
    parser.add_argument("--cand_grad_mode", default="grpo", choices=["grpo", "power_snis", "pos_sft"])
    parser.add_argument("--learnability_gate", default="none", choices=["none", "filter_silent", "var_weight"])
    parser.add_argument("--center_grads", type=lambda x: str(x).lower() in {"true", "1", "yes"}, nargs="?", const=True, default=False)
    parser.add_argument("--val_power_path", default=None, type=str, help="Offline val_power.jsonl for ref_grad_mode=power_sft")
    parser.add_argument("--val_pos_path", default=None, type=str, help="Offline val_pos.jsonl for ref_grad_mode=val_pos_sft")
    parser.add_argument("--snis_alpha", default=None, type=float, help="SNIS alpha for power_snis (e.g. 1.5, 2.0, 4.0)")
    parser.add_argument("--power_alpha", default=2.0, type=float)
    parser.add_argument("--pos_sft_weighting", default="uniform", choices=["uniform", "softmax"])

    args = parser.parse_args()
    if args.ref_grad_mode == "power_sft" and not args.val_power_path:
        parser.error("--val_power_path is required when --ref_grad_mode power_sft")
    if args.ref_grad_mode == "val_pos_sft" and not (args.val_pos_path or args.val_power_path):
        parser.error("--val_pos_path is required when --ref_grad_mode val_pos_sft")

    assert (args.k * args.train_batch_size * args.iters_per_select) % args.chunk_size == 0
    train_epochs = (args.k * args.train_batch_size * args.iters_per_select) // args.chunk_size

    train_dir = args.train_dir or get_dataset_dir(args.train_dataset, args.model)
    val_dir = args.val_dir or get_dataset_dir(args.val_dataset, args.model)
    exp_name = build_exp_name(args.prefix, args.model, args.train_dataset, train_dir, val_dir)
    exp_ckpt_root = os.path.join(args.ckpt_root, exp_name)
    chunks_root = os.path.join(exp_ckpt_root, "chunks")
    os.makedirs(chunks_root, exist_ok=True)

    existing_chunks = sorted(
        [d for d in os.listdir(chunks_root) if d.startswith("chunk_") and os.path.isdir(os.path.join(chunks_root, d))],
        key=lambda name: int(name.split("_")[-1]),
    )
    if existing_chunks:
        num_chunks = len(existing_chunks)
        chunk_dirs = [os.path.join(chunks_root, d) for d in existing_chunks]
    else:
        num_chunks, chunk_dirs = chunk_dataset(train_dir, chunks_root, args.train_parquet, args.chunk_size, args.seed)

    select_n = args.chunk_size // args.k

    for i in range(args.num_selections):
        _kill_other_pythons()
        chunk_idx = i % num_chunks
        chunk_dir = os.path.join(chunks_root, f"chunk_{chunk_idx}")
        prompts_file = os.path.join(chunk_dir, "train.jsonl")
        gstep = i * args.iters_per_select
        step_root = os.path.join(exp_ckpt_root, f"global_step_{gstep}")
        train_parts_root = os.path.join(step_root, "train_split")
        val_dir_override = os.path.join(step_root, "val_responses")
        os.makedirs(os.path.join(train_parts_root, "part_0"), exist_ok=True)
        os.makedirs(val_dir_override, exist_ok=True)

        merged_model_path = None
        if i > 0:
            merged_target = os.path.join(step_root, "merged")
            os.makedirs(merged_target, exist_ok=True)
            merge_cmd = [
                sys.executable, os.path.join(os.path.dirname(__file__), "merge_model.py"),
                "--experiment_name", exp_name,
                "--step", str(gstep),
                "--output_model_name", exp_name,
                "--backend", args.merge_backend,
                "--ckpt_root", args.ckpt_root,
                "--dest_root", os.path.join(args.ckpt_root, "merged_models"),
                "--target_dir", merged_target,
            ]
            subprocess.run(merge_cmd, check=True)
            merged_model_path = merged_target

        # Candidate rollout (unchanged fast batch rollout)
        infer_cmd = [
            sys.executable, os.path.join(os.path.dirname(__file__), "run_inference_local.py"),
            "--model", args.model,
            "--resp_dataset", args.train_dataset,
            "--prompts_file", prompts_file,
            "--output_part", "0",
            "--parts_root", train_parts_root,
            *(["--model_path", merged_model_path] if merged_model_path else []),
            "--n_samples", str(args.n_samples_train),
            "--min_problems", str(args.min_problems),
            "--max_problems", str(args.max_problems),
            "--temperature", str(args.temperature),
            "--max_tokens", str(args.max_tokens),
            "--tensor_parallel_size", str(args.tensor_parallel_size),
            "--pipeline_parallel_size", str(args.pipeline_parallel_size),
            "--batch_size", str(args.train_infer_batch_size),
            "--max_model_len", str(args.max_model_len),
            "--concurrency", str(args.concurrency),
        ]
        if args.reward_manager:
            infer_cmd.append("--use_model_judge")
        subprocess.run(infer_cmd, check=True)

        # Validation rollout: SKIPPED when --ref_grad_mode power_sft!
        if args.mode in ["sim", "simacc", "negsim", "dot"] and args.ref_grad_mode == "grpo":
            val_prompts_file = os.path.join(val_dir, "train.jsonl")
            infer_val_cmd = [
                sys.executable, os.path.join(os.path.dirname(__file__), "run_inference_local.py"),
                "--model", args.model,
                "--resp_dataset", args.val_dataset,
                "--prompts_file", val_prompts_file,
                "--output_part", "0",
                "--output_dir", val_dir_override,
                *(["--model_path", merged_model_path] if merged_model_path else []),
                "--n_samples", str(args.n_samples_val),
                "--min_problems", str(args.min_problems),
                "--max_problems", str(args.max_problems),
                "--temperature", str(args.temperature),
                "--max_tokens", str(args.max_tokens),
                "--tensor_parallel_size", str(args.tensor_parallel_size),
                "--pipeline_parallel_size", str(args.pipeline_parallel_size),
                "--batch_size", str(args.val_infer_batch_size),
                "--max_model_len", str(args.max_model_len),
                "--concurrency", str(args.concurrency),
            ]
            if args.reward_manager:
                infer_val_cmd.append("--use_model_judge")
            _kill_other_pythons()
            time.sleep(5)
            subprocess.run(infer_val_cmd, check=True)

        # Gradient alignment analysis with new switches
        _kill_other_pythons()
        time.sleep(5)
        if args.mode in {"sim", "simacc", "align", "negsim", "norm", "dot"}:
            ana_cmd = [
                sys.executable, os.path.join(os.path.dirname(__file__), "run_parallel_analysis.py"),
                "--size", "1",
                "--idx", "0",
                "--model", args.model,
                "--resp_dataset", args.train_dataset,
                "--problem_dataset", args.train_dataset,
                "--val_dataset", args.val_dataset,
                "--parts_root", train_parts_root,
                "--val_responses_dir", val_dir_override,
                "--num_gpus", "8",
                "--mini_batch_size", str(args.minibatch_size),
                "--mixed_precision", "bf16",
                "--max_length", str(args.max_model_len),
                "--ref_grad_mode", args.ref_grad_mode,
                "--cand_grad_mode", args.cand_grad_mode,
                "--power_alpha", str(args.power_alpha),
                "--pos_sft_weighting", args.pos_sft_weighting,
            ]
            if args.val_power_path:
                ana_cmd.extend(["--val_power_path", args.val_power_path])
            if args.val_pos_path:
                ana_cmd.extend(["--val_pos_path", args.val_pos_path])
            if args.snis_alpha is not None:
                ana_cmd.extend(["--snis_alpha", str(args.snis_alpha)])
            if args.center_grads:
                ana_cmd.extend(["--center_grads", "True"])
            if merged_model_path:
                ana_cmd.extend(["--model_path", merged_model_path])
            if args.mode in {"norm", "dot"}:
                ana_cmd.extend(["--mode", args.mode])
            subprocess.run(ana_cmd, check=True)

        _kill_other_pythons()
        time.sleep(5)

        # Aggregate
        if args.mode in {"sim", "simacc", "acc", "accgreedy", "align", "negsim", "norm", "dot"}:
            agg_cmd = [
                sys.executable, os.path.join(os.path.dirname(__file__), "aggregate.py"),
                "--model_name", args.model,
                "--dataset", args.train_dataset,
                "--parts_root", train_parts_root,
            ]
            subprocess.run(agg_cmd, check=True)

        # Select top-N with --learnability_gate
        iter_out = os.path.join(exp_ckpt_root, "selected", f"iter_{i}_{args.mode}_{select_n}")
        os.makedirs(iter_out, exist_ok=True)
        select_mode = "sim" if args.mode in {"dot", "norm"} else args.mode
        sel_cmd = [
            sys.executable, os.path.join(os.path.dirname(__file__), "select_data.py"),
            "--mode", select_mode,
            "--dataset", args.train_dataset,
            "--model", args.model,
            "--n", str(select_n),
            "--output_dir", iter_out,
            "--learnability_gate", args.learnability_gate,
        ]
        if args.mode in {"sim", "simacc", "acc", "accgreedy", "align", "negsim", "norm", "dot"}:
            sel_cmd.extend(["--parts_root", train_parts_root])
        if args.mode == "acc":
            sel_cmd.extend(["--acc_low", str(args.acc_low), "--acc_high", str(args.acc_high)])
        subprocess.run(sel_cmd, check=True)

        # Downstream VERL GRPO training loop: 100% UNTOUCHED
        _kill_other_pythons()
        time.sleep(5)
        train_cmd = [
            sys.executable, os.path.join(os.path.dirname(__file__), "launch_verl_training.py"),
            "--prefix", args.prefix,
            "--model", args.model,
            "--train_dataset", args.train_dataset,
            "--val_dataset", args.verl_val_set,
            "--train_dir", iter_out,
            "--total_epochs", f"{(i + 1) * train_epochs}",
            "--exp_name", exp_name,
            "--train_batch_size", str(args.train_batch_size),
            "--max_response_length", str(args.max_tokens),
        ]
        if args.reward_manager:
            train_cmd.extend(["--reward_manager", args.reward_manager])
        if args.reward_path:
            train_cmd.extend(["--reward_path", args.reward_path])
        subprocess.run(train_cmd, check=True)


if __name__ == "__main__":
    main()
