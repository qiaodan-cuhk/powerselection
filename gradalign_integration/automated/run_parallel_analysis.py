#!/usr/bin/env python3
"""Drop-in replacement for GradAlign/automated/run_parallel_analysis.py.

Forwards Power-GradAlign switches (--ref_grad_mode, --cand_grad_mode,
--val_power_path, --power_alpha, --pos_sft_weighting) to launch_parallel_analysis.py.
"""

import argparse
import os
import subprocess
import sys

from config import get_dataset_dir, get_model_path, get_response_dir


def part_dir_exists(parts_root: str, part_index: int) -> bool:
    return os.path.isdir(os.path.join(parts_root, f"part_{part_index}"))


def main():
    parser = argparse.ArgumentParser(description="Run parallel Power-GradAlign analysis across parts.")
    parser.add_argument("--size", required=True, type=int)
    parser.add_argument("--idx", required=True, type=int)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--resp_dataset", required=True, type=str)
    parser.add_argument("--parts_root", default=None, type=str)
    parser.add_argument("--problem_dataset", required=True, type=str)
    parser.add_argument("--val_dataset", required=True, type=str)
    parser.add_argument("--val_responses_dir", default=None, type=str)
    parser.add_argument("--num_gpus", default=8, type=int)
    parser.add_argument("--mini_batch_size", default=2, type=int)
    parser.add_argument("--mixed_precision", default="bf16", type=str)
    parser.add_argument("--max_length", default=4096, type=int)
    parser.add_argument("--cpu_offload", action="store_true", default=True)
    parser.add_argument("--max_num_samples", default=10240000, type=int)
    parser.add_argument("--start_k", default=0, type=int)
    parser.add_argument("--max_k", default=None, type=int)
    parser.add_argument("--model_path", default=None, type=str)
    parser.add_argument("--use_optimizer", action="store_true", default=False)
    parser.add_argument("--optimizer_state_path", default=None, type=str)
    parser.add_argument("--mode", default="sim", type=str)

    # New Power-GradAlign switches
    parser.add_argument("--ref_grad_mode", default="grpo", choices=["grpo", "power_sft", "val_pos_sft"])
    parser.add_argument("--cand_grad_mode", default="grpo", choices=["grpo", "power_snis", "pos_sft"])
    parser.add_argument("--val_power_path", default=None, type=str)
    parser.add_argument("--val_pos_path", default=None, type=str)
    parser.add_argument("--snis_alpha", default=None, type=float)
    parser.add_argument("--power_alpha", default=2.0, type=float)
    parser.add_argument("--pos_sft_weighting", default="uniform", choices=["uniform", "softmax"])
    parser.add_argument("--center_grads", type=lambda x: str(x).lower() in {"true", "1", "yes"}, nargs="?", const=True, default=False)

    args = parser.parse_args()

    parts_root = args.parts_root or (get_response_dir(args.resp_dataset, args.model) + "_split")
    problem_set = os.path.join(get_dataset_dir(args.problem_dataset, args.model), "train.jsonl")
    val_responses_dir = args.val_responses_dir or get_response_dir(args.val_dataset, args.model)

    if not os.path.isfile(problem_set):
        raise SystemExit(f"Problem set not found: {problem_set}")
    if not os.path.isdir(parts_root):
        raise SystemExit(f"Parts root not found: {parts_root}")
    if args.ref_grad_mode == "grpo" and not os.path.isdir(val_responses_dir):
        raise SystemExit(f"Validation responses dir not found: {val_responses_dir}")
    if args.ref_grad_mode == "power_sft" and (not args.val_power_path or not os.path.isfile(args.val_power_path)):
        raise SystemExit(f"val_power_path not found: {args.val_power_path}")
    if args.ref_grad_mode == "val_pos_sft":
        vpos = args.val_pos_path or args.val_power_path
        if not vpos or not os.path.isfile(vpos):
            raise SystemExit(f"val_pos_path not found: {vpos}")

    parallel_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "select", "parallel"))
    launcher = os.path.join(parallel_dir, "launch_parallel_analysis.py")
    model_path = args.model_path or os.environ.get("MODEL_PATH_OVERRIDE", get_model_path(args.model))

    k = args.start_k
    while True:
        if args.max_k is not None and k >= args.max_k:
            break
        part_index = args.size * k + args.idx
        if not part_dir_exists(parts_root, part_index):
            break

        part_dir = os.path.join(parts_root, f"part_{part_index}")
        output_path = os.path.join(part_dir, "similarity_results_cosine_real.jsonl")

        cmd = [
            sys.executable, launcher,
            "--model_path", model_path,
            "--train_responses_dir", part_dir,
            "--output_path", output_path,
            "--problem_set_path", problem_set,
            "--num_gpus", str(args.num_gpus),
            "--mini_batch_size", str(args.mini_batch_size),
            "--mixed_precision", args.mixed_precision,
            "--max_length", str(args.max_length),
            "--mode", args.mode,
            "--ref_grad_mode", args.ref_grad_mode,
            "--cand_grad_mode", args.cand_grad_mode,
            "--power_alpha", str(args.power_alpha),
            "--pos_sft_weighting", args.pos_sft_weighting,
        ]
        if args.ref_grad_mode == "grpo":
            cmd.extend(["--val_responses_dir", val_responses_dir])
        if args.val_power_path is not None:
            cmd.extend(["--val_power_path", args.val_power_path])
        if args.val_pos_path is not None:
            cmd.extend(["--val_pos_path", args.val_pos_path])
        if args.snis_alpha is not None:
            cmd.extend(["--snis_alpha", str(args.snis_alpha)])
        if args.center_grads:
            cmd.extend(["--center_grads", "True"])
        if args.cpu_offload:
            cmd.append("--cpu_offload")
        if args.max_num_samples is not None:
            cmd.extend(["--max_num_samples", str(args.max_num_samples)])
        if args.use_optimizer:
            cmd.append("--use_optimizer")
            cmd.extend(["--optimizer_state_path", args.optimizer_state_path])

        env = os.environ.copy()
        env.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
        env.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "7200")

        print("Executing (cwd=parallel):", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=parallel_dir, env=env)
        k += 1

    print("Done.")


if __name__ == "__main__":
    main()
