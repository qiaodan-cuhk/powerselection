#!/usr/bin/env python3
"""Drop-in replacement for GradAlign/select/parallel/launch_parallel_analysis.py.

Forwards --ref_grad_mode, --cand_grad_mode, --val_power_path, --power_alpha,
and --pos_sft_weighting to analyze_grpo_parallel.py, and skips prepare.py on
val_responses_dir when --ref_grad_mode power_sft.
"""

import argparse
import os
import subprocess
import sys


def create_accelerate_config(num_gpus: int = 8, mixed_precision: str = "bf16") -> str:
    return f"""compute_environment: LOCAL_MACHINE
debug: false
distributed_type: FSDP
downcast_bf16: 'no'
enable_cpu_affinity: false
fsdp_config:
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_backward_prefetch: BACKWARD_PRE
  fsdp_cpu_ram_efficient_loading: true
  fsdp_forward_prefetch: false
  fsdp_offload_params: false
  fsdp_sharding_strategy: FULL_SHARD
  fsdp_state_dict_type: SHARDED_STATE_DICT
  fsdp_sync_module_states: true
  fsdp_use_orig_params: true
machine_rank: 0
main_training_function: main
{f"mixed_precision: {mixed_precision}" if mixed_precision != "None" else ""}
num_machines: 1
num_processes: {num_gpus}
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
"""


def main():
    parser = argparse.ArgumentParser(description="Launch Parallel Power-GradAlign Analysis")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--train_responses_dir", type=str, required=True)
    parser.add_argument("--val_responses_dir", type=str, default=None)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--kl_loss_coef", type=float, default=0.001)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--mini_batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--mixed_precision", type=str, default="bf16")
    parser.add_argument("--fsdp_auto_wrap_policy", type=str, default="transformer_auto_wrap_policy")
    parser.add_argument("--use_gradient_checkpointing", action="store_true", default=False)
    parser.add_argument("--cpu_offload", action="store_true")
    parser.add_argument("--distribute_val_data", action="store_true")
    parser.add_argument("--config_file", type=str, default=None)
    parser.add_argument("--max_num_samples", type=int, default=None)
    parser.add_argument("--problem_set_path", type=str, required=True)
    parser.add_argument("--norm_before_accumlation", action="store_true", default=False)
    parser.add_argument("--use_optimizer", action="store_true", default=False)
    parser.add_argument("--optimizer_state_path", type=str, default=None)
    parser.add_argument("--mode", default="sim", type=str)

    # New Power-GradAlign switches
    parser.add_argument("--ref_grad_mode", type=str, default="grpo", choices=["grpo", "power_sft", "val_pos_sft"])
    parser.add_argument("--cand_grad_mode", type=str, default="grpo", choices=["grpo", "power_snis", "pos_sft"])
    parser.add_argument("--val_power_path", type=str, default=None)
    parser.add_argument("--val_pos_path", type=str, default=None)
    parser.add_argument("--snis_alpha", type=float, default=None)
    parser.add_argument("--power_alpha", type=float, default=2.0)
    parser.add_argument("--pos_sft_weighting", type=str, default="uniform", choices=["uniform", "softmax"])
    parser.add_argument("--center_grads", type=lambda x: str(x).lower() in {"true", "1", "yes"}, nargs="?", const=True, default=False)

    args = parser.parse_args()

    def _shards_exist(responses_dir: str, world_size: int) -> bool:
        data_dir = os.path.join(responses_dir, "data")
        return all(os.path.exists(os.path.join(data_dir, f"data_{r}.npz")) for r in range(world_size))

    def _run_prepare(responses_dir: str):
        prepare_path = os.path.join(os.path.dirname(__file__), "prepare.py")
        cmd = [
            sys.executable, prepare_path,
            "--responses_dir", responses_dir,
            "--model_path", args.model_path,
            "--world_size", str(args.num_gpus),
            "--max_length", str(args.max_length),
            "--num_workers", "128",
        ]
        subprocess.run(cmd, check=True)

    if not _shards_exist(args.train_responses_dir, args.num_gpus):
        _run_prepare(args.train_responses_dir)

    if args.ref_grad_mode == "grpo":
        assert args.val_responses_dir is not None, "--val_responses_dir required for ref_grad_mode=grpo"
        if not _shards_exist(args.val_responses_dir, args.num_gpus):
            _run_prepare(args.val_responses_dir)

    if args.config_file is None:
        config_file = "accelerate_config.yaml"
        with open(config_file, "w", encoding="utf-8") as f:
            f.write(create_accelerate_config(args.num_gpus, args.mixed_precision))
    else:
        config_file = args.config_file

    launch_cmd = [
        "accelerate", "launch",
        "--config_file", config_file,
        "analyze_grpo_parallel.py",
        "--model_path", args.model_path,
        "--train_responses_dir", args.train_responses_dir,
        "--output_path", args.output_path,
        "--kl_loss_coef", str(args.kl_loss_coef),
        "--clip_ratio", str(args.clip_ratio),
        "--mini_batch_size", str(args.mini_batch_size),
        "--max_length", str(args.max_length),
        "--mixed_precision", args.mixed_precision,
        "--fsdp_auto_wrap_policy", args.fsdp_auto_wrap_policy,
        "--problem_set_path", args.problem_set_path,
        "--mode", args.mode,
        "--ref_grad_mode", args.ref_grad_mode,
        "--cand_grad_mode", args.cand_grad_mode,
        "--power_alpha", str(args.power_alpha),
        "--pos_sft_weighting", args.pos_sft_weighting,
    ]
    if args.val_responses_dir is not None:
        launch_cmd.extend(["--val_responses_dir", args.val_responses_dir])
    if args.val_power_path is not None:
        launch_cmd.extend(["--val_power_path", args.val_power_path])
    if args.val_pos_path is not None:
        launch_cmd.extend(["--val_pos_path", args.val_pos_path])
    if args.snis_alpha is not None:
        launch_cmd.extend(["--snis_alpha", str(args.snis_alpha)])
    if args.center_grads:
        launch_cmd.extend(["--center_grads", "True"])
    if args.max_num_samples is not None:
        launch_cmd.extend(["--max_num_samples", str(args.max_num_samples)])
    if args.norm_before_accumlation:
        launch_cmd.append("--norm_before_accumlation")
    if args.use_gradient_checkpointing:
        launch_cmd.append("--use_gradient_checkpointing")
    if args.cpu_offload:
        launch_cmd.append("--cpu_offload")
    if args.distribute_val_data:
        launch_cmd.append("--distribute_val_data")
    if args.use_optimizer:
        launch_cmd.append("--use_optimizer")
    if args.optimizer_state_path is not None:
        launch_cmd.extend(["--optimizer_state_path", args.optimizer_state_path])

    try:
        subprocess.run(launch_cmd, check=True)
    finally:
        if args.config_file is None and os.path.exists(config_file):
            os.remove(config_file)


if __name__ == "__main__":
    main()
