"""Drop-in replacement for GradAlign/select/parallel/grpo_grad_analyze_parallel.py.

Preserves original GradAlign (ref_grad_mode='grpo', cand_grad_mode='grpo') as default
baseline and adds:
  - ref_grad_mode:  {'grpo', 'power_sft'}
  - cand_grad_mode: {'grpo', 'power_snis', 'pos_sft'}
  - power_alpha:    float (default 4.0)
  - pos_sft_weighting: {'uniform', 'softmax'}
"""

from collections import defaultdict
from copy import deepcopy
import json
import logging
import math
import os
from time import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs, FullyShardedDataParallelPlugin
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.optim import Adam
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo_loss import (
    compute_grpo_advantages,
    compute_kl_loss,
    compute_log_probs,
    compute_policy_loss,
    compute_seq_avg_log_probs,
    compute_sft_loss,
    compute_snis_weights,
    compute_weighted_sft_loss,
)
from grpo_utils import collate_batch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_to_full_state(raw_state: Dict[str, Any], optimizer) -> Dict[str, Any]:
    step = raw_state["step"]
    prefix = "optimizer.state."
    state: Dict[str, Dict[str, Any]] = {}
    bias_sqrt = (1 - 0.999 ** step) ** 0.5
    eps = 1e-8

    mx = 1e-8
    for key, value in raw_state.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        remainder = key[len(prefix) :]
        parts = remainder.split(".", 1)
        param_type = parts[0]
        if param_type == "fp32_param":
            continue
        if param_type == "exp_avg_sq":
            value = value.sqrt() / bias_sqrt + eps
            mx = max(mx, value.max())
    mult = max(1, 50 / mx)
    for key, value in raw_state.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        remainder = key[len(prefix) :]
        parts = remainder.split(".", 1)
        param_type = parts[0]
        if param_type == "fp32_param":
            continue
        if param_type == "exp_avg_sq":
            value = (value.sqrt() / bias_sqrt + eps) * mult
        param_name = remainder[len(param_type) + 1 :]
        if param_name != "lm_head.weight":
            param_name = "model." + param_name
        if param_name not in state:
            state[param_name] = {"step": torch.tensor(1.0, dtype=value.dtype, device=value.device)}
        state[param_name][param_type] = value.clone()

    param_groups = deepcopy(optimizer.param_groups)
    param_groups[0]["params"] = list(state.keys())
    return {"state": state, "param_groups": param_groups}


class GRPOGradientAnalyzerParallel:
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str = None,
        learning_rate: float = 1e-6,
        kl_loss_coef: float = 0.001,
        clip_ratio: float = 0.2,
        norm_adv_by_std: bool = True,
        max_length: int = 8192,
        n_samples_per_prompt: int = 5,
        ppo_epochs: int = 4,
        mini_batch_size: int = 32,
        epsilon: float = 1e-6,
        fsdp_auto_wrap_policy: str = "transformer_auto_wrap_policy",
        mixed_precision: str = "bf16",
        use_gradient_checkpointing: bool = True,
        cpu_offload: bool = False,
        distribute_val_data: bool = False,
        use_optimizer: bool = False,
        optimizer_state_path: Optional[str] = None,
        optimizer_epsilon: float = 1e-8,
        mode: str = "sim",
        # New Power-GradAlign switches (defaults preserve original GradAlign baseline)
        ref_grad_mode: str = "grpo",
        cand_grad_mode: str = "grpo",
        power_alpha: float = 2.0,
        pos_sft_weighting: str = "uniform",
        center_grads: bool = False,
    ):
        if ref_grad_mode not in {"grpo", "power_sft", "val_pos_sft"}:
            raise ValueError(f"Unsupported ref_grad_mode: {ref_grad_mode}")
        if cand_grad_mode not in {"grpo", "power_snis", "pos_sft"}:
            raise ValueError(f"Unsupported cand_grad_mode: {cand_grad_mode}")
        if pos_sft_weighting not in {"uniform", "softmax"}:
            raise ValueError(f"Unsupported pos_sft_weighting: {pos_sft_weighting}")

        self.learning_rate = learning_rate
        self.kl_loss_coef = kl_loss_coef
        self.clip_ratio = clip_ratio
        self.norm_adv_by_std = norm_adv_by_std
        self.max_length = max_length
        self.n_samples_per_prompt = n_samples_per_prompt
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size
        self.epsilon = epsilon
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path or model_path
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.cpu_offload = cpu_offload
        self.distribute_val_data = distribute_val_data
        self.use_optimizer = use_optimizer
        self.optimizer_state_path = optimizer_state_path
        self.optimizer_epsilon = optimizer_epsilon
        self.mode = mode
        self.ref_grad_mode = ref_grad_mode
        self.cand_grad_mode = cand_grad_mode
        self.power_alpha = float(power_alpha)
        self.pos_sft_weighting = pos_sft_weighting
        self.center_grads = bool(center_grads)

        if self.use_optimizer and self.optimizer_state_path is None:
            raise ValueError("optimizer_state_path must be provided when use_optimizer is True")

        fsdp_plugin = FullyShardedDataParallelPlugin(cpu_offload=cpu_offload)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        self.accelerator = Accelerator(
            mixed_precision=(mixed_precision if mixed_precision != "None" else None),
            fsdp_plugin=fsdp_plugin,
            kwargs_handlers=[ddp_kwargs],
        )

        if self.accelerator.is_main_process:
            logger.info(
                f"Initializing GRPOGradientAnalyzerParallel "
                f"(ref_grad_mode={ref_grad_mode}, cand_grad_mode={cand_grad_mode}, "
                f"power_alpha={power_alpha}, pos_sft_weighting={pos_sft_weighting})"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_path, torch_dtype=torch.bfloat16)
        self.model.train()
        self.model = self.accelerator.prepare(self.model)

        if self.use_optimizer:
            self._setup_optimizer()

        if self.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

    def _setup_optimizer(self) -> None:
        self.optimizer = Adam(self.model.parameters(), lr=self.learning_rate)
        if self.accelerator.is_main_process:
            full_state = torch.load(self.optimizer_state_path, map_location="cpu")
            full_state = load_to_full_state(full_state, self.optimizer)
        else:
            full_state = {}
        sharded_state = FSDP.scatter_full_optim_state_dict(full_state, self.model, optim=self.optimizer)
        self.optimizer.load_state_dict(sharded_state)

        param_to_name = {param: name for name, param in self.model.named_parameters()}
        self.exp_avg_sg_map = {}
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                name = param_to_name[p]
                v = self.optimizer.state[p].get("exp_avg_sq")
                if v is not None:
                    self.exp_avg_sg_map[name] = v.clone().detach()
        del full_state, sharded_state, param_to_name, self.optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _gather_global_weights(
        self,
        local_samples: List[Dict[str, torch.Tensor]],
        alpha: float,
    ) -> Tuple[List[float], float]:
        """Pass 1 (no_grad): compute length-normalized avg log-prob l_bar_ij for all
        trajectories across all ranks and return (local slice of global SNIS weights w_ij, ESS).
        """
        local_pairs: List[Tuple[int, float]] = []
        with torch.no_grad():
            for i in range(0, len(local_samples), self.mini_batch_size):
                mb = local_samples[i : i + self.mini_batch_size]
                padded = collate_batch(mb, self.tokenizer.pad_token_id)
                input_ids = padded["input_ids"].to(self.accelerator.device)
                attention_mask = padded["attention_mask"].to(self.accelerator.device)
                response_mask = padded["response_mask"].to(self.accelerator.device)

                lp = compute_log_probs(self.model, input_ids, attention_mask, response_mask)[..., 1:]
                rmask = response_mask[..., 1:]
                seq_avg = compute_seq_avg_log_probs(lp, rmask).cpu().tolist()
                for item, val in zip(mb, seq_avg):
                    local_pairs.append((int(item["global_index"]), float(val)))

        if self.accelerator.num_processes > 1 and dist.is_initialized():
            gathered: List[List[Tuple[int, float]]] = [None] * self.accelerator.num_processes
            dist.all_gather_object(gathered, local_pairs)
            all_pairs = [p for sub in gathered for p in sub]
        else:
            all_pairs = local_pairs

        if not all_pairs:
            return [], 0.0

        all_gidx = [p[0] for p in all_pairs]
        all_lps = torch.tensor([p[1] for p in all_pairs], dtype=torch.float32)
        all_weights_t = compute_snis_weights(all_lps, alpha=alpha)
        ess = float((1.0 / torch.sum(all_weights_t * all_weights_t).clamp(min=1e-12)).item())
        all_weights = all_weights_t.tolist()
        weight_by_gidx = {gidx: w for gidx, w in zip(all_gidx, all_weights)}
        return [weight_by_gidx[int(item["global_index"])] for item in local_samples], ess

    def compute_loss_and_gradients_distributed(
        self,
        batch_data: List[Dict[str, torch.Tensor]],
        scale_with_optimizer: bool = False,
        perform_norm: bool = True,
        loss_mode: str = "grpo",
        sample_weights: Optional[List[float]] = None,
    ) -> Tuple[float, Dict[str, torch.Tensor], Optional[float]]:
        """Compute distributed loss & gradients under ``grpo``, ``power_sft``, or ``weighted_sft``.

        All loss modes share the EXACT same gradient-descent sign convention (-grad log pi)
        and reuse the exact same FSDP gradient extraction + L2 normalization.
        """
        self.model.zero_grad()
        total_loss = 0.0
        num_batches = 0

        # Ensure all ranks know max number of mini-batches to avoid FSDP collective mismatch
        local_n = len(batch_data)
        local_steps = math.ceil(local_n / self.mini_batch_size) if local_n > 0 else 0
        if self.accelerator.num_processes > 1 and dist.is_initialized():
            max_steps_t = torch.tensor(local_steps, device=self.accelerator.device)
            dist.all_reduce(max_steps_t, op=dist.ReduceOp.MAX)
            max_steps = int(max_steps_t.item())
        else:
            max_steps = local_steps

        for step_idx in range(max_steps):
            start = step_idx * self.mini_batch_size
            if start < local_n:
                mini_batch = batch_data[start : start + self.mini_batch_size]
                mb_weights = (
                    sample_weights[start : start + self.mini_batch_size]
                    if sample_weights is not None
                    else None
                )
                is_dummy = False
            else:
                # Zero-weight dummy pass on last valid sample so FSDP backward stays synchronized
                mini_batch = batch_data[:1]
                mb_weights = [0.0]
                is_dummy = True

            padded_batch = collate_batch(mini_batch, self.tokenizer.pad_token_id)
            input_ids = padded_batch["input_ids"].to(self.accelerator.device)
            attention_mask = padded_batch["attention_mask"].to(self.accelerator.device)
            response_mask = padded_batch["response_mask"].to(self.accelerator.device)

            new_log_probs = compute_log_probs(self.model, input_ids, attention_mask, response_mask)[..., 1:]
            response_mask = response_mask[..., 1:]

            if loss_mode == "grpo":
                advantages = padded_batch["advantages"].to(self.accelerator.device)
                old_log_probs = new_log_probs.detach()
                advantages_expanded = advantages.unsqueeze(-1).expand_as(response_mask)
                loss = compute_policy_loss(
                    old_log_probs, new_log_probs, advantages_expanded, response_mask, self.clip_ratio, self.accelerator
                )
                batch_loss = (loss * 0.0) if is_dummy else (loss * 8)
            elif loss_mode == "power_sft":
                loss = compute_sft_loss(new_log_probs, response_mask, length_normalize=True)
                batch_loss = (loss * 0.0) if is_dummy else (loss * len(mini_batch))
            elif loss_mode == "weighted_sft":
                assert mb_weights is not None
                w_tensor = torch.tensor(mb_weights, dtype=torch.float32, device=self.accelerator.device)
                loss = compute_weighted_sft_loss(new_log_probs, response_mask, w_tensor)
                batch_loss = (loss * 0.0) if is_dummy else loss
            else:
                raise ValueError(f"Unsupported loss_mode: {loss_mode}")

            if not is_dummy:
                total_loss += float(batch_loss.item())
                num_batches += 1

            self.accelerator.backward(batch_loss)

        avg_loss = (total_loss / num_batches) if num_batches > 0 else 0.0
        avg_loss_tensor = self.accelerator.reduce(torch.tensor(avg_loss, device=self.accelerator.device), reduction="sum")
        total_batches_tensor = self.accelerator.reduce(torch.tensor(num_batches, device=self.accelerator.device), reduction="sum")
        global_avg_loss = (avg_loss_tensor / total_batches_tensor).item() if total_batches_tensor > 0 else 0.0

        gradients: Dict[str, torch.Tensor] = {}
        norm_sq = torch.tensor(0.0, device=self.accelerator.device, dtype=torch.float32)
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_tensor = param.grad.clone().detach().to(torch.float32)
                if scale_with_optimizer:
                    grad_tensor = grad_tensor / self.exp_avg_sg_map[name]
                gradients[name] = grad_tensor
                if perform_norm:
                    norm_sq += torch.sum(grad_tensor ** 2)

        if perform_norm:
            norm_sq = self.accelerator.reduce(norm_sq, reduction="sum")
            norm_sq = norm_sq ** 0.5 + 1e-5
            for name in gradients:
                gradients[name] = gradients[name] / norm_sq

        return global_avg_loss, gradients, (norm_sq.item() if perform_norm else None)

    def compute_cosine_similarity_distributed(
        self, grad1: Dict[str, torch.Tensor], grad2: Dict[str, torch.Tensor]
    ) -> Tuple[float, Dict[str, float]]:
        device = self.accelerator.device
        dot_product = torch.tensor(0.0, device=device, dtype=torch.float32)
        local_module_dot: Dict[str, torch.Tensor] = {}

        for name in grad1.keys():
            assert name in grad2
            g1 = grad1[name].to(device).flatten()
            g2 = grad2[name].to(device).flatten()
            dp = torch.sum(g1 * g2)
            dot_product += dp
            module_name = name.rsplit(".", 1)[0] if "." in name else name
            local_module_dot[module_name] = local_module_dot.get(module_name, 0) + dp

        dot_product = self.accelerator.reduce(dot_product, reduction="sum")
        module_names = sorted({p.rsplit(".", 1)[0] if "." in p else p for p, _ in self.model.named_parameters()})
        distribution: Dict[str, float] = {}
        for module_name in module_names:
            local_val = local_module_dot.get(module_name, torch.tensor(0.0, device=device, dtype=torch.float32))
            global_val = self.accelerator.reduce(local_val, reduction="sum")
            if self.accelerator.is_main_process:
                distribution[module_name] = float(global_val.item())
        return dot_product.item(), distribution

    def save_result_incrementally(
        self,
        group_id: int,
        similarity: Optional[float],
        loss: float,
        output_path: str,
        distribution: Optional[Dict[str, float]] = None,
        valid: bool = True,
    ):
        if not self.accelerator.is_main_process:
            return
        sorted_top = []
        if distribution:
            norm_dist: Dict[str, float] = {}
            for k, v in distribution.items():
                nk = k.replace("_fsdp_wrapped_module.", "")
                norm_dist[nk] = norm_dist.get(nk, 0.0) + float(v)
            sorted_top = sorted(norm_dist.items(), key=lambda x: abs(x[1]), reverse=True)[:5]

        result = {
            "group_id": group_id,
            "h_sorted": sorted_top,
            "similarity": similarity,
            "valid": valid,
            "loss": loss,
            "timestamp": time(),
        }
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
            f.flush()

    def analyze_gradients(
        self,
        train_data: List[Dict],
        val_data: List[Dict],
        output_path: str = None,
        processed_groups: set = None,
        norm_before_accumlation: bool = False,
    ) -> Dict[int, Optional[float]]:
        if processed_groups is None:
            processed_groups = set()

        # Step 1: Compute validation reference gradient g_val
        if self.mode != "norm":
            ref_loss_mode = "power_sft" if self.ref_grad_mode in {"power_sft", "val_pos_sft"} else "grpo"
            if norm_before_accumlation and self.mode != "dot" and ref_loss_mode == "grpo":
                val_gradients: Dict[str, torch.Tensor] = {}
                data_map = defaultdict(list)
                for item in val_data:
                    data_map[item["group_id"]].append(item)
                for group_id, group_data in data_map.items():
                    _, grad, _ = self.compute_loss_and_gradients_distributed(
                        group_data, scale_with_optimizer=self.use_optimizer, loss_mode="grpo"
                    )
                    for name, param in grad.items():
                        val_gradients[name] = (
                            param.clone().detach() if name not in val_gradients else val_gradients[name] + param
                        )
                sq_sum = sum(torch.sum(p ** 2) for p in val_gradients.values())
                sq_sum = self.accelerator.reduce(sq_sum, reduction="sum") ** 0.5 + 1e-5
                for name in val_gradients:
                    val_gradients[name] = val_gradients[name] / sq_sum
            else:
                _, val_gradients, _ = self.compute_loss_and_gradients_distributed(
                    val_data,
                    scale_with_optimizer=self.use_optimizer,
                    perform_norm=True,
                    loss_mode=ref_loss_mode,
                )

        # Step 2: Group candidate training data by group_id
        train_groups = defaultdict(list)
        for item in train_data:
            train_groups[item["group_id"]].append(item)

        all_group_items = [(gid, data) for gid, data in train_groups.items() if gid not in processed_groups]
        progress_bar = (
            tqdm(all_group_items, desc=f"Analyzing ({self.ref_grad_mode}+{self.cand_grad_mode})")
            if self.accelerator.is_main_process and all_group_items
            else all_group_items
        )

        all_similarities: Dict[int, Optional[float]] = {}
        ess_values: List[float] = []
        # When center_grads=True, cache CPU-offloaded normalized shard gradients to compute g_bar
        cached_group_grads: Dict[int, Dict[str, torch.Tensor]] = {}
        cached_group_meta: Dict[int, Tuple[float, bool, Optional[float]]] = {}

        for group_id, group_data in progress_bar:
            valid = True
            distribution: Dict[str, float] = {}
            group_ess: Optional[float] = None
            group_gradients: Optional[Dict[str, torch.Tensor]] = None

            if self.cand_grad_mode == "grpo":
                zero_adv = all(abs(x["advantages"].item()) < 1e-6 for x in group_data)
                if self.accelerator.num_processes > 1 and dist.is_initialized():
                    z_t = torch.tensor(1 if zero_adv else 0, device=self.accelerator.device)
                    dist.all_reduce(z_t, op=dist.ReduceOp.MIN)
                    zero_adv = bool(z_t.item() == 1)
                if zero_adv:
                    group_loss, similarity = 0.0, 0.0
                else:
                    group_loss, group_gradients, norm_sq = self.compute_loss_and_gradients_distributed(
                        group_data, perform_norm=(self.mode != "dot"), loss_mode="grpo"
                    )
                    if not self.center_grads:
                        similarity, distribution = (
                            self.compute_cosine_similarity_distributed(val_gradients, group_gradients)
                            if self.mode != "norm"
                            else (norm_sq, {})
                        )

            elif self.cand_grad_mode == "power_snis":
                local_weights, group_ess = self._gather_global_weights(group_data, alpha=self.power_alpha)
                ess_values.append(group_ess)
                group_loss, group_gradients, norm_sq = self.compute_loss_and_gradients_distributed(
                    group_data,
                    perform_norm=(self.mode != "dot"),
                    loss_mode="weighted_sft",
                    sample_weights=local_weights,
                )
                if not self.center_grads:
                    similarity, distribution = (
                        self.compute_cosine_similarity_distributed(val_gradients, group_gradients)
                        if self.mode != "norm"
                        else (norm_sq, {})
                    )

            else:  # pos_sft
                pos_data = [x for x in group_data if float(x.get("reward", 0.0)) >= 0.5]
                total_pos_t = torch.tensor(len(pos_data), device=self.accelerator.device)
                if self.accelerator.num_processes > 1 and dist.is_initialized():
                    dist.all_reduce(total_pos_t, op=dist.ReduceOp.SUM)
                total_pos = int(total_pos_t.item())

                if total_pos == 0:
                    # All wrong -> mark invalid so score is -inf during selection
                    valid = False
                    group_loss = 0.0
                    similarity = None
                else:
                    if self.pos_sft_weighting == "softmax":
                        local_weights, group_ess = self._gather_global_weights(pos_data, alpha=self.power_alpha)
                    else:
                        local_weights = [1.0 / float(total_pos)] * len(pos_data)

                    # Provide fallback dummy sample if this rank has 0 positive items
                    effective_data = pos_data if pos_data else group_data[:1]
                    effective_weights = local_weights if pos_data else [0.0]
                    group_loss, group_gradients, norm_sq = self.compute_loss_and_gradients_distributed(
                        effective_data,
                        perform_norm=(self.mode != "dot"),
                        loss_mode="weighted_sft",
                        sample_weights=effective_weights,
                    )
                    if not self.center_grads:
                        similarity, distribution = (
                            self.compute_cosine_similarity_distributed(val_gradients, group_gradients)
                            if self.mode != "norm"
                            else (norm_sq, {})
                        )

            if self.center_grads and self.mode != "norm":
                if valid and group_gradients is not None:
                    cached_group_grads[group_id] = {k: v.cpu() for k, v in group_gradients.items()}
                cached_group_meta[group_id] = (group_loss, valid, group_ess)
            else:
                if self.accelerator.is_main_process:
                    all_similarities[group_id] = similarity
                    if output_path:
                        self.save_result_incrementally(
                            group_id, similarity, group_loss, output_path, distribution, valid=valid
                        )

            self.accelerator.wait_for_everyone()

        # Post-pass mean-centering if --center_grads True
        if self.center_grads and self.mode != "norm" and cached_group_grads:
            n_valid = float(len(cached_group_grads))
            param_names = list(val_gradients.keys())
            g_bar = {
                k: sum((g[k] for g in cached_group_grads.values()), torch.zeros_like(val_gradients[k], device="cpu"))
                / n_valid
                for k in param_names
            }
            val_centered = {k: val_gradients[k].cpu() - g_bar[k] for k in param_names}
            val_norm_sq = sum(torch.sum(v * v) for v in val_centered.values()).to(self.accelerator.device)
            val_norm = (self.accelerator.reduce(val_norm_sq, reduction="sum") ** 0.5).clamp(min=1e-12)
            val_centered_unit = {k: (v.to(self.accelerator.device) / val_norm) for k, v in val_centered.items()}

            for group_id, (group_loss, valid, _ess) in cached_group_meta.items():
                if not valid or group_id not in cached_group_grads:
                    sim = 0.0 if self.cand_grad_mode == "grpo" else None
                else:
                    g_c = {k: cached_group_grads[group_id][k] - g_bar[k] for k in param_names}
                    g_norm_sq = sum(torch.sum(v * v) for v in g_c.values()).to(self.accelerator.device)
                    g_norm = (self.accelerator.reduce(g_norm_sq, reduction="sum") ** 0.5).clamp(min=1e-12)
                    g_c_unit = {k: (v.to(self.accelerator.device) / g_norm) for k, v in g_c.items()}
                    sim, _ = self.compute_cosine_similarity_distributed(val_centered_unit, g_c_unit)
                if self.accelerator.is_main_process:
                    all_similarities[group_id] = sim
                    if output_path:
                        self.save_result_incrementally(group_id, sim, group_loss, output_path, {}, valid=valid)

        if self.accelerator.is_main_process and self.cand_grad_mode == "power_snis" and ess_values:
            arr = np.asarray(ess_values, dtype=np.float64)
            print(
                f"[SNIS ESS | alpha={self.power_alpha}] "
                f"mean_ESS={np.mean(arr):.3f}, median_ESS={np.median(arr):.3f}, min_ESS={np.min(arr):.3f}"
            )

        self.accelerator.wait_for_everyone()
        return all_similarities if self.accelerator.is_main_process else {}

    def print_memory_stats(self):
        if self.accelerator.is_main_process and torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024 ** 3)
            res = torch.cuda.memory_reserved() / (1024 ** 3)
            print(f"GPU Memory: allocated={alloc:.2f}GB, reserved={res:.2f}GB")

    def cleanup(self):
        if dist.is_initialized():
            dist.destroy_process_group()
