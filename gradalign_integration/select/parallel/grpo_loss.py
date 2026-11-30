"""Drop-in replacement for GradAlign/select/parallel/grpo_loss.py.

Preserves all original GRPO loss functions unchanged as the default baseline, and
adds prompt-masked SFT / Power-SNIS / Pos-SFT loss helpers strictly sign-aligned
with GRPO's gradient-descent direction.
"""

from collections import defaultdict
from time import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator


def compute_grpo_advantages(
    rewards: torch.Tensor,
    group_indices: np.ndarray,
    norm_adv_by_std: bool = True,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Compute GRPO advantages using group-relative normalization (unchanged from GradAlign)."""
    advantages = torch.zeros_like(rewards)

    id2rewards = defaultdict(list)
    id2indices = defaultdict(list)

    for i, group_id in enumerate(group_indices):
        id2rewards[group_id].append(rewards[i])
        id2indices[group_id].append(i)

    for group_id in id2rewards:
        group_rewards = torch.stack(id2rewards[group_id])
        group_mean = torch.mean(group_rewards)

        if norm_adv_by_std and len(group_rewards) > 1:
            group_std = torch.std(group_rewards)
            group_advantages = (group_rewards - group_mean) / (group_std + epsilon)
        else:
            group_advantages = group_rewards - group_mean

        for i, idx in enumerate(id2indices[group_id]):
            advantages[idx] = group_advantages[i]

    return advantages


def compute_policy_loss(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_ratio: float = 0.2,
    accelerator: Accelerator = None,
) -> torch.Tensor:
    """Original GradAlign GRPO policy loss (gradient-descent direction: -ratio * A)."""
    ratio = torch.exp(new_log_probs - old_log_probs)
    surr1 = ratio * advantages
    policy_loss = -surr1
    masked_loss = policy_loss * response_mask
    return masked_loss.sum() / response_mask.sum().clamp(min=1e-8)


def compute_kl_loss(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Original GradAlign KL divergence loss."""
    kl_div = old_log_probs - new_log_probs
    masked_kl = kl_div * response_mask
    return masked_kl.sum() / response_mask.sum().clamp(min=1e-8)


def compute_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Original GradAlign per-token log-prob computation (strictly masked to response tokens)."""
    model_device = next(model.parameters()).device
    input_ids = input_ids.to(model_device)
    attention_mask = attention_mask.to(model_device)
    response_mask = response_mask.to(model_device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[..., :-1, :]
    shift_labels = input_ids[..., 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered_log_probs = torch.gather(log_probs, 2, shift_labels.unsqueeze(-1)).squeeze(-1)
    masked_log_probs = gathered_log_probs * response_mask
    return masked_log_probs


# ---------------------------------------------------------------------------
# New Power-GradAlign loss functions (prompt-masked & sign-aligned with GRPO)
# ---------------------------------------------------------------------------

def compute_seq_avg_log_probs(
    masked_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Length-normalized average log-prob per sequence over response tokens only:
        l_bar_i = (1 / |y_i|) * sum_{t in y_i} log pi(y_{i,t} | x_i, y_{i,<t})
    """
    mask_f = response_mask.to(masked_log_probs.dtype)
    counts = mask_f.sum(dim=-1).clamp(min=eps)
    return (masked_log_probs * mask_f).sum(dim=-1) / counts


def compute_snis_weights(
    avg_log_probs: torch.Tensor,
    alpha: float = 4.0,
) -> torch.Tensor:
    """Self-Normalized Importance Sampling (SNIS) weights:
        w_j = softmax_j((alpha - 1) * l_bar_j)
    Uses length-normalized average log-probs ONLY.
    """
    lp = avg_log_probs.detach().to(torch.float32)
    return F.softmax((float(alpha) - 1.0) * lp, dim=-1)


def compute_sft_loss(
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    length_normalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Prompt-masked SFT negative log-likelihood loss (gradient-descent direction: -log pi).

    Sign strictly matches ``compute_policy_loss`` for positive samples (A > 0).
    """
    mask_f = response_mask.to(new_log_probs.dtype)
    if length_normalize:
        seq_avg = compute_seq_avg_log_probs(new_log_probs, mask_f, eps=eps)
        return -seq_avg.mean()
    return -(new_log_probs * mask_f).sum() / mask_f.sum().clamp(min=eps)


def compute_weighted_sft_loss(
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Weighted prompt-masked SFT loss (gradient-descent direction):
        L = -sum_j w_j.detach() * avg_log_prob(y_j | x)
    """
    seq_avg = compute_seq_avg_log_probs(new_log_probs, response_mask, eps=eps)
    w = weights.detach().to(seq_avg.dtype)
    return -(w * seq_avg).sum()
