"""Core gradient computation for Power-GradAlign.

Implements all Ref-side and Candidate-side gradient modes with strict adherence to
the four anti-pitfall constraints:
1. Unified sign convention: ALL losses are in the gradient-descent (minimization)
   direction:
     - GRPO:       L = -ratio * A                  => grad = -A * grad(log pi)
     - Power SFT:  L = -log pi(y* | x)             => grad = -grad(log pi)
     - Power SNIS: L = -sum_j w_ij * avg_log_pi_ij => grad = -sum_j w_ij * grad(avg_log_pi_ij)
     - Pos SFT:    L = -sum_{j: r=1} u_ij * avg_log_pi_ij
   For any identical positive trajectory (A > 0), cos(g_sft, g_grpo_pos) == +1.0.
2. Strict prompt masking: response_mask is 0 on all prompt and padding tokens and 1
   strictly on response tokens.
3. SNIS weights use length-normalized average log-prob l_bar_ij = (1/|y_ij|) sum_t log pi_t,
   NEVER unnormalized total sequence log-prob.
4. Identical parameter selection & optional random projection for g_val and g_i.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Tokenization & Prompt Masking
# ---------------------------------------------------------------------------

def format_prompt_text(prompt: Union[str, List[Dict[str, str]]], tokenizer) -> str:
    """Convert a VERL-style chat message list or raw string into a formatted prompt string."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                prompt, tokenize=False, add_generation_prompt=True
            )
        # Fallback concatenation if tokenizer has no chat_template
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in prompt) + "\nassistant: "
    return str(prompt)


def build_tokenized_sample(
    tokenizer,
    prompt: Union[str, List[Dict[str, str]]],
    response: str,
    max_length: int = 4096,
    reward: float = 0.0,
    group_id: int = 0,
    advantage: float = 0.0,
) -> Dict[str, Union[torch.Tensor, float, int]]:
    """Tokenize (prompt, response) and build a strictly prompt-masked response_mask.

    Alignment convention (shifted next-token prediction):
    - ``input_ids`` has length ``S`` (prompt + response, truncated to ``max_length``).
    - ``shift_logits = logits[:, :-1, :]`` predicts ``shift_labels = input_ids[:, 1:]``
      which both have length ``S - 1``.
    - ``response_mask`` has length ``S - 1``, where ``response_mask[t] == 1`` iff
      target token ``input_ids[t + 1]`` belongs to the response (i.e. index ``t + 1 >= prompt_len``)
      and is not a padding token.
    """
    prompt_str = format_prompt_text(prompt, tokenizer)
    full_text = prompt_str + response

    prompt_enc = tokenizer(
        prompt_str,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    full_enc = tokenizer(
        full_text,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )

    input_ids = full_enc["input_ids"].squeeze(0)           # (S,)
    attention_mask = full_enc["attention_mask"].squeeze(0) # (S,)
    seq_len = input_ids.shape[0]
    prompt_len = min(prompt_enc["input_ids"].shape[1], seq_len)

    # Mask over full sequence first, then shift by 1 to align with input_ids[1:]
    full_resp_mask = torch.zeros(seq_len, dtype=torch.float32)
    if prompt_len < seq_len:
        full_resp_mask[prompt_len:] = 1.0
    if tokenizer.pad_token_id is not None:
        full_resp_mask[input_ids == tokenizer.pad_token_id] = 0.0

    response_mask = full_resp_mask[1:]  # (S - 1,)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
        "reward": float(reward),
        "advantage": float(advantage),
        "group_id": int(group_id),
    }


def collate_samples(
    batch: List[Dict[str, Union[torch.Tensor, float, int]]],
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Pad a list of tokenized samples into a single batch dict."""
    max_len = max(int(item["input_ids"].shape[0]) for item in batch)
    max_shift_len = max(1, max_len - 1)

    input_ids_list = []
    attn_mask_list = []
    resp_mask_list = []
    rewards_list = []
    advantages_list = []

    for item in batch:
        ids = item["input_ids"]
        att = item["attention_mask"]
        rmask = item["response_mask"]

        pad_len = max_len - ids.shape[0]
        if pad_len > 0:
            ids = F.pad(ids, (0, pad_len), value=pad_token_id)
            att = F.pad(att, (0, pad_len), value=0)

        rmask_pad = max_shift_len - rmask.shape[0]
        if rmask_pad > 0:
            rmask = F.pad(rmask, (0, rmask_pad), value=0.0)
        elif rmask_pad < 0:
            rmask = rmask[:max_shift_len]

        input_ids_list.append(ids)
        attn_mask_list.append(att)
        resp_mask_list.append(rmask.to(torch.float32))
        rewards_list.append(float(item.get("reward", 0.0)))
        advantages_list.append(float(item.get("advantage", 0.0)))

    return {
        "input_ids": torch.stack(input_ids_list, dim=0),
        "attention_mask": torch.stack(attn_mask_list, dim=0),
        "response_mask": torch.stack(resp_mask_list, dim=0),
        "rewards": torch.tensor(rewards_list, dtype=torch.float32),
        "advantages": torch.tensor(advantages_list, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# Pure Loss & Weight Functions
# ---------------------------------------------------------------------------

def compute_token_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log probabilities strictly masked to response tokens.

    Args:
        model: CausalLM returning an object with ``.logits`` of shape ``(B, S, V)``.
        input_ids: ``(B, S)``
        attention_mask: ``(B, S)``
        response_mask: ``(B, S - 1)`` with 1 on response tokens, 0 on prompt & pad.

    Returns:
        masked_log_probs: ``(B, S - 1)`` zeroed on prompt & pad tokens.
    """
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:]

    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered = torch.gather(log_probs, dim=2, index=shift_labels.unsqueeze(-1)).squeeze(-1)
    return gathered * response_mask.to(gathered.dtype)


def compute_seq_avg_log_probs(
    masked_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute length-normalized average log-prob per sequence:
        l_bar_i = (1 / |y_i|) * sum_{t in y_i} log pi(y_{i,t} | x_i, y_{i,<t})

    Args:
        masked_log_probs: ``(B, T)`` already masked by ``response_mask``.
        response_mask: ``(B, T)`` binary float mask.

    Returns:
        avg_log_probs: ``(B,)``
    """
    mask_f = response_mask.to(masked_log_probs.dtype)
    token_counts = mask_f.sum(dim=-1).clamp(min=eps)
    return (masked_log_probs * mask_f).sum(dim=-1) / token_counts


def compute_snis_weights(
    avg_log_probs: Sequence[float] | torch.Tensor,
    alpha: float = 4.0,
) -> torch.Tensor:
    """Compute Self-Normalized Importance Sampling (SNIS) weights for Power Sampling:
        w_j = softmax_j((alpha - 1) * l_bar_j)

    CRITICAL: ``avg_log_probs`` MUST be length-normalized per-token average log-probs,
    NOT unnormalized sequence sums.
    """
    if not isinstance(avg_log_probs, torch.Tensor):
        lp = torch.tensor(list(avg_log_probs), dtype=torch.float32)
    else:
        lp = avg_log_probs.detach().to(torch.float32)
    if lp.numel() == 0:
        return lp
    scaled = (float(alpha) - 1.0) * lp
    return F.softmax(scaled, dim=-1)


def compute_snis_ess(weights: Sequence[float] | torch.Tensor) -> float:
    """Compute Effective Sample Size (ESS) of normalized importance weights:
        ESS = 1.0 / sum_j (w_j ** 2)
    Ranges from 1.0 (complete collapse onto a single trajectory) to G (uniform weights).
    """
    if isinstance(weights, torch.Tensor):
        w = weights.detach().to(torch.float32)
        if w.numel() == 0:
            return 0.0
        denom = float(torch.sum(w * w).item())
    else:
        w_list = [float(x) for x in weights]
        if not w_list:
            return 0.0
        denom = sum(x * x for x in w_list)
    return (1.0 / denom) if denom > 0.0 else 0.0


def summarize_ess(ess_values: Sequence[float]) -> Dict[str, float]:
    """Compute pool-wide mean, median, and min ESS diagnostics."""
    valid = [float(v) for v in ess_values if v is not None and math.isfinite(float(v))]
    if not valid:
        return {"mean_ess": float("nan"), "median_ess": float("nan"), "min_ess": float("nan")}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean_ess": float(np.mean(arr)),
        "median_ess": float(np.median(arr)),
        "min_ess": float(np.min(arr)),
    }


def compute_grpo_advantages_group(
    rewards: Sequence[float] | torch.Tensor,
    norm_by_std: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative GRPO advantages matching GradAlign's default (norm_by_std=False)."""
    r = torch.as_tensor(rewards, dtype=torch.float32)
    mean_r = r.mean()
    if norm_by_std and r.numel() > 1:
        return (r - mean_r) / (r.std() + eps)
    return r - mean_r


def compute_grpo_loss(
    new_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Original GradAlign GRPO loss (gradient descent direction):
        L = -sum_{b,t} ratio_{b,t} * A_b * mask_{b,t} / sum_{b,t} mask_{b,t}
    with ``old_log_probs = new_log_probs.detach()``.
    """
    old_log_probs = new_log_probs.detach()
    ratio = torch.exp(new_log_probs - old_log_probs)
    adv_expanded = advantages.to(new_log_probs.dtype).unsqueeze(-1).expand_as(response_mask)
    mask_f = response_mask.to(new_log_probs.dtype)
    masked_loss = -(ratio * adv_expanded) * mask_f
    return masked_loss.sum() / mask_f.sum().clamp(min=eps)


def compute_sft_loss(
    new_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    length_normalize: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Prompt-masked SFT negative log-likelihood loss (gradient descent direction):
        L = -(1 / N) * sum_i avg_log_prob(y_i | x_i)   (if length_normalize=True)
        or token-level mean -(sum_{b,t} log_p * mask) / sum(mask) (if length_normalize=False)

    Sign convention strictly matches ``compute_grpo_loss`` for positive samples (A > 0).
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
    """Weighted prompt-masked SFT loss (gradient descent direction):
        L = -sum_j w_j.detach() * avg_log_prob(y_j | x)

    Used by both ``power_snis`` (w_j = SNIS weights) and ``pos_sft`` (uniform or
    softmax weights over reward == 1 trajectories).
    """
    seq_avg = compute_seq_avg_log_probs(new_log_probs, response_mask, eps=eps)
    w = weights.detach().to(seq_avg.dtype)
    return -(w * seq_avg).sum()


# ---------------------------------------------------------------------------
# Gradient Extraction & Optional Random Projection
# ---------------------------------------------------------------------------

class GradientProjector:
    """Deterministic per-parameter random projection (optional) so g_val and g_i
    always have identical shape whether full gradients or projected gradients are used.

    If ``proj_dim is None``, returns unprojected dict of parameter gradients (matching
    original GradAlign). If ``proj_dim > 0``, projects flattened gradients into R^{proj_dim}
    via a deterministic Rademacher (+1/-1) sketch seeded per parameter name.
    """

    def __init__(
        self,
        proj_dim: Optional[int] = None,
        proj_seed: int = 42,
        param_name_filter: Optional[str] = None,
    ):
        self.proj_dim = proj_dim
        self.proj_seed = proj_seed
        self.param_name_filter = param_name_filter

    def include_param(self, name: str, param: nn.Parameter) -> bool:
        if not param.requires_grad:
            return False
        if self.param_name_filter and self.param_name_filter not in name:
            return False
        return True

    @torch.no_grad()
    def extract(
        self,
        model: nn.Module,
        normalize: bool = True,
        eps: float = 1e-8,
    ) -> Tuple[Union[Dict[str, torch.Tensor], torch.Tensor], float]:
        """Extract gradients from ``model`` after backward()."""
        if self.proj_dim is None:
            grads: Dict[str, torch.Tensor] = {}
            norm_sq = 0.0
            for name, param in model.named_parameters():
                if not self.include_param(name, param) or param.grad is None:
                    continue
                g = param.grad.detach().to(dtype=torch.float32, device="cpu").clone()
                norm_sq += float(torch.sum(g * g).item())
                grads[name] = g
            norm = math.sqrt(norm_sq)
            if normalize and norm > 0.0:
                scale = 1.0 / (norm + eps)
                for k in grads:
                    grads[k].mul_(scale)
            return grads, norm

        # Deterministic memory-efficient Rademacher random projection into R^{proj_dim}
        proj = torch.zeros(self.proj_dim, dtype=torch.float32)
        for idx, (name, param) in enumerate(model.named_parameters()):
            if not self.include_param(name, param) or param.grad is None:
                continue
            g = param.grad.detach().to(dtype=torch.float32, device="cpu").flatten()
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.proj_seed + idx * 10007 + (hash(name) & 0xFFFF))
            # CountSketch-style O(d) projection: each coord maps to 1 bucket with +-1 sign
            buckets = torch.randint(0, self.proj_dim, (g.numel(),), generator=gen)
            signs = torch.randint(0, 2, (g.numel(),), generator=gen, dtype=torch.float32) * 2.0 - 1.0
            proj.scatter_add_(0, buckets, g * signs)

        norm = float(torch.norm(proj).item())
        if normalize and norm > 0.0:
            proj = proj / (norm + eps)
        return proj, norm


# ---------------------------------------------------------------------------
# High-Level Gradient Computers for Ref & Candidate Modes
# ---------------------------------------------------------------------------

@dataclass
class GradientResult:
    grad: Optional[Union[Dict[str, torch.Tensor], torch.Tensor]]
    loss: float
    grad_norm: float
    valid: bool = True
    pass_rate: float = 0.0
    num_samples: int = 0
    num_positive: int = 0
    ess: Optional[float] = None


def compute_ref_gradient(
    model: nn.Module,
    samples: List[Dict[str, Union[torch.Tensor, float, int]]],
    ref_grad_mode: str = "grpo",
    mini_batch_size: int = 8,
    pad_token_id: int = 0,
    projector: Optional[GradientProjector] = None,
    normalize: bool = True,
) -> GradientResult:
    """Compute validation reference gradient g_val under ``grpo``, ``power_sft``, or ``val_pos_sft``."""
    if ref_grad_mode not in {"grpo", "power_sft", "val_pos_sft"}:
        raise ValueError(f"Unsupported ref_grad_mode: {ref_grad_mode}")
    if not samples:
        return GradientResult(grad=None, loss=0.0, grad_norm=0.0, valid=False)

    device = next(model.parameters()).device
    projector = projector or GradientProjector()
    model.zero_grad(set_to_none=True)

    n_total = len(samples)
    total_loss = 0.0
    n_pos = sum(1 for s in samples if float(s.get("reward", 0.0)) >= 0.5)

    for start in range(0, n_total, mini_batch_size):
        mb = samples[start : start + mini_batch_size]
        batch = collate_samples(mb, pad_token_id=pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask = batch["response_mask"].to(device)

        new_log_probs = compute_token_log_probs(model, input_ids, attention_mask, response_mask)

        if ref_grad_mode == "grpo":
            advantages = batch["advantages"].to(device)
            loss = compute_grpo_loss(new_log_probs, advantages, response_mask)
        else:
            # power_sft: standard prompt-masked SFT gradient (1/N sum_i (-avg_log_prob_i))
            loss = compute_sft_loss(new_log_probs, response_mask, length_normalize=True)

        # Weight mini-batch by its fraction of total samples for exact 1/N average
        scaled_loss = loss * (len(mb) / float(n_total))
        scaled_loss.backward()
        total_loss += float(scaled_loss.item())

    grad, norm = projector.extract(model, normalize=normalize)
    model.zero_grad(set_to_none=True)
    return GradientResult(
        grad=grad,
        loss=total_loss,
        grad_norm=norm,
        valid=(norm > 0.0),
        pass_rate=n_pos / float(n_total),
        num_samples=n_total,
        num_positive=n_pos,
    )


def compute_candidate_gradient(
    model: nn.Module,
    group_samples: List[Dict[str, Union[torch.Tensor, float, int]]],
    cand_grad_mode: str = "grpo",
    power_alpha: float = 4.0,
    pos_sft_weighting: str = "uniform",
    mini_batch_size: int = 8,
    pad_token_id: int = 0,
    projector: Optional[GradientProjector] = None,
    normalize: bool = True,
) -> GradientResult:
    """Compute per-problem candidate gradient g_i under ``grpo``, ``power_snis``, or ``pos_sft``.

    - ``grpo``: original GradAlign GRPO gradient. If all advantages are ~0, returns valid=False
      (matching original GradAlign skipping zero-advantage groups with similarity=0.0).
    - ``power_snis``: two-pass exact SNIS weighting across all G trajectories using
      length-normalized average log-prob l_bar_ij and w_ij = softmax((alpha - 1) * l_bar_ij).
    - ``pos_sft``: keeps only trajectories with reward >= 0.5; if none exist, returns
      ``valid=False`` so caller assigns score = -inf.
    """
    if cand_grad_mode not in {"grpo", "power_snis", "pos_sft"}:
        raise ValueError(f"Unsupported cand_grad_mode: {cand_grad_mode}")
    if not group_samples:
        return GradientResult(grad=None, loss=0.0, grad_norm=0.0, valid=False)

    device = next(model.parameters()).device
    projector = projector or GradientProjector()
    n_total = len(group_samples)
    rewards = [float(s.get("reward", 0.0)) for s in group_samples]
    n_pos = sum(1 for r in rewards if r >= 0.5)
    pass_rate = n_pos / float(n_total)

    # --- Mode 1: Original GRPO ---
    if cand_grad_mode == "grpo":
        advs = compute_grpo_advantages_group(rewards, norm_by_std=False)
        if torch.all(advs.abs() < 1e-6):
            return GradientResult(
                grad=None,
                loss=0.0,
                grad_norm=0.0,
                valid=False,
                pass_rate=pass_rate,
                num_samples=n_total,
                num_positive=n_pos,
            )
        model.zero_grad(set_to_none=True)
        total_loss = 0.0
        for start in range(0, n_total, mini_batch_size):
            mb = group_samples[start : start + mini_batch_size]
            mb_adv = advs[start : start + mini_batch_size].to(device)
            batch = collate_samples(mb, pad_token_id=pad_token_id)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            response_mask = batch["response_mask"].to(device)

            new_log_probs = compute_token_log_probs(model, input_ids, attention_mask, response_mask)
            loss = compute_grpo_loss(new_log_probs, mb_adv, response_mask)
            scaled_loss = loss * (len(mb) / float(n_total))
            scaled_loss.backward()
            total_loss += float(scaled_loss.item())

        grad, norm = projector.extract(model, normalize=normalize)
        model.zero_grad(set_to_none=True)
        return GradientResult(
            grad=grad,
            loss=total_loss,
            grad_norm=norm,
            valid=(norm > 0.0),
            pass_rate=pass_rate,
            num_samples=n_total,
            num_positive=n_pos,
        )

    # --- Mode 2 & 3: power_snis / pos_sft ---
    if cand_grad_mode == "pos_sft":
        active_samples = [s for s, r in zip(group_samples, rewards) if r >= 0.5]
        if not active_samples:
            # All wrong -> mark invalid so score is set to -inf
            return GradientResult(
                grad=None,
                loss=0.0,
                grad_norm=0.0,
                valid=False,
                pass_rate=pass_rate,
                num_samples=n_total,
                num_positive=0,
            )
    else:
        active_samples = group_samples

    n_active = len(active_samples)

    # Determine per-trajectory weights
    ess_val: Optional[float] = None
    if cand_grad_mode == "pos_sft" and pos_sft_weighting == "uniform":
        weights = torch.full((n_active,), 1.0 / float(n_active), dtype=torch.float32)
        ess_val = float(n_active)
    else:
        # Pass 1 (no_grad): compute length-normalized avg log-prob l_bar_ij across ALL active samples
        avg_lps: List[float] = []
        with torch.no_grad():
            for start in range(0, n_active, mini_batch_size):
                mb = active_samples[start : start + mini_batch_size]
                batch = collate_samples(mb, pad_token_id=pad_token_id)
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                response_mask = batch["response_mask"].to(device)
                lp = compute_token_log_probs(model, input_ids, attention_mask, response_mask)
                seq_avg = compute_seq_avg_log_probs(lp, response_mask)
                avg_lps.extend(seq_avg.cpu().tolist())
        weights = compute_snis_weights(avg_lps, alpha=power_alpha)
        ess_val = compute_snis_ess(weights)

    # Pass 2 (with grad): accumulate -sum_j w_j * avg_log_prob_j
    model.zero_grad(set_to_none=True)
    total_loss = 0.0
    for start in range(0, n_active, mini_batch_size):
        mb = active_samples[start : start + mini_batch_size]
        mb_weights = weights[start : start + mini_batch_size].to(device)
        batch = collate_samples(mb, pad_token_id=pad_token_id)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        response_mask = batch["response_mask"].to(device)

        new_log_probs = compute_token_log_probs(model, input_ids, attention_mask, response_mask)
        loss = compute_weighted_sft_loss(new_log_probs, response_mask, mb_weights)
        loss.backward()
        total_loss += float(loss.item())

    grad, norm = projector.extract(model, normalize=normalize)
    model.zero_grad(set_to_none=True)
    return GradientResult(
        grad=grad,
        loss=total_loss,
        grad_norm=norm,
        valid=(norm > 0.0),
        pass_rate=pass_rate,
        num_samples=n_total,
        num_positive=n_pos,
        ess=ess_val,
    )
