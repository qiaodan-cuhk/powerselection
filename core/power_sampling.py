"""Standard Power Sampling (MCMC / block Metropolis-Hastings) adapted from
reasoning-with-sampling (https://github.com/aakaran/reasoning-with-sampling).

Samples from p^{alpha} using block-wise autoregressive Metropolis-Hastings with
low-temperature proposal q = p^{1/temp} (where temp = 1 / alpha, default alpha = 4.0).

Fixes two edge cases from the upstream reference script:
1. EOS search is restricted to newly generated response tokens ``gen[c:]`` so chat
   templates containing EOS tokens in the prompt are not truncated prematurely.
2. Slicing ``log_probs_norm`` / ``log_probs_unnorm`` at EOS uses relative response
   indices ``eos_rel_idx + 1`` rather than absolute prompt+response indices.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PowerSampleResult:
    """Output of a single MCMC Power Sampling trajectory."""

    token_ids: List[int]           # Full prompt + response token IDs
    response_token_ids: List[int]  # Response-only token IDs
    response_text: str             # Decoded response text
    avg_logprob: float             # Length-normalized avg base-model log-prob (response tokens only)
    sum_logprob: float             # Total base-model log-prob (response tokens only)
    acceptance_ratio: float        # MCMC MH acceptance ratio


class AutoregressiveSampler:
    """Thin wrapper around a HuggingFace CausalLM matching reasoning-with-sampling."""

    def __init__(self, model, tokenizer, device: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or str(next(model.parameters()).device)
        self.block_size = getattr(model.config, "max_position_embeddings", 4096)

    @torch.no_grad()
    def next_token(self, prefix: List[int]) -> torch.Tensor:
        torch_prefix = torch.tensor([prefix], dtype=torch.long, device=self.device)
        prefix_cond = (
            torch_prefix
            if torch_prefix.size(1) <= self.block_size
            else torch_prefix[:, -self.block_size :]
        )
        logits = self.model(prefix_cond).logits[0, -1, :]
        return F.log_softmax(logits, dim=-1)


@torch.no_grad()
def naive_temp(
    sampler: AutoregressiveSampler,
    context: List[int],
    temp: float,
    seq_len: int,
    alpha: Optional[float] = None,
) -> Tuple[List[int], List[float], List[float], List[float]]:
    """Low-temperature autoregressive proposal from q(y_t | y_{<t}) proportional to p^{1/temp}.

    Returns:
        prop: full token list (context + newly generated tokens)
        log_probs_norm: proposal log-probs log q(y_t | y_{<t})
        log_probs_unnorm: unnormalized target log-probs alpha * log p(y_t | y_{<t})
        base_log_probs: raw base-model log-probs log p(y_t | y_{<t})
    """
    c = len(context)
    max_new = seq_len - c
    if max_new <= 0:
        return list(context), [], [], []

    if alpha is None:
        alpha = 1.0 / temp

    device = sampler.device
    tokenizer = sampler.tokenizer
    input_ids = torch.tensor([context], dtype=torch.long, device=device)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    output = sampler.model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new,
        do_sample=True,
        temperature=temp,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        return_dict_in_generate=True,
        output_scores=True,
        output_logits=True,
    )

    unscaled_logits = torch.stack(output.logits, dim=0)  # (L, 1, V)
    scaled_logits = torch.stack(output.scores, dim=0)    # (L, 1, V)
    tokens = output.sequences[0][c:]                     # (L,)
    prop = output.sequences[0].tolist()

    assert len(tokens) == unscaled_logits.shape[0] == scaled_logits.shape[0]

    idx = tokens.view(unscaled_logits.shape[0], 1, 1)
    base_lp_tensor = torch.gather(F.log_softmax(unscaled_logits.float(), dim=-1), -1, idx).view(-1)
    base_log_probs = base_lp_tensor.tolist()
    log_probs_unnorm = (alpha * base_lp_tensor).tolist()
    log_probs_norm = torch.gather(F.log_softmax(scaled_logits.float(), dim=-1), -1, idx).view(-1).tolist()

    return prop, log_probs_norm, log_probs_unnorm, base_log_probs


@torch.no_grad()
def mcmc_power_samp(
    sampler: AutoregressiveSampler,
    context: List[int],
    alpha: float = 4.0,
    mcmc_steps: int = 10,
    max_new_tokens: int = 1024,
    block_num: int = 16,
    proposal_temp: Optional[float] = None,
) -> PowerSampleResult:
    """Block-wise Metropolis-Hastings Power Sampling targeting p(y|x)^alpha.

    Args:
        sampler: AutoregressiveSampler wrapping the base/current model.
        context: Prompt token IDs.
        alpha: Power exponent (default 4.0 -> proposal temperature 0.25).
        mcmc_steps: Number of MH resampling steps per block.
        max_new_tokens: Maximum number of new response tokens.
        block_num: Number of progressive blocks.
        proposal_temp: Proposal temperature (defaults to 1.0 / alpha).
    """
    assert alpha > 0, f"alpha must be > 0, got {alpha}"
    temp = proposal_temp if proposal_temp is not None else (1.0 / alpha)

    c = len(context)
    gen = list(context)
    log_probs_norm: List[float] = []
    log_probs_unnorm: List[float] = []
    base_log_probs: List[float] = []

    effective_block_num = max(1, min(block_num, max_new_tokens))
    jump_size = max(1, math.ceil(max_new_tokens / effective_block_num))

    attempts = 0
    acceptances = 0
    eos_id = sampler.tokenizer.eos_token_id

    for _ in range(effective_block_num):
        target_len = min(c + max_new_tokens, len(gen) + jump_size)
        if target_len <= len(gen):
            break

        gen, lp_norm, lp_unnorm, lp_base = naive_temp(
            sampler, gen, temp=temp, seq_len=target_len, alpha=alpha
        )
        log_probs_norm.extend(lp_norm)
        log_probs_unnorm.extend(lp_unnorm)
        base_log_probs.extend(lp_base)

        if len(gen) <= c:
            break

        for _ in range(mcmc_steps):
            t = len(gen)
            if t <= c:
                break
            attempts += 1
            idx = random.randint(c, t - 1)
            prop, lp_prop, target_lp_prop, base_lp_prop = naive_temp(
                sampler, gen[:idx], temp=temp, seq_len=t, alpha=alpha
            )
            s = len(prop)
            rel_start = idx - c
            rel_end = s - c

            lp_cur = log_probs_norm[rel_start:rel_end]
            target_lp_cur = log_probs_unnorm[rel_start:rel_end]

            log_r = (
                sum(target_lp_prop)
                + sum(lp_cur)
                - sum(target_lp_cur)
                - sum(lp_prop)
            )
            # Clamp log_r from above to avoid overflow in math.exp
            accept_prob = 1.0 if log_r >= 0.0 else math.exp(log_r)
            if np.random.rand() < accept_prob:
                acceptances += 1
                gen = prop
                log_probs_norm[rel_start:] = lp_prop
                log_probs_unnorm[rel_start:] = target_lp_prop
                base_log_probs[rel_start:] = base_lp_prop

        # Check for EOS only inside newly generated tokens (gen[c:])
        if eos_id is not None and eos_id in gen[c:]:
            eos_rel_idx = gen[c:].index(eos_id)
            gen = gen[: c + eos_rel_idx + 1]
            log_probs_norm = log_probs_norm[: eos_rel_idx + 1]
            log_probs_unnorm = log_probs_unnorm[: eos_rel_idx + 1]
            base_log_probs = base_log_probs[: eos_rel_idx + 1]
            break

    response_ids = gen[c:]
    # Exclude trailing EOS when decoding display text, matching standard HF decode
    response_text = sampler.tokenizer.decode(response_ids, skip_special_tokens=True)
    sum_lp = float(sum(base_log_probs)) if base_log_probs else 0.0
    avg_lp = float(sum_lp / len(base_log_probs)) if base_log_probs else float("-inf")
    acceptance_ratio = (acceptances / attempts) if attempts > 0 else 0.0

    return PowerSampleResult(
        token_ids=gen,
        response_token_ids=response_ids,
        response_text=response_text,
        avg_logprob=avg_lp,
        sum_logprob=sum_lp,
        acceptance_ratio=acceptance_ratio,
    )
