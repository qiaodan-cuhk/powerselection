#!/usr/bin/env python3
"""Comprehensive unit tests for Power-GradAlign.

Verifies all 4 anti-pitfall constraints + verifiers + learnability gating + stability metrics:
  1. Sign consistency: cos(g_sft, g_grpo_pos) == +1.0 for the same positive trajectory.
  2. Prompt token masking: prompt tokens have mask == 0 and contribute 0 to SFT loss/grad.
  3. SNIS length-normalized avg log-prob: long high-quality trajectory beats short garbage.
  4. Pos-SFT all-wrong handling (-> valid=False, score=-inf), learnability gates,
     verifiers (Countdown & Math), random projection dimension consistency, and
     Spearman/Pearson stability metrics.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.scoring import (
    apply_learnability_gate,
    center_gradients,
    compute_mean_gradient,
    compute_stability_metrics,
    gradient_l2_norm,
    pearson_corr,
    select_top_k,
    spearman_corr,
    str2bool,
)
from core.verifiers import judge_countdown, verify_response

try:
    import torch
    import torch.nn as nn

    from core.loss_and_grads import (
        GradientProjector,
        compute_candidate_gradient,
        compute_grpo_loss,
        compute_ref_gradient,
        compute_seq_avg_log_probs,
        compute_sft_loss,
        compute_snis_ess,
        compute_snis_weights,
        compute_token_log_probs,
    )
    from core.scoring import compute_cosine_similarity

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestVerifiers(unittest.TestCase):
    def test_countdown_verifier(self):
        prob = "Given the numbers [1, 2, 3], find a sequence of operations with only +, -, *, / to reach the target 6."
        self.assertEqual(judge_countdown(prob, r"Answer: \boxed{1+2+3=6}")[0], True)
        self.assertEqual(judge_countdown(prob, r"\boxed{1*2*3}")[0], True)
        self.assertEqual(judge_countdown(prob, r"\boxed{3+3=6}")[0], False)
        self.assertEqual(verify_response(r"\boxed{1+2+3=6}", prob, data_source="countdown"), 1.0)
        self.assertEqual(verify_response(r"\boxed{1+2=3}", prob, data_source="countdown"), 0.0)

    def test_math_dapo_verifier(self):
        self.assertEqual(verify_response(r"Therefore \boxed{\frac{1}{2}}.", "0.5", data_source="math_dapo"), 1.0)
        self.assertEqual(verify_response(r"Therefore \boxed{42}.", "42", data_source="math_dapo"), 1.0)
        self.assertEqual(verify_response(r"Therefore \boxed{41}.", "42", data_source="math_dapo"), 0.0)


class TestLearnabilityGatesAndMetrics(unittest.TestCase):
    def test_learnability_gates(self):
        records = [
            {"group_id": 0, "similarity": 0.9, "pass_rate": 0.0, "valid": True},   # all wrong
            {"group_id": 1, "similarity": 0.8, "pass_rate": 1.0, "valid": True},   # all right
            {"group_id": 2, "similarity": 0.6, "pass_rate": 0.5, "valid": True},   # peak variance 0.25
            {"group_id": 3, "similarity": 0.7, "pass_rate": 0.1, "valid": True},   # low variance 0.09
            {"group_id": 4, "similarity": None, "pass_rate": 0.0, "valid": False}, # invalid pos_sft
        ]

        # none: direct cosine ranking, invalid -> -inf
        top_none = select_top_k(records, top_k=2, gate="none")
        self.assertEqual([r["group_id"] for r in top_none], [0, 1])
        gated_none = {r["group_id"]: r["score"] for r in apply_learnability_gate(records, gate="none")}
        self.assertEqual(gated_none[4], float("-inf"))

        # filter_silent: drops p=0 and p=1 (only 2 and 3 remain)
        gated_fs = apply_learnability_gate(records, gate="filter_silent")
        self.assertEqual(sorted(r["group_id"] for r in gated_fs), [2, 3])
        top_fs = select_top_k(records, top_k=1, gate="filter_silent")
        self.assertEqual(top_fs[0]["group_id"], 3)

        # var_weight: score = cos * p * (1 - p) -> gid 2 gets 0.6*0.25=0.15 > gid 3 gets 0.7*0.09=0.063
        top_vw = select_top_k(records, top_k=2, gate="var_weight")
        self.assertEqual([r["group_id"] for r in top_vw], [2, 3])

    def test_correlations_and_stability_metrics(self):
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)
        self.assertAlmostEqual(pearson_corr([1, 2, 3], [2, 4, 6]), 1.0, places=6)

        recs1 = [
            {"group_id": 0, "similarity": 0.9, "pass_rate": 0.5, "valid": True},
            {"group_id": 1, "similarity": 0.7, "pass_rate": 0.5, "valid": True},
            {"group_id": 2, "similarity": 0.2, "pass_rate": 0.5, "valid": True},
            {"group_id": 3, "similarity": 0.1, "pass_rate": 0.5, "valid": True},
        ]
        recs2 = [
            {"group_id": 0, "similarity": 0.85, "pass_rate": 0.5, "valid": True},
            {"group_id": 1, "similarity": 0.65, "pass_rate": 0.5, "valid": True},
            {"group_id": 2, "similarity": 0.25, "pass_rate": 0.5, "valid": True},
            {"group_id": 3, "similarity": 0.05, "pass_rate": 0.5, "valid": True},
        ]
        domain_map = {0: "countdown", 1: "countdown", 2: "math_dapo", 3: "math_dapo"}
        m = compute_stability_metrics(recs1, recs2, domain_map, gate="none", top_ratio=0.25)
        self.assertAlmostEqual(m["global_spearman"], 1.0, places=6)
        self.assertAlmostEqual(m["top25_countdown_frac_avg"], 1.0, places=6)

    def test_v2_mean_centering_and_str2bool(self):
        """V2 Sanity Check 2: ||mean(g_i_centered)||_2 < 1e-5 and common direction removed."""
        common = [100.0, 100.0, 100.0]
        cand_map = {
            0: [common[0] + 1.0, common[1] + 0.0, common[2] + 0.0],
            1: [common[0] - 1.0, common[1] + 0.0, common[2] + 0.0],
            2: [common[0] + 0.0, common[1] + 2.0, common[2] - 2.0],
            3: [common[0] + 0.0, common[1] - 2.0, common[2] + 2.0],
            4: None,
        }
        ref = [common[0] + 1.0, common[1] + 0.0, common[2] + 0.0]
        centered_cand, centered_ref, g_bar = center_gradients(cand_map, ref)
        self.assertIsNone(centered_cand[4])
        mean_after = compute_mean_gradient(list(centered_cand.values()))
        self.assertLess(gradient_l2_norm(mean_after), 1e-5)
        # g_bar should equal common = [100, 100, 100]
        self.assertAlmostEqual(g_bar[0], 100.0, places=6)
        self.assertAlmostEqual(centered_ref[0], 1.0, places=6)

        # str2bool checks
        self.assertTrue(str2bool("True"))
        self.assertFalse(str2bool("False"))
        self.assertFalse(str2bool("0"))

    def test_v2_snis_ess_math(self):
        """V2 SNIS ESS: uniform -> G, collapsed -> 1.0, softer alpha -> higher ESS."""
        # Uniform over G=16 -> ESS = 16.0
        w_unif = [1.0 / 16.0] * 16
        ess_unif = 1.0 / sum(w * w for w in w_unif)
        self.assertAlmostEqual(ess_unif, 16.0, places=6)

        # Collapsed -> ESS = 1.0
        w_col = [1.0] + [0.0] * 15
        ess_col = 1.0 / sum(w * w for w in w_col)
        self.assertAlmostEqual(ess_col, 1.0, places=6)

        # Compare alpha=1.5 vs alpha=4.0 on same avg_lps
        avg_lps = [-0.5, -0.8, -1.2, -1.5, -2.0]
        def _softmax_ess(alpha: float) -> float:
            scaled = [(alpha - 1.0) * x for x in avg_lps]
            mx = max(scaled)
            exps = [math.exp(s - mx) for s in scaled]
            Z = sum(exps)
            ws = [e / Z for e in exps]
            return 1.0 / sum(w * w for w in ws)

        self.assertGreater(_softmax_ess(1.5), _softmax_ess(2.0))
        self.assertGreater(_softmax_ess(2.0), _softmax_ess(4.0))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchGradientConstraints(unittest.TestCase):
    def _make_toy_lm(self, vocab_size: int = 32, hidden_size: int = 16):
        torch.manual_seed(0)

        class _Out:
            def __init__(self, logits):
                self.logits = logits

        class ToyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(vocab_size, hidden_size)
                self.proj = nn.Linear(hidden_size, hidden_size)
                self.lm_head = nn.Linear(hidden_size, vocab_size)

            def forward(self, input_ids, attention_mask=None):
                h = torch.tanh(self.proj(self.emb(input_ids)))
                return _Out(self.lm_head(h))

        return ToyCausalLM()

    def test_pitfall1_sign_direction_strictly_positive(self):
        """CRITICAL PITFALL #1: For the exact same correct trajectory, SFT gradient and
        GRPO positive-advantage gradient MUST have cosine similarity == +1.0 (never negative!).
        """
        model = self._make_toy_lm()
        # Prompt length = 4, response length = 5 -> total S = 9, shifted T = 8
        input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]], dtype=torch.long)
        attn_mask = torch.ones_like(input_ids)
        resp_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.float32)

        # 1) GRPO gradient with positive advantage A = +0.5
        model.zero_grad()
        lp_grpo = compute_token_log_probs(model, input_ids, attn_mask, resp_mask)
        loss_grpo = compute_grpo_loss(lp_grpo, torch.tensor([0.5]), resp_mask)
        loss_grpo.backward()
        g_grpo = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        # 2) SFT gradient on the exact same trajectory
        model.zero_grad()
        lp_sft = compute_token_log_probs(model, input_ids, attn_mask, resp_mask)
        loss_sft = compute_sft_loss(lp_sft, resp_mask, length_normalize=True)
        loss_sft.backward()
        g_sft = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

        cos = compute_cosine_similarity(g_sft, g_grpo, already_normalized=False)
        self.assertGreater(cos, 0.9999, f"Sign mismatch! Expected cos ~ +1.0, got {cos}")

    def test_pitfall2_prompt_tokens_masked_out(self):
        """CRITICAL PITFALL #2: Prompt tokens must be masked out (0) and must NOT affect SFT loss."""
        resp_mask = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])
        lp_a = torch.tensor([[-100.0, -50.0, -10.0, -1.0, -2.0, -3.0]])
        lp_b = torch.tensor([[-0.001, -0.002, -0.003, -1.0, -2.0, -3.0]])

        loss_a = compute_sft_loss(lp_a, resp_mask, length_normalize=True)
        loss_b = compute_sft_loss(lp_b, resp_mask, length_normalize=True)
        self.assertAlmostEqual(float(loss_a.item()), 2.0, places=6)
        self.assertAlmostEqual(float(loss_b.item()), 2.0, places=6)

    def test_pitfall3_snis_uses_length_normalized_avg_logprob(self):
        """CRITICAL PITFALL #3: SNIS weights MUST use length-normalized avg log-prob so
        a high-quality long trajectory beats a short low-quality trajectory.
        """
        # Short garbage: 5 tokens at -2.0 each (sum = -10.0, avg = -2.0)
        # Long quality: 100 tokens at -0.5 each (sum = -50.0, avg = -0.5)
        avg_lps = torch.tensor([-2.0, -0.5])
        w = compute_snis_weights(avg_lps, alpha=4.0)
        # softmax([3 * -2.0, 3 * -0.5]) = softmax([-6.0, -1.5]) -> w[1] ~ 0.989
        self.assertGreater(float(w[1].item()), 0.98)
        self.assertLess(float(w[0].item()), 0.02)

    def test_pos_sft_all_wrong_marks_invalid_and_projection_matches(self):
        model = self._make_toy_lm()
        projector = GradientProjector(proj_dim=32, proj_seed=7)

        sample_wrong = {
            "input_ids": torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long),
            "attention_mask": torch.ones(6, dtype=torch.long),
            "response_mask": torch.tensor([0, 0, 1, 1, 1], dtype=torch.float32),
            "reward": 0.0,
            "advantage": 0.0,
            "group_id": 10,
        }
        res_invalid = compute_candidate_gradient(
            model, [sample_wrong, sample_wrong], cand_grad_mode="pos_sft", projector=projector
        )
        self.assertFalse(res_invalid.valid)
        self.assertIsNone(res_invalid.grad)

        sample_right = dict(sample_wrong, reward=1.0, advantage=0.5)
        ref_res = compute_ref_gradient(model, [sample_right], ref_grad_mode="power_sft", projector=projector)
        ref_pos_res = compute_ref_gradient(model, [sample_right], ref_grad_mode="val_pos_sft", projector=projector)
        cand_res = compute_candidate_gradient(
            model, [sample_wrong, sample_right], cand_grad_mode="power_snis", power_alpha=1.5, projector=projector
        )
        self.assertTrue(ref_res.valid and ref_pos_res.valid and cand_res.valid)
        self.assertEqual(ref_res.grad.shape, cand_res.grad.shape)
        self.assertEqual(ref_res.grad.shape, (32,))
        self.assertIsNotNone(cand_res.ess)
        self.assertGreaterEqual(cand_res.ess, 1.0)
        self.assertLessEqual(cand_res.ess, 2.0 + 1e-5)

        # V2 PyTorch mean-centering assertion
        centered_cand, _, _ = center_gradients({0: cand_res.grad, 1: ref_res.grad}, ref_res.grad)
        mean_c = compute_mean_gradient(list(centered_cand.values()))
        self.assertLess(gradient_l2_norm(mean_c), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
