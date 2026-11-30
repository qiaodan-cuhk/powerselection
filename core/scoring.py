"""Cosine similarity, RL learnability gating, Top-K selection, and stability metrics."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union


def str2bool(v: Union[bool, str]) -> bool:
    """Parse boolean CLI arguments like --center_grads True / False."""
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"yes", "true", "t", "y", "1"}:
        return True
    if s in {"no", "false", "f", "n", "0"}:
        return False
    raise ValueError(f"Boolean value expected, got: {v!r}")


def gradient_l2_norm(grad) -> float:
    """Compute L2 norm of a gradient (1D torch.Tensor, dict of tensors, or sequence of floats)."""
    if grad is None:
        return 0.0
    if isinstance(grad, dict):
        import torch

        sq = 0.0
        for g in grad.values():
            gf = g.float().flatten()
            sq += float(torch.dot(gf, gf).item())
        return math.sqrt(sq)
    if isinstance(grad, (list, tuple)):
        return math.sqrt(sum(float(x) * float(x) for x in grad))
    import torch

    return float(torch.norm(grad.float().flatten()).item())


def compute_mean_gradient(grads: Sequence) -> Optional[object]:
    """Compute elementwise mean gradient g_bar = mean(g_i for valid i).

    Works on:
      - 1D projected torch.Tensor vectors (zero extra GPU memory; stays on CPU/low-dim)
      - Dict[str, torch.Tensor] full-parameter gradients
      - Pure Python lists of floats (for dependency-free unit testing)
    """
    valid = [g for g in grads if g is not None]
    if not valid:
        return None
    n = float(len(valid))
    first = valid[0]

    if isinstance(first, dict):
        import torch

        mean_dict: Dict[str, object] = {}
        for k in first.keys():
            acc = torch.zeros_like(first[k], dtype=torch.float32)
            for g in valid:
                acc.add_(g[k].to(dtype=torch.float32))
            acc.div_(n)
            mean_dict[k] = acc
        return mean_dict

    if isinstance(first, (list, tuple)):
        dim = len(first)
        acc = [0.0] * dim
        for g in valid:
            for d in range(dim):
                acc[d] += float(g[d])
        return [x / n for x in acc]

    import torch

    acc = torch.zeros_like(first, dtype=torch.float32)
    for g in valid:
        acc.add_(g.to(dtype=torch.float32))
    acc.div_(n)
    return acc


def subtract_gradient(grad, mean_grad):
    """Return grad - mean_grad in matching representation."""
    if grad is None or mean_grad is None:
        return grad
    if isinstance(grad, dict):
        return {k: grad[k].to(mean_grad[k].dtype) - mean_grad[k] for k in grad.keys()}
    if isinstance(grad, (list, tuple)):
        return [float(a) - float(b) for a, b in zip(grad, mean_grad)]
    return grad.to(mean_grad.dtype) - mean_grad


def center_gradients(
    cand_grad_map: Dict[int, object],
    ref_grad: object,
) -> Tuple[Dict[int, object], object, object]:
    """Mean-center candidate gradients and validation reference gradient:
        g_bar          = mean(g_i for valid i)
        g_i_centered   = g_i - g_bar
        g_val_centered = g_val - g_bar

    Strips out the common language-modeling direction shared across all NLL/SFT gradients.
    Returns ``(centered_cand_map, centered_ref_grad, g_bar)``.
    """
    valid_grads = [g for g in cand_grad_map.values() if g is not None]
    g_bar = compute_mean_gradient(valid_grads)
    if g_bar is None:
        return dict(cand_grad_map), ref_grad, None

    centered_cand = {
        gid: (subtract_gradient(g, g_bar) if g is not None else None)
        for gid, g in cand_grad_map.items()
    }
    centered_ref = subtract_gradient(ref_grad, g_bar) if ref_grad is not None else None
    return centered_cand, centered_ref, g_bar


def score_candidates_from_grads(
    cand_grad_map: Dict[int, object],
    ref_grad: object,
    center_grads: bool = False,
) -> Dict[int, Optional[float]]:
    """Compute cosine similarities cos(g_i, g_val) with optional mean-centering."""
    if center_grads:
        eff_cand, eff_ref, _ = center_gradients(cand_grad_map, ref_grad)
        already_norm = False
    else:
        eff_cand, eff_ref = cand_grad_map, ref_grad
        already_norm = False

    sims: Dict[int, Optional[float]] = {}
    for gid, g in eff_cand.items():
        if g is None or eff_ref is None:
            sims[gid] = None
        else:
            sims[gid] = compute_cosine_similarity(g, eff_ref, already_normalized=already_norm)
    return sims


def compute_cosine_similarity(grad1, grad2, already_normalized: bool = False, eps: float = 1e-12) -> float:
    """Compute cosine similarity between two gradients (either dicts of tensors or 1D tensors)."""
    import torch

    if grad1 is None or grad2 is None:
        return float("-inf")

    if isinstance(grad1, dict):
        dot = 0.0
        n1_sq = 0.0
        n2_sq = 0.0
        for name, g1 in grad1.items():
            if name not in grad2:
                continue
            g2 = grad2[name]
            g1f = g1.float().flatten()
            g2f = g2.float().flatten()
            dot += float(torch.dot(g1f, g2f).item())
            if not already_normalized:
                n1_sq += float(torch.dot(g1f, g1f).item())
                n2_sq += float(torch.dot(g2f, g2f).item())
        if already_normalized:
            return dot
        denom = math.sqrt(n1_sq) * math.sqrt(n2_sq)
        return dot / denom if denom > eps else 0.0

    g1f = grad1.float().flatten()
    g2f = grad2.float().flatten()
    dot = float(torch.dot(g1f, g2f).item())
    if already_normalized:
        return dot
    denom = float(torch.norm(g1f).item()) * float(torch.norm(g2f).item())
    return dot / denom if denom > eps else 0.0


def apply_learnability_gate(
    records: List[Dict],
    gate: str = "none",
) -> List[Dict]:
    """Apply RL learnability gating to candidate records.

    Each record is expected to contain:
      - ``group_id``: problem ID
      - ``similarity``: raw cosine similarity cos(g_i, g_val) (or None / -inf if invalid)
      - ``pass_rate`` (or ``accuracy``): empirical pass rate p_i in [0, 1]
      - ``valid`` (optional, default True): whether candidate gradient was valid

    Modes:
      - ``none``: ``score = similarity`` (invalid -> -inf)
      - ``filter_silent``: keep only problems with ``0 < p_i < 1`` (drop all-correct p_i=1
        and all-wrong p_i=0), then ``score = similarity``.
      - ``var_weight``: ``score = similarity * p_i * (1 - p_i)`` (invalid -> -inf).

    Returns a new list of records (with ``score`` populated), filtered if ``filter_silent``.
    """
    if gate not in {"none", "filter_silent", "var_weight"}:
        raise ValueError(f"Unsupported learnability_gate: {gate}")

    out: List[Dict] = []
    for rec in records:
        item = dict(rec)
        p_i = float(item.get("pass_rate", item.get("accuracy", 0.0)))
        sim_raw = item.get("similarity", None)
        valid = bool(item.get("valid", True)) and sim_raw is not None and math.isfinite(float(sim_raw))

        if gate == "filter_silent":
            if p_i <= 0.0 or p_i >= 1.0:
                continue
            item["score"] = float(sim_raw) if valid else float("-inf")
        elif gate == "var_weight":
            if not valid:
                item["score"] = float("-inf")
            else:
                item["score"] = float(sim_raw) * p_i * (1.0 - p_i)
        else:  # none
            item["score"] = float(sim_raw) if valid else float("-inf")

        out.append(item)

    return out


def select_top_k(
    records: List[Dict],
    top_k: Optional[int] = None,
    top_ratio: float = 0.25,
    gate: str = "none",
) -> List[Dict]:
    """Apply learnability gate, rank descending by ``score``, and return Top-K records."""
    gated = apply_learnability_gate(records, gate=gate)
    gated.sort(key=lambda r: (r["score"], -int(r.get("group_id", 0))), reverse=True)

    if top_k is None:
        # Top-25% of the gated pool (or original pool if none/var_weight)
        top_k = max(1, int(round(len(gated) * top_ratio))) if gated else 0
    return gated[:top_k]


# ---------------------------------------------------------------------------
# Pure-Python / Dependency-Free Correlation Metrics (Spearman & Pearson)
# ---------------------------------------------------------------------------

def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute average ranks (1-indexed) with exact tie handling."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def pearson_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient (returns NaN if fewer than 2 points or zero variance)."""
    assert len(x) == len(y)
    n = len(x)
    if n < 2:
        return float("nan")
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx == 0.0 or dy == 0.0:
        return float("nan")
    return num / (dx * dy)


def spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient with exact tie handling."""
    assert len(x) == len(y)
    if len(x) < 2:
        return float("nan")
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    return pearson_corr(rx, ry)


def _finite_aligned_pairs(
    scores_a: Dict[int, float],
    scores_b: Dict[int, float],
    group_ids: Optional[Iterable[int]] = None,
) -> Tuple[List[float], List[float]]:
    """Extract aligned finite (a, b) score pairs for shared group_ids."""
    keys = sorted(set(scores_a.keys()) & set(scores_b.keys())) if group_ids is None else list(group_ids)
    xs: List[float] = []
    ys: List[float] = []
    for gid in keys:
        if gid not in scores_a or gid not in scores_b:
            continue
        va, vb = scores_a[gid], scores_b[gid]
        if va is None or vb is None:
            continue
        if not (math.isfinite(va) and math.isfinite(vb)):
            continue
        xs.append(float(va))
        ys.append(float(vb))
    return xs, ys


def compute_stability_metrics(
    records_seed1: List[Dict],
    records_seed2: List[Dict],
    domain_map: Dict[int, str],
    gate: str = "none",
    top_ratio: float = 0.25,
    ref_scores: Optional[Dict[int, float]] = None,
) -> Dict[str, float]:
    """Compute all Day 1-2 stability & selection diagnostic metrics for one method combo."""
    gated1 = apply_learnability_gate(records_seed1, gate=gate)
    gated2 = apply_learnability_gate(records_seed2, gate=gate)

    map1 = {int(r["group_id"]): float(r["score"]) for r in gated1}
    map2 = {int(r["group_id"]): float(r["score"]) for r in gated2}

    xs, ys = _finite_aligned_pairs(map1, map2)
    global_spearman = spearman_corr(xs, ys)
    global_pearson = pearson_corr(xs, ys)

    # Domain-specific Spearman
    countdown_ids = [gid for gid, dom in domain_map.items() if "count" in dom.lower()]
    dapo_ids = [gid for gid, dom in domain_map.items() if "dapo" in dom.lower()]

    cx, cy = _finite_aligned_pairs(map1, map2, countdown_ids)
    dx, dy = _finite_aligned_pairs(map1, map2, dapo_ids)
    countdown_spearman = spearman_corr(cx, cy)
    dapo_spearman = spearman_corr(dx, dy)

    # Top-25% Countdown fraction
    top1 = select_top_k(records_seed1, top_ratio=top_ratio, gate=gate)
    top2 = select_top_k(records_seed2, top_ratio=top_ratio, gate=gate)

    def _countdown_frac(top_recs: List[Dict]) -> float:
        if not top_recs:
            return float("nan")
        n_cd = sum(1 for r in top_recs if "count" in domain_map.get(int(r["group_id"]), "").lower())
        return n_cd / float(len(top_recs))

    cd_frac_1 = _countdown_frac(top1)
    cd_frac_2 = _countdown_frac(top2)
    cd_frac_avg = (
        0.5 * (cd_frac_1 + cd_frac_2)
        if (math.isfinite(cd_frac_1) and math.isfinite(cd_frac_2))
        else float("nan")
    )

    metrics = {
        "n_valid_common": len(xs),
        "global_spearman": global_spearman,
        "global_pearson": global_pearson,
        "countdown_spearman": countdown_spearman,
        "dapo_spearman": dapo_spearman,
        "top25_countdown_frac_s1": cd_frac_1,
        "top25_countdown_frac_s2": cd_frac_2,
        "top25_countdown_frac_avg": cd_frac_avg,
    }

    if ref_scores is not None:
        rx1, ry1 = _finite_aligned_pairs(map1, ref_scores)
        rx2, ry2 = _finite_aligned_pairs(map2, ref_scores)
        sp_ref_1 = spearman_corr(rx1, ry1)
        sp_ref_2 = spearman_corr(rx2, ry2)
        metrics["ref_spearman_s1"] = sp_ref_1
        metrics["ref_spearman_s2"] = sp_ref_2
        metrics["ref_spearman_avg"] = (
            0.5 * (sp_ref_1 + sp_ref_2)
            if (math.isfinite(sp_ref_1) and math.isfinite(sp_ref_2))
            else float("nan")
        )

    return metrics
