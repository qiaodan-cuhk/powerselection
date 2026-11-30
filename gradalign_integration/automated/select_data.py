#!/usr/bin/env python3
"""Drop-in replacement for GradAlign/automated/select_data.py.

Preserves all original selection modes (sim, simacc, acc, accgreedy, align, negsim, rand)
and adds ``--learnability_gate {none, filter_silent, var_weight}`` (default: ``none``).
"""

import argparse
import json
import math
import os
import random
from typing import Dict, List, Optional, Set, Tuple

import datasets as hfds  # type: ignore[import-not-found]

from config import get_dataset_dir, get_response_dir


def _read_similarity_map(sim_jsonl_path: str) -> Dict[int, Optional[float]]:
    sim_map: Dict[int, Optional[float]] = {}
    with open(sim_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if "group_id" in obj and "similarity" in obj:
                try:
                    gid = int(obj["group_id"])
                except (TypeError, ValueError):
                    continue
                raw_sim = obj["similarity"]
                if raw_sim is None:
                    sim_map[gid] = None
                else:
                    try:
                        val = float(raw_sim)
                        sim_map[gid] = val if math.isfinite(val) else None
                    except (TypeError, ValueError):
                        sim_map[gid] = None
    return sim_map


def _read_acc_map(acc_jsonl_path: str) -> Dict[int, float]:
    acc: Dict[int, float] = {}
    with open(acc_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if "group_id" in obj and "accuracy" in obj:
                try:
                    gid = int(obj["group_id"])
                    a = float(obj["accuracy"])
                except (TypeError, ValueError):
                    continue
                acc[gid] = a
    return acc


def _write_selected(dataset_train_path: str, selected_ids: Set[int], out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    out_jsonl = os.path.join(out_dir, "train.jsonl")
    selected: List[Dict] = []
    with open(dataset_train_path, "r", encoding="utf-8") as f_in, open(out_jsonl, "w", encoding="utf-8") as f_out:
        for line in f_in:
            obj = json.loads(line)
            idx = obj["extra_info"]["index"]
            if idx in selected_ids:
                selected.append(obj)
                f_out.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out_parquet = out_jsonl.replace(".jsonl", ".parquet")
    if selected:
        hfds.Dataset.from_list(selected).to_parquet(out_parquet)
    return out_jsonl, out_parquet


def select_by_similarity(
    dataset_dir: str,
    parts_root: str,
    top_n: int,
    output_dir: str,
    filename: str,
    neg: bool = False,
    learnability_gate: str = "none",
) -> None:
    """Rank candidates by similarity with optional RL learnability gate.

    - ``none``: original GradAlign behavior (rank by cos(g_i, g_val); invalid -> -inf).
    - ``filter_silent``: drop all-correct (p_i = 1) and all-wrong (p_i = 0) before ranking.
    - ``var_weight``: score_i = cos(g_i, g_val) * p_i * (1 - p_i).
    """
    sim_path = os.path.join(parts_root, filename)
    assert os.path.isfile(sim_path), f"Similarity file not found: {sim_path}"
    sim_map = _read_similarity_map(sim_path)

    acc_map: Dict[int, float] = {}
    if learnability_gate in {"filter_silent", "var_weight"}:
        acc_path = os.path.join(parts_root, "accuracy_by_problem.jsonl")
        assert os.path.isfile(acc_path), f"Accuracy file required for learnability_gate={learnability_gate}: {acc_path}"
        acc_map = _read_acc_map(acc_path)

    pairs: List[Tuple[int, float]] = []
    for gid, sim in sim_map.items():
        if learnability_gate == "filter_silent":
            if gid not in acc_map:
                continue
            p_i = acc_map[gid]
            if p_i <= 0.0 or p_i >= 1.0:
                continue
            score = sim if sim is not None else float("-inf")
        elif learnability_gate == "var_weight":
            if gid not in acc_map:
                continue
            p_i = acc_map[gid]
            score = (sim * p_i * (1.0 - p_i)) if sim is not None else float("-inf")
        else:  # none
            score = sim if sim is not None else float("-inf")
        pairs.append((gid, score))

    pairs.sort(key=lambda x: x[1], reverse=not neg)
    if top_n > len(pairs):
        print(f"Warning: requested {top_n} but only {len(pairs)} available after gate={learnability_gate}; selecting all.")
        top_n = len(pairs)
    print(f"[gate={learnability_gate}] Boundary scores:", [x[1] for x in pairs[max(0, top_n - 10) : top_n]])
    selected_ids = {gid for gid, _ in pairs[:top_n]}
    dataset_train = os.path.join(dataset_dir, "train.jsonl")
    print("Selected", len(selected_ids))
    _write_selected(dataset_train, selected_ids, output_dir)


def select_by_accuracy(
    dataset_dir: str,
    parts_root: str,
    n: int,
    acc_low: float,
    acc_high: float,
    output_dir: str,
    lim: Optional[int] = None,
) -> None:
    acc_path = os.path.join(parts_root, "accuracy_by_problem.jsonl")
    assert os.path.isfile(acc_path), f"Accuracy file not found: {acc_path}"
    acc_map = _read_acc_map(acc_path)
    pool = [gid for gid, a in acc_map.items() if acc_low <= a <= acc_high and (lim is None or gid < int(lim))]
    if not pool:
        raise SystemExit("No group_ids satisfy the accuracy constraints")
    if n > len(pool):
        print(f"Warning: requested {n} but only {len(pool)} available; selecting all.")
        n = len(pool)
    selected_ids = set(random.sample(pool, n))
    dataset_train = os.path.join(dataset_dir, "train.jsonl")
    print("Selected", len(selected_ids))
    _write_selected(dataset_train, selected_ids, output_dir)


def select_by_simacc(dataset_dir: str, parts_root: str, n: int, output_dir: str, filename: str) -> None:
    select_by_similarity(dataset_dir, parts_root, n, output_dir, filename, neg=False, learnability_gate="var_weight")


def select_by_accgreedy(dataset_dir: str, parts_root: str, n: int, output_dir: str) -> None:
    acc_path = os.path.join(parts_root, "accuracy_by_problem.jsonl")
    assert os.path.isfile(acc_path), f"Accuracy file not found: {acc_path}"
    acc_map = _read_acc_map(acc_path)
    if not acc_map:
        raise SystemExit("No accuracy records found for accgreedy selection")
    ordered = sorted(acc_map.items(), key=lambda kv: abs(kv[1] - 0.5))
    if n > len(ordered):
        n = len(ordered)
    selected_ids = {gid for gid, _ in ordered[:n]}
    dataset_train = os.path.join(dataset_dir, "train.jsonl")
    print("Selected", len(selected_ids))
    _write_selected(dataset_train, selected_ids, output_dir)


def select_random(dataset_dir: str, n: int, output_dir: str, max_num: Optional[int] = None) -> None:
    total = 0
    with open(os.path.join(dataset_dir, "train.jsonl"), "r", encoding="utf-8") as f:
        for _ in f:
            total += 1
            if max_num is not None and total >= int(max_num):
                break
    if n > total:
        n = total
    selected_indices = set(sorted(random.sample(range(total), n)))
    print("Selected", len(selected_indices))
    _write_selected(os.path.join(dataset_dir, "train.jsonl"), selected_indices, output_dir)


def main():
    parser = argparse.ArgumentParser(description="Unified data selector by similarity/accuracy/random + learnability gate")
    parser.add_argument("--mode", required=True, choices=["sim", "acc", "rand", "simacc", "accgreedy", "align", "negsim"])
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--acc_low", type=float, default=0.2)
    parser.add_argument("--acc_high", type=float, default=0.8)
    parser.add_argument("--lim", type=int, default=None)
    parser.add_argument("--similarity_filename", type=str, default="similarity_results_aggregated.jsonl")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--parts_root", type=str, default=None)
    parser.add_argument(
        "--learnability_gate",
        type=str,
        default="none",
        choices=["none", "filter_silent", "var_weight"],
        help="RL learnability gating applied to similarity ranking (default: none = original baseline)",
    )

    args = parser.parse_args()
    dataset_dir = get_dataset_dir(args.dataset, args.model)

    if args.output_dir is None:
        selected_root = os.path.join(dataset_dir, "selected", args.model)
        gate_suffix = f"_{args.learnability_gate}" if args.learnability_gate != "none" else ""
        subdir = f"{args.mode}{gate_suffix}_{args.n}"
        output_dir = os.path.join(selected_root, subdir)
    else:
        output_dir = args.output_dir

    parts_root = None
    if args.mode in {"sim", "acc", "simacc", "accgreedy", "align", "negsim"}:
        parts_root = args.parts_root or (get_response_dir(args.dataset, args.model) + "_split")
        if not os.path.isdir(parts_root):
            raise SystemExit(f"Parts root not found: {parts_root}")

    if args.mode in {"sim", "align", "negsim"}:
        assert parts_root is not None
        select_by_similarity(
            dataset_dir,
            parts_root,
            int(args.n),
            output_dir,
            args.similarity_filename,
            neg=(args.mode == "negsim"),
            learnability_gate=args.learnability_gate,
        )
    elif args.mode == "simacc":
        assert parts_root is not None
        select_by_simacc(dataset_dir, parts_root, int(args.n), output_dir, args.similarity_filename)
    elif args.mode == "acc":
        assert parts_root is not None
        select_by_accuracy(dataset_dir, parts_root, int(args.n), float(args.acc_low), float(args.acc_high), output_dir, lim=args.lim)
    elif args.mode == "accgreedy":
        assert parts_root is not None
        select_by_accgreedy(dataset_dir, parts_root, int(args.n), output_dir)
    else:
        select_random(dataset_dir, int(args.n), output_dir, max_num=args.lim)

    print(f"Selection complete. Output: {output_dir}")


if __name__ == "__main__":
    main()
