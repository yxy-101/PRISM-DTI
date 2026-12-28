#!/usr/bin/env python
"""Evaluate locked three-arm chemical-support test predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from src.utils.metrics import auprc, auroc, brier_score, ece

DATASETS = ("bindingdb", "biosnap", "davis", "kiba")
ARMS = ("base", "chemical_support", "permuted_support")
SEEDS = (7, 42, 2024)


def prediction_path(root: Path, dataset: str, arm: str, seed: int) -> Path:
    return root / f"chemical_support_{dataset}_{arm}_seed{seed}_test.csv"


def metric_set(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    labels = labels.astype(int)
    scores = scores.astype(float)
    positives = max(1, int(labels.sum()))
    negatives = max(1, int((labels == 0).sum()))
    high_fp = int(((labels == 0) & (scores >= 0.8)).sum())
    recall = float(((labels == 1) & (scores >= 0.5)).sum()) / positives
    result = {
        "auroc": float(auroc(labels.tolist(), scores.tolist())),
        "aupr": float(auprc(labels.tolist(), scores.tolist())),
        "brier": float(brier_score(labels.tolist(), scores.tolist())),
        "ece": float(ece(labels.tolist(), scores.tolist(), n_bins=10)),
        "hcfp_count_at_0.8": high_fp,
        "hcfp_rate_among_negatives_at_0.8": high_fp / negatives,
        "recall_at_0.5": recall,
    }
    for fraction in (0.01, 0.05, 0.10):
        n_top = max(1, int(math.ceil(len(scores) * fraction)))
        top = np.argpartition(scores, -n_top)[-n_top:]
        result[f"precision_at_{int(fraction * 100)}pct"] = float(labels[top].mean())
        result[f"hits_at_{int(fraction * 100)}pct"] = int(labels[top].sum())
    return result


def bootstrap_metric_set(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Compute only the paired-bootstrap endpoints, using vectorized operations."""
    labels = labels.astype(np.int8, copy=False)
    scores = scores.astype(float, copy=False)
    n = len(labels)
    positives = int(labels.sum())
    negatives = n - positives

    # Average precision with ties grouped at their threshold, matching auprc().
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)
    group_ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), n - 1]
    group_tp = np.diff(np.r_[0, cumulative_tp[group_ends]])
    precision_at_end = cumulative_tp[group_ends] / (group_ends + 1)
    ap = float(np.sum(precision_at_end * group_tp) / positives) if positives else float("nan")

    hcfp = int(np.count_nonzero((labels == 0) & (scores >= 0.8)))
    top_n = max(1, int(math.ceil(n * 0.05)))
    top = np.argpartition(scores, -top_n)[-top_n:]
    return {
        "aupr": ap,
        "brier": float(np.mean(np.square(scores - labels))),
        "hcfp_rate_among_negatives_at_0.8": hcfp / negatives if negatives else float("nan"),
        "recall_at_0.5": float(np.count_nonzero((labels == 1) & (scores >= 0.5))) / positives if positives else float("nan"),
        "precision_at_5pct": float(labels[top].mean()),
    }


def paired_bootstrap(
    labels: np.ndarray,
    targets: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> Dict[str, List[float]]:
    unique = np.unique(targets)
    indices = {target: np.flatnonzero(targets == target) for target in unique}
    keys = ("aupr", "brier", "hcfp_rate_among_negatives_at_0.8", "recall_at_0.5", "precision_at_5pct")
    draws = {key: [] for key in keys}
    for _ in range(iterations):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([indices[target] for target in chosen])
        first = bootstrap_metric_set(labels[rows], score_a[rows])
        second = bootstrap_metric_set(labels[rows], score_b[rows])
        for key in keys:
            # Positive values favour branch A; lower Brier/HCFP rate are better.
            delta = second[key] - first[key] if key in {"brier", "hcfp_rate_among_negatives_at_0.8"} else first[key] - second[key]
            draws[key].append(float(delta))
    return {key: [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))] for key, values in draws.items()}


def load_prediction(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"drug_id", "target_id", "label", "p_raw"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")
    for column in ("p_raw", "p_pair"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["label"] = frame["label"].astype(int)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    metric_rows: List[Dict] = []
    contrast_rows: List[Dict] = []

    for dataset in DATASETS:
        for seed in SEEDS:
            frames = {
                arm: load_prediction(prediction_path(args.prediction_dir, dataset, arm, seed))
                for arm in ARMS
            }
            reference = frames["base"][["drug_id", "target_id", "label"]].reset_index(drop=True)
            for arm, frame in frames.items():
                keys = frame[["drug_id", "target_id", "label"]].reset_index(drop=True)
                if not reference.equals(keys):
                    raise ValueError(f"Pair/label order mismatch: {dataset}/{seed}/{arm}")

            arrays = {}
            for arm, frame in frames.items():
                arrays[(arm, "raw")] = frame["p_raw"].to_numpy(float)
                metric_rows.append({"dataset": dataset, "seed": seed, "arm": arm, "branch": "raw", **metric_set(reference.label.to_numpy(), arrays[(arm, "raw")])})
                if arm != "base":
                    if "p_pair" not in frame:
                        raise ValueError(f"Missing p_pair for {dataset}/{seed}/{arm}")
                    arrays[(arm, "pair")] = frame["p_pair"].to_numpy(float)
                    metric_rows.append({"dataset": dataset, "seed": seed, "arm": arm, "branch": "pair", **metric_set(reference.label.to_numpy(), arrays[(arm, "pair")])})

            labels = reference.label.to_numpy(int)
            targets = reference.target_id.astype(str).to_numpy()
            comparisons = (
                ("real_pair_vs_permuted_pair", arrays[("chemical_support", "pair")], arrays[("permuted_support", "pair")]),
                ("real_pair_vs_own_raw", arrays[("chemical_support", "pair")], arrays[("chemical_support", "raw")]),
                ("adapted_raw_vs_base_raw", arrays[("chemical_support", "raw")], arrays[("base", "raw")]),
            )
            for comparison, first, second in comparisons:
                point_a, point_b = metric_set(labels, first), metric_set(labels, second)
                intervals = paired_bootstrap(labels, targets, first, second, args.bootstrap, rng)
                for metric, ci in intervals.items():
                    if metric in {"brier", "hcfp_rate_among_negatives_at_0.8"}:
                        delta = point_b[metric] - point_a[metric]
                    else:
                        delta = point_a[metric] - point_b[metric]
                    contrast_rows.append({
                        "dataset": dataset,
                        "seed": seed,
                        "comparison": comparison,
                        "metric": metric,
                        "delta_favouring_first": delta,
                        "cluster_bootstrap_ci95_low": ci[0],
                        "cluster_bootstrap_ci95_high": ci[1],
                        "bootstrap_replicates": args.bootstrap,
                        "cluster": "target_id",
                    })

    pd.DataFrame(metric_rows).to_csv(args.output_dir / "metrics_by_dataset_seed_arm_branch.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(args.output_dir / "paired_target_cluster_bootstrap.csv", index=False)
    manifest = {
        "datasets": DATASETS,
        "seeds": SEEDS,
        "arms": ARMS,
        "test_predictions_used_after_training_complete": True,
        "bootstrap_replicates": args.bootstrap,
        "bootstrap_cluster": "target_id",
        "delta_convention": "positive favours the first branch; Brier and HCFP-rate use the opposite raw subtraction",
        "independent_confirmation": False,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "metric_rows": len(metric_rows), "contrast_rows": len(contrast_rows), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
