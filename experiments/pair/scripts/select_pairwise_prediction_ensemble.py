"""Select one convex prediction blend on validation and apply it to test."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a two-model ensemble without test-set tuning."
    )
    parser.add_argument("--model-a-valid", required=True)
    parser.add_argument("--model-a-test", required=True)
    parser.add_argument("--model-b-valid", required=True)
    parser.add_argument("--model-b-test", required=True)
    parser.add_argument("--valid-output", required=True)
    parser.add_argument("--test-output", required=True)
    parser.add_argument("--metric", choices=("auc", "aupr"), default="auc")
    parser.add_argument("--grid-step", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.grid_step <= 1.0:
        raise ValueError("--grid-step must be in (0, 1].")
    a_valid = pd.read_csv(args.model_a_valid)
    a_test = pd.read_csv(args.model_a_test)
    b_valid = pd.read_csv(args.model_b_valid)
    b_test = pd.read_csv(args.model_b_test)
    validate_alignment(a_valid, b_valid, "valid")
    validate_alignment(a_test, b_test, "test")

    weights = np.arange(0.0, 1.0 + args.grid_step / 2.0, args.grid_step)
    scored = [
        (
            float(weight),
            score_predictions(
                a_valid["label"],
                blend(a_valid["p_raw"], b_valid["p_raw"], float(weight)),
                args.metric,
            ),
        )
        for weight in weights
    ]
    best_weight, best_score = max(scored, key=lambda row: (row[1], -abs(row[0] - 0.5)))
    valid_output = build_blend(a_valid, b_valid, best_weight)
    test_output = build_blend(a_test, b_test, best_weight)
    write_output(valid_output, args.valid_output)
    write_output(test_output, args.test_output)

    print(
        {
            "selection_split": "valid",
            "selection_metric": args.metric,
            "weight_model_a": best_weight,
            "weight_model_b": 1.0 - best_weight,
            "valid_selection_score": best_score,
            "valid_raw_auc": roc_auc_score(
                valid_output["label"], valid_output["p_raw"]
            ),
            "valid_raw_aupr": average_precision_score(
                valid_output["label"], valid_output["p_raw"]
            ),
            "test_raw_auc": roc_auc_score(
                test_output["label"], test_output["p_raw"]
            ),
            "test_raw_aupr": average_precision_score(
                test_output["label"], test_output["p_raw"]
            ),
        }
    )


def validate_alignment(a: pd.DataFrame, b: pd.DataFrame, split: str) -> None:
    required = {"drug_id", "target_id", "label", "p_raw", "p_do"}
    for name, frame in (("model_a", a), ("model_b", b)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError("%s %s missing %s" % (split, name, sorted(missing)))
    if len(a) != len(b):
        raise ValueError("%s row counts do not match." % split)
    for column in ("drug_id", "target_id", "label"):
        if not a[column].astype(str).equals(b[column].astype(str)):
            raise ValueError("%s alignment mismatch in %s." % (split, column))


def build_blend(
    a: pd.DataFrame,
    b: pd.DataFrame,
    weight_a: float,
) -> pd.DataFrame:
    result = a.copy()
    for column in ("p_raw", "p_do", "u_raw", "u_do"):
        if column in a and column in b:
            result[column] = blend(a[column], b[column], weight_a)
    result["pcs"] = result["p_raw"] - result["p_do"]
    return result


def blend(a: Iterable[float], b: Iterable[float], weight_a: float):
    return weight_a * np.asarray(a, dtype=float) + (
        1.0 - weight_a
    ) * np.asarray(b, dtype=float)


def score_predictions(labels, scores, metric: str) -> float:
    if metric == "auc":
        return float(roc_auc_score(labels, scores))
    return float(average_precision_score(labels, scores))


def write_output(frame: pd.DataFrame, output: str) -> None:
    path = Path(output)
    if path.exists():
        raise FileExistsError("Refusing to overwrite: %s" % path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    main()
