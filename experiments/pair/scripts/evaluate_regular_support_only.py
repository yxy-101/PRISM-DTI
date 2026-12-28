"""Fit lightweight controls on verified regular splits without GPU."""

import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_cold_scaffold_score_support import features, keys, read, sha
from evaluate_cold_scaffold_support_only import DATASETS, load_support


def rank_scores(support):
    pos = support[features[2]].to_numpy()
    neg = support[features[3]].to_numpy()
    return {"positive_similarity": pos, "similarity_difference": pos - neg}


def quotas_for(test):
    counts = test.groupby("target_id").size()
    quotas = counts // 20
    remaining = ceil(len(test) / 20) - quotas.sum()
    order = (counts % 20).sort_values(ascending=False, kind="stable")
    quotas.loc[order.index[:remaining]] += 1
    return quotas


def measure(test, scores, quotas, probabilities=None):
    labels = test.label.to_numpy()
    ranked = test.assign(score=scores).sort_values(
        ["score", "target_id", "drug_id"], ascending=[False, True, True])
    budget = int(quotas.sum())
    by_target = ranked.groupby("target_id").cumcount() < ranked.target_id.map(quotas)
    result = dict(aupr=float(average_precision_score(labels, scores)),
                  global_hits=int(ranked.label.head(budget).sum()),
                  target_quota_hits=int(ranked.loc[by_target].label.sum()))
    if probabilities is not None:
        result.update(brier=float(brier_score_loss(labels, probabilities)),
                      hcfp=int(np.sum((labels == 0) & (probabilities >= .8))),
                      recall=float(np.sum((labels == 1) & (probabilities >= .5)) / labels.sum()))
    return result


def analyze(dataset, output):
    bank = Path("outputs/chemical_support_features_v2") / dataset
    manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
    if not (manifest["training_reference_only"] and manifest["training_queries_exclude_same_drug_within_target"]
            and not manifest["validation_test_labels_used_for_features"]):
        raise ValueError(f"Unverified data protocol for {dataset}")
    splits, support = {}, {}
    for stage in ("train", "valid", "test"):
        split_path = Path("data/processed") / f"{dataset}_{stage}.csv"
        cache = bank / f"{stage}_support.csv"
        if sha(split_path) != manifest["input_sha256"][stage] or sha(cache) != manifest["output_sha256"][cache.name]:
            raise ValueError(f"Cached split or support hash mismatch for {dataset}/{stage}")
        splits[stage] = read(split_path)[keys]
        support[stage] = load_support(cache, splits[stage])

    train, valid, test = (splits[s] for s in ("train", "valid", "test"))
    fit = support["train"].copy()
    y = train.label
    groups = train.groupby("target_id").label
    positives = groups.transform("sum")
    counts = groups.transform("size")
    smooth = manifest["smoothing"]
    if not np.allclose(fit[features[0]], (positives + smooth * y.mean()) / (counts + smooth),
                       atol=1e-7, rtol=0):
        raise ValueError(f"Cached prior does not match {dataset} train labels")
    global_loo = (y.sum() - y) / (len(y) - 1)
    fit[features[0]] = (positives - y + smooth * global_loo) / (counts - 1 + smooth)
    fit[features[1]] = np.log1p(counts - 1)
    classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    classifier.fit(fit, y)
    if classifier[-1].n_iter_.max() >= 1000:
        raise RuntimeError(f"Logistic regression did not converge for {dataset}")
    evaluations, exports = {}, {}
    quotas = quotas_for(test)
    train_only_lr = classifier.predict_proba(support["test"])[:, 1]
    evaluations["support_lr"] = measure(test, train_only_lr, quotas, train_only_lr)
    exports["support_lr"] = train_only_lr
    valid_rank = rank_scores(support["valid"])
    for name, scores in rank_scores(support["test"]).items():
        evaluations[name] = measure(test, scores, quotas)
        # This secondary analysis maps similarity to a probability. Ranking
        # is still evaluated using the original score.
        calibration = LogisticRegression(C=1.0, max_iter=1000)
        calibration.fit(valid_rank[name][:, None], valid.label)
        evaluations[name]["validation_mapping_slope"] = float(calibration.coef_[0, 0])
        if calibration.coef_[0, 0] <= 0:
            raise ValueError(f"Nonpositive validation mapping for {dataset}/{name}")
        probabilities = calibration.predict_proba(scores[:, None])[:, 1]
        calibrated = measure(test, scores, quotas, probabilities)
        evaluations[name]["validation_mapped"] = {k: calibrated[k] for k in ("brier", "hcfp", "recall")}
        exports[name] = scores
        exports[name + "_validation_probability"] = probabilities
    test.assign(**exports, target_quota=test.target_id.map(quotas)).to_csv(
        output / f"{dataset}_test_lightweight.csv", index=False)
    return dict(test=len(test), positives=int(test.label.sum()), budget=int(quotas.sum()),
                active_targets=int((quotas > 0).sum()), input_sha256=manifest["input_sha256"],
                support_sha256=manifest["output_sha256"], methods=evaluations)


def cold_complementarity(summary_path):
    original = json.loads(summary_path.read_text(encoding="utf-8"))
    results = {}
    for name, dataset in original["datasets"].items():
        rows = []
        for seed, row in dataset["seeds"].items():
            selection = row["selection_diagnostics"]
            only_pair = selection["pair_only"]["hits"]
            only_lr = selection["lr_only"]["hits"]
            common = row["methods"]["pair"]["hits"] - only_pair
            assert common == row["methods"]["support_lr"]["hits"] - only_lr
            rows.append(dict(seed=int(seed), shared_candidates=selection["shared"],
                             shared_positive_hits=common, pair_only_positive_hits=only_pair,
                             lr_only_positive_hits=only_lr))
        mean = {key: float(np.mean([row[key] for row in rows]))
                for key in rows[0] if key != "seed"}
        results[name] = dict(budget=dataset["budget"], per_seed=rows, mean=mean,
                             target_diagnostic=dataset["lr_diagnostics"],
                             precision_contrast=dataset["pair_minus"]["support_lr"])
    return dict(source_sha256=sha(summary_path), datasets=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    result = {name: analyze(name, output) for name in DATASETS}
    (output / "regular_lightweight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not Path("outputs/support_only_lr_diagnostics_20261204/summary.json").exists():
        print("Standard-split evaluation complete. Optional scaffold summary unavailable.")
        return
    cold = cold_complementarity(Path("outputs/support_only_lr_diagnostics_20261204/summary.json"))
    (output / "cold_complementarity.json").write_text(json.dumps(cold, indent=2), encoding="utf-8")
    print(json.dumps({
        "regular": {name: row["methods"] for name, row in result.items()},
        "cold": {name: row["mean"] for name, row in cold["datasets"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
