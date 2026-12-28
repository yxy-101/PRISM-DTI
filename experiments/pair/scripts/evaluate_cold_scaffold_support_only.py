"""Compare frozen cold-scaffold predictions with support-only CPU baselines."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_cold_scaffold_score_support import features, ids, keys, read, root, seeds, sha


DATASETS = ("bindingdb", "biosnap", "davis", "kiba")
BASELINES = ("positive_similarity", "similarity_difference", "support_lr")
METHODS = ("raw", "permuted_pair", "pair", *BASELINES)
EXPECTED_BUDGETS = dict(zip(DATASETS, (464, 280, 310, 1222)))


def load_support(path, split):
    side = read(path)
    joined = split[ids].merge(side[ids + features], on=ids, validate="one_to_one")
    if not joined[ids].equals(split[ids]) or not np.isfinite(joined[features]).to_numpy().all():
        raise ValueError(f"Incomplete or invalid support file: {path}")
    return joined[features].copy()


def compare_selections(scored, pair_index, lr_index, support, quotas):
    pair_only = pair_index.difference(lr_index)
    lr_only = lr_index.difference(pair_index)
    if len(pair_only) != len(lr_only):
        raise ValueError("Discordant selection sizes differ at the same screening budget")

    def describe(index):
        rows = scored.loc[index]
        similarities = support.loc[index, [features[2], features[3]]]
        pos = similarities[features[2]]
        neg = similarities[features[3]]
        return dict(count=len(rows), hits=int(rows.label.sum()),
                    positive_similarity_mean=float(pos.mean()) if len(rows) else None,
                    negative_similarity_mean=float(neg.mean()) if len(rows) else None,
                    similarity_difference_mean=float((pos - neg).mean()) if len(rows) else None)

    a = scored.loc[pair_only].groupby("target_id").label.sum().reindex(quotas, fill_value=0)
    b = scored.loc[lr_only].groupby("target_id").label.sum().reindex(quotas, fill_value=0)
    hit_delta = a - b
    return dict(shared=len(pair_index.intersection(lr_index)),
                pair_only=describe(pair_only), lr_only=describe(lr_only),
                pair_wins=int((hit_delta > 0).sum()), lr_wins=int((hit_delta < 0).sum()),
                tied_active_targets=int(((hit_delta == 0)
                                         & (np.array(list(quotas.values())) > 0)).sum()),
                gains=int(hit_delta.clip(lower=0).sum()),
                losses=int(-hit_delta.clip(upper=0).sum())), hit_delta


def evaluate(dataset, explain_lr=False):
    support_root = (Path("outputs/chemical_support_features_v2/bindingdb_cold_scaffold")
                    if dataset == "bindingdb" else root / dataset / "real")
    paths = {p: Path("data/processed") / f"{dataset}_cold_scaffold_{p}.csv"
             for p in ("train", "valid", "test")}
    split_hashes = {str(path): sha(path) for path in paths.values()}
    train, test = (read(paths[p])[keys] for p in ("train", "test"))
    support_paths = {p: support_root / f"{p}_support.csv" for p in ("train", "test")}
    support_hashes = {f"real/{p}": sha(path) for p, path in support_paths.items()}
    x_train, x_test = (load_support(support_paths[p], split)
                       for p, split in (("train", train), ("test", test)))

    labels = train.label
    by_target = train.groupby("target_id").label
    positives = by_target.transform("sum")
    counts = by_target.transform("size")
    smoothing = 20
    full_prior = (positives + smoothing * labels.mean()) / (counts + smoothing)
    if not np.allclose(x_train[features[0]], full_prior, atol=1e-7, rtol=0):
        raise ValueError(f"Cached prior formula does not match for {dataset}")
    # The support cache already excludes the query drug from neighbour searches.
    loo_global = (labels.sum() - labels) / (len(labels) - 1)
    x_train[features[0]] = (positives - labels + smoothing * loo_global) / (counts - 1 + smoothing)
    x_train[features[1]] = np.log1p(counts - 1)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    lr.fit(x_train, labels)
    if lr[-1].n_iter_.max() >= 1000:
        raise RuntimeError(f"Logistic regression failed to converge for {dataset}")
    baseline_scores = {
        "positive_similarity": x_test[features[2]].to_numpy(),
        "similarity_difference": (x_test[features[2]] - x_test[features[3]]).to_numpy(),
        "support_lr": lr.predict_proba(x_test)[:, 1],
    }

    eligible = test.target_id.isin(train.target_id)
    candidates = test.loc[eligible].copy()
    groups = sorted(candidates.groupby("target_id").groups.items())
    budget = math.ceil(len(candidates) / 20)
    quotas = {target: len(index) // 20 for target, index in groups}
    priority = sorted(groups, key=lambda group: (-(len(group[1]) % 20), group[0]))
    for target, _ in priority[:budget - sum(quotas.values())]:
        quotas[target] += 1
    if sum(quotas.values()) != budget or budget != EXPECTED_BUDGETS[dataset]:
        raise ValueError(f"Screening budget does not match the archived evaluation for {dataset}")

    by_seed = {}
    differences = []
    target_deltas = []
    for seed in seeds:
        run = (Path(f"outputs/cpu_reference_pair_seed{seed}") if dataset == "bindingdb"
               else root / "pair_eval" / f"{dataset}_seed{seed}")
        manifest = json.loads((run / "manifest.json").read_text())
        cache = manifest["cache"]
        pred_path = run / "test_predictions.csv"
        pred = read(pred_path)
        if (manifest["status"] != "complete" or cache["seed"] != seed
                or cache["dataset"] != f"{dataset}_cold_scaffold"
                or any(cache["split_hashes"][p] != h for p, h in split_hashes.items())
                or manifest["support_hashes"]["real/test"] != support_hashes["real/test"]
                or not pred[keys].equals(test)):
            raise ValueError(f"Prediction provenance mismatch: {run}")
        scores = dict(raw=pred.p_raw.to_numpy(), permuted_pair=pred.p_permuted.to_numpy(),
                      pair=pred.p_real.to_numpy(), **baseline_scores)
        if any(not np.isfinite(score).all() for score in scores.values()):
            raise ValueError(f"Invalid prediction values: {run}")
        scored = candidates.assign(**{method: score[eligible] for method, score in scores.items()})
        selected = {}
        selections = {}
        for method in METHODS:
            ranked = scored.sort_values(
                ["target_id", method, "drug_id"], ascending=[True, False, True]
            )
            within_quota = ranked.groupby("target_id").cumcount() < ranked.target_id.map(quotas)
            if explain_lr and method in ("pair", "support_lr"):
                selections[method] = ranked.index[within_quota]
            selected[method] = (
                ranked.loc[within_quota].groupby("target_id").label.sum()
                .reindex(quotas, fill_value=0).to_numpy()
            )
        differences.append([selected["pair"] - selected[method] for method in BASELINES])
        by_seed[seed] = {
            "predictions_sha256": sha(pred_path),
            "methods": {
                method: dict(hits=int(counts.sum()), precision=float(counts.sum() / budget),
                             eligible_aupr=float(average_precision_score(candidates.label,
                                                                        scores[method][eligible])))
                for method, counts in selected.items()
            },
        }
        if explain_lr:
            diagnostic, target_delta = compare_selections(
                scored, selections["pair"], selections["support_lr"], x_test, quotas
            )
            by_seed[seed]["selection_diagnostics"] = diagnostic
            target_deltas.append(target_delta.to_numpy())

    delta = np.mean(differences, axis=0)
    quotas_in_order = np.array(list(quotas.values()))
    rng = np.random.default_rng(20261204)
    blocks = []
    for _ in range(20):
        draw = rng.integers(len(groups), size=(500, len(groups)))
        denominator = quotas_in_order[draw].sum(axis=1)
        if not denominator.all():
            raise ValueError(f"Empty bootstrap budget for {dataset}")
        blocks.append(100 * delta[:, draw].sum(axis=2) / denominator)
    draws = np.concatenate(blocks, axis=1)
    tail = 0.025 / (len(DATASETS) * len(BASELINES))
    contrasts = {
        method: dict(hits=float(values.sum()), precision_pp=float(100 * values.sum() / budget),
                     adjusted_95_pp=np.quantile(draws[i], [tail, 1 - tail]).tolist())
        for i, (method, values) in enumerate(zip(BASELINES, delta))
    }
    result = dict(budget=budget, eligible=len(candidates), train_pairs=len(train),
                  split_sha256=split_hashes, support_sha256=support_hashes,
                  seeds=by_seed, pair_minus=contrasts)
    if explain_lr:
        target_delta = np.sum(target_deltas, axis=0)
        lr_advantage = np.sort(-target_delta[target_delta < 0])[::-1]
        result["lr_diagnostics"] = dict(
            active_targets=int((quotas_in_order > 0).sum()),
            pair_wins=int((target_delta > 0).sum()), lr_wins=int((target_delta < 0).sum()),
            tied_active_targets=int(((target_delta == 0) & (quotas_in_order > 0)).sum()),
            lr_gross_advantage=int(lr_advantage.sum()),
            pair_gross_advantage=int(target_delta[target_delta > 0].sum()),
            top_five_lr_advantage=int(lr_advantage[:5].sum()),
            descriptive_unadjusted_95_pp=np.quantile(draws[BASELINES.index("support_lr")],
                                                     [0.025, 0.975]).tolist())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--explain-lr", action="store_true",
                        help="Decompose Pair versus support LR in BindingDB and KIBA")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    result = {"protocol": "cold scaffold, train-seen targets, original 5% target quotas; "
              "train-only LOO prior and count for support LR; 10000 paired target draws, "
              "Bonferroni across 12 Pair versus lightweight comparisons",
              "datasets": {}}
    for dataset in (("bindingdb", "kiba") if args.explain_lr else DATASETS):
        row = evaluate(dataset, explain_lr=args.explain_lr)
        result["datasets"][dataset] = row
        print(dataset, row["budget"], row["pair_minus"], flush=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
