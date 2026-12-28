"""Compare cold-scaffold Pair outputs with a five-feature score model."""
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

root = Path("outputs/cross_benchmark_scaffold_20261121")
out = Path("outputs/five_feature_score_control_20261125")
ids = ["drug_id", "target_id"]
keys = ids + ["label"]
features = ["support_target_rate", "support_log_count", "support_positive_similarity",
            "support_negative_similarity", "support_available"]
seeds = (7, 42, 2024)
methods = ["raw", "affine", "score_support", "pair"]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return pd.read_csv(path, dtype={k: str for k in ids})
def design(raw, support):
    p = np.clip(raw, 1e-7, 1 - 1e-7)
    return np.column_stack((np.log(p / (1 - p)), support))
def evaluate(dataset):
    support_root = (Path("outputs/chemical_support_features_v2/bindingdb_cold_scaffold")
                    if dataset == "bindingdb" else root / dataset / "real")
    split_root = Path("data/processed")
    splits = {s: split_root / f"{dataset}_cold_scaffold_{s}.csv" for s in ("train","valid","test")}
    train, valid, test = (read(splits[s]) for s in ("train","valid","test"))
    used = test.target_id.isin(train.target_id)
    candidate = test.loc[used, keys].reset_index(drop=True)
    groups = sorted(candidate.groupby("target_id"))
    budget = math.ceil(len(candidate) / 20)
    quotas = {t: len(g) // 20 for t,g in groups}
    priority = sorted(groups, key=lambda item: (-(len(item[1]) % 20), item[0]))
    for t,_ in priority[:budget - sum(quotas.values())]:
        quotas[t] += 1
    assert sum(quotas.values()) == budget
    seed_rows, paired_counts = {}, []
    support = {}
    receipts = {}
    for part, split in (("valid", valid),("test",test)):
        path = support_root / f"{part}_support.csv"
        side = read(path)
        assert not side.duplicated(ids).any()
        joined = split[ids].merge(side[ids + features], on=ids, how="left", validate="many_to_one")
        assert joined[ids].equals(split[ids]) and np.isfinite(joined[features]).to_numpy().all()
        support[part] = joined[features].to_numpy()
        receipts[f"real/{part}"] = sha(path)
    for seed in seeds:
        run = (Path(f"outputs/cpu_reference_pair_seed{seed}") if dataset == "bindingdb"
               else root / "pair_eval" / f"{dataset}_seed{seed}")
        receipt = json.loads((run / "manifest.json").read_text())
        cache = receipt["cache"]
        assert receipt["status"] == "complete" and cache["seed"] == seed
        assert cache["dataset"] == f"{dataset}_cold_scaffold"
        assert all(cache["split_hashes"][str(p)] == sha(p) for p in splits.values())
        assert all(receipt["support_hashes"][k] == h for k,h in receipts.items())
        val_path, test_path = (run / f"{s}_predictions.csv" for s in ("valid", "test"))
        vp, tp = read(val_path), read(test_path)
        assert vp[keys].equals(valid[keys]) and tp[keys].equals(test[keys])
        assert not tp.duplicated(ids).any()
        vx, tx = design(vp.p_raw.to_numpy(), support["valid"]), design(tp.p_raw.to_numpy(), support["test"])
        calibrated = {}
        for name, column_end in (("affine", 1), ("score_support", 6)):
            fit = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            fit.fit(vx[:,:column_end], valid.label)
            assert fit[-1].n_iter_.max() < 1000
            if name == "affine":
                assert fit[-1].coef_[0,0] > 0
            calibrated[name] = fit.predict_proba(tx[:,:column_end])[:,1]
        scores = dict(raw=tp.p_raw.to_numpy(), pair=tp.p_real.to_numpy(), **calibrated)
        scored = candidate.assign(**{k:v[used.to_numpy()] for k,v in scores.items()})
        selected = {}
        for k in methods:
            selected[k] = np.array([
                scored.loc[g.index].sort_values([k, "drug_id"], ascending=[False,True])
                .label.head(quotas[t]).sum() for t,g in groups])
        assert np.array_equal(selected["raw"],selected["affine"])
        paired_counts.append(np.array([selected["pair"]-selected["score_support"],
                                      selected["score_support"]-selected["raw"]]))
        seed_rows[seed] = {"predictions_sha256": [sha(val_path),sha(test_path)],
                           "methods": {k:dict(hits=int(selected[k].sum()),
                           aupr=float(average_precision_score(test.label,scores[k])),
                           brier=float(brier_score_loss(test.label,scores[k]))) for k in methods}}
    delta = np.mean(paired_counts,axis=0)
    q = np.array(list(quotas.values()))
    rng = np.random.default_rng(20261125)
    rank = rng.integers(len(q),size=(10000,len(q)))
    denom = q[rank].sum(axis=1)
    assert np.all(denom)
    draws = 100*delta[:,rank].sum(axis=2)/denom
    contrasts = {}
    for i,key in enumerate(("pair_minus_score_support","score_support_minus_raw")):
        contrasts[key] = dict(hits=float(delta[i].sum()), precision_pp=float(100*delta[i].sum()/budget),
                              adjusted_95_pp=np.quantile(draws[i],[0.025/8,1-0.025/8]).tolist())
    return dict(budget=budget, eligible=len(candidate), seeds=seed_rows,
                support_sha256=receipts, contrasts=contrasts)
def main():
    out.mkdir(exist_ok=False)
    result = {"protocol":"cold scaffold; validation-fitted L2 logistic C=1, same frozen Raw scores, original per-target 5% quotas; bootstrap paired by target with shared seed draws, Bonferroni across 8 contrasts", "datasets":{}}
    for dataset in ("bindingdb","biosnap","davis","kiba"):
        result["datasets"][dataset] = evaluate(dataset)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for d,row in result["datasets"].items():
        print(d,row["budget"],[[x["methods"][m]["hits"] for m in methods] for x in row["seeds"].values()],row["contrasts"],flush=True)


if __name__ == "__main__":
    main()
