"""Prepare matched Pair attribution controls using archived training support features."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

import yaml


DATASETS = ("bindingdb", "biosnap", "davis", "kiba")
SEEDS = (7, 42, 2024)
KEY = ("drug_id", "target_id")
RATE = "support_target_rate"
POSITIVE = "support_positive_similarity"
NEGATIVE = "support_negative_similarity"
GATE = "support_available"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def key(row):
    return tuple(row[column] for column in KEY)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def prepare_features(dataset, archive, train_path, output):
    manifest = json.loads((archive / "manifest.json").read_text(encoding="utf-8"))
    train_digest = digest(train_path)
    if train_digest != manifest["input_sha256"]["train"]:
        raise ValueError(f"{dataset}: training CSV hash differs from support archive")
    smoothing = float(manifest["smoothing"])
    _, train = read_rows(train_path)
    labels = {key(row): int(row["label"]) for row in train}
    if len(labels) != len(train) or len(labels) < 2 or set(labels.values()) - {0, 1}:
        raise ValueError(f"{dataset}: invalid training pair identities or labels")
    counts = Counter(row["target_id"] for row in train)
    positives = Counter()
    for (_, target), label in labels.items():
        positives[target] += label
    total_positive = sum(labels.values())
    global_rate = total_positive / len(labels)
    if abs(global_rate - manifest["train_global_positive_rate"]) > 1e-12:
        raise ValueError(f"{dataset}: training global rate differs from archive")
    deltas = []
    records = {}
    for split in ("train", "valid", "test"):
        source = archive / f"{split}_support.csv"
        if digest(source) != manifest["output_sha256"][source.name]:
            raise ValueError(f"{dataset}/{split}: support archive hash mismatch")
        fields, rows = read_rows(source)
        if split == "train" and (len(rows) != len(labels) or {key(row) for row in rows} != labels.keys()):
            raise ValueError(f"{dataset}: training and support pair IDs differ")
        modes = ("positive_only", "negative_only", "leave_one_out") if split == "train" else ("positive_only", "negative_only")
        for mode in modes:
            target_path = output / dataset / mode / source.name
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with target_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for original in rows:
                    row = original.copy()
                    if mode == "leave_one_out":
                        label = labels[key(row)]
                        target = row["target_id"]
                        archived = (positives[target] + smoothing * global_rate) / (counts[target] + smoothing)
                        if abs(float32(float(row[RATE])) - float32(archived)) > 6e-8:
                            raise ValueError(f"{dataset}: archived prior mismatch at {key(row)}")
                        global_loo = (total_positive - label) / (len(labels) - 1)
                        local_denominator = counts[target] - 1 + smoothing
                        rate = ((positives[target] - label + smoothing * global_loo) / local_denominator
                                if local_denominator else global_loo)
                        deltas.append(abs(float32(rate) - float32(float(row[RATE]))))
                        row[RATE] = float32(rate)
                    else:
                        row[NEGATIVE if mode == "positive_only" else POSITIVE] = 0.0
                        row[GATE] = float(max(float(row[POSITIVE]), float(row[NEGATIVE])) > 0.0)
                    writer.writerow(row)
            records[f"{mode}/{split}"] = digest(target_path)
    return {
        "train_rows": len(deltas),
        "train_csv_sha256": train_digest,
        "archived_train_csv_sha256": manifest["input_sha256"]["train"],
        "prior_changed_rows": sum(delta > 0 for delta in deltas),
        "mean_absolute_prior_change": sum(deltas) / len(deltas),
        "max_absolute_prior_change": max(deltas),
        "control_feature_sha256": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    configs = output / "configs"
    configs.mkdir()
    manifest = {}
    for dataset in DATASETS:
        source_configs = Path("outputs/chemical_support_configs_20261118_v4")
        archive = Path("outputs/chemical_support_features_v2") / dataset
        baseline = yaml.safe_load((source_configs / f"{dataset}_chemical_support_seed7.yaml").read_text(encoding="utf-8"))
        manifest[dataset] = prepare_features(dataset, archive, Path(baseline["train_csv"]), output)
        for seed in SEEDS:
            for mode in ("positive_only", "negative_only", "leave_one_out", "direct_concat"):
                config = yaml.safe_load((source_configs / f"{dataset}_chemical_support_seed{seed}.yaml").read_text(encoding="utf-8"))
                name = f"{dataset}_{mode}_seed{seed}"
                config["experiment_name"] = name
                config["checkpoint_path"] = (output / "checkpoints" / f"{name}.pt").as_posix()
                config["output_prediction_path"] = (output / "predictions" / f"{name}_valid.csv").as_posix()
                if mode == "direct_concat":
                    config["model"]["chemical_support_direct_concat"] = True
                for split in ("train", "valid", "test"):
                    candidate = output / dataset / mode / f"{split}_support.csv"
                    if candidate.exists():
                        config["chemical_support_features"][f"{split}_csv"] = candidate.as_posix()
                (configs / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
