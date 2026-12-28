#!/usr/bin/env python
"""Create a same-target fingerprint-permutation control from train labels only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

ROOT = Path(__file__).resolve().parents[1]
SUPPORT_COLUMNS = (
    "support_target_rate",
    "support_log_count",
    "support_positive_similarity",
    "support_negative_similarity",
    "support_available",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(smiles: str, generator) -> object | None:
    molecule = Chem.MolFromSmiles(str(smiles))
    return generator.GetFingerprint(molecule) if molecule is not None else None


def make_sattolo(items: list[str], rng: np.random.Generator) -> dict[str, str]:
    """Return a deterministic within-target derangement (identity for n < 2)."""
    ordered = sorted(items)
    shuffled = ordered.copy()
    for i in range(len(shuffled) - 1, 0, -1):
        j = int(rng.integers(0, i))
        shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
    return dict(zip(ordered, shuffled))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "valid", "test"):
        parser.add_argument(f"--{split}-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoothing", type=float, default=20.0)
    args = parser.parse_args()
    paths = {split: getattr(args, f"{split}_csv").resolve() for split in ("train", "valid", "test")}
    frames = {split: pd.read_csv(path) for split, path in paths.items()}
    required = {"drug_id", "target_id", "smiles", "label"}
    for split, frame in frames.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{split} CSV missing columns: {sorted(missing)}")
        if frame.duplicated(["drug_id", "target_id"]).any():
            raise ValueError(f"{split} contains duplicate drug-target keys")

    structures: dict[str, str] = {}
    split_target_drugs: dict[str, dict[str, set[str]]] = {
        split: defaultdict(set) for split in frames
    }
    for split, frame in frames.items():
        for row in frame[["drug_id", "target_id", "smiles"]].itertuples(index=False):
            drug, target, smiles = str(row.drug_id), str(row.target_id), str(row.smiles)
            if drug in structures and structures[drug] != smiles:
                raise ValueError(f"Conflicting SMILES for drug ID {drug}")
            structures[drug] = smiles
            split_target_drugs[split][target].add(drug)

    generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = {drug: fingerprint(smiles, generator) for drug, smiles in structures.items()}
    rng = np.random.default_rng(args.seed)
    train_target_drugs = split_target_drugs["train"]
    donor_by_split_target: dict[str, dict[str, dict[str, str]]] = {"train": {}}
    for target, drugs in sorted(train_target_drugs.items()):
        donor_by_split_target["train"][target] = make_sattolo(list(drugs), rng)
    # Training-side mappings depend only on training entities. For validation/test,
    # keep mappings for known training drugs and permute only the unseen query
    # structures within that split and target (never using their labels).
    for split in ("valid", "test"):
        donor_by_split_target[split] = {}
        for target, drugs in sorted(split_target_drugs[split].items()):
            mapping = dict(donor_by_split_target["train"].get(target, {}))
            unseen = set(drugs) - set(train_target_drugs.get(target, set()))
            mapping.update(make_sattolo(list(unseen), rng))
            donor_by_split_target[split][target] = mapping

    train = frames["train"]
    total = len(train)
    global_rate = float(train["label"].astype(int).mean()) if total else 0.0
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    references: dict[str, dict[int, list[tuple[str, object]]]] = defaultdict(
        lambda: {0: [], 1: []}
    )
    for row in train[["drug_id", "target_id", "label"]].itertuples(index=False):
        drug, target, label = str(row.drug_id), str(row.target_id), int(row.label)
        counts[target][1] += 1
        counts[target][0] += label
        fp = fingerprints.get(donor_by_split_target["train"][target][drug])
        if fp is not None:
            references[target][label].append((drug, fp))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_hashes = {}
    coverage = {}
    for split, frame in frames.items():
        out_rows = []
        available_count = 0
        for row in frame[["drug_id", "target_id"]].itertuples(index=False):
            drug, target = str(row.drug_id), str(row.target_id)
            positive, count = counts[target]
            rate = np.float32(
                (positive + args.smoothing * global_rate) / (count + args.smoothing)
                if count + args.smoothing else global_rate
            )
            query_fp = fingerprints.get(donor_by_split_target[split][target][drug])
            pos_refs = [fp for rid, fp in references[target][1] if rid != drug]
            neg_refs = [fp for rid, fp in references[target][0] if rid != drug]
            pos_sim = max(DataStructs.BulkTanimotoSimilarity(query_fp, pos_refs), default=0.0) if query_fp is not None else 0.0
            neg_sim = max(DataStructs.BulkTanimotoSimilarity(query_fp, neg_refs), default=0.0) if query_fp is not None else 0.0
            available = int(query_fp is not None and (pos_sim > 0.0 or neg_sim > 0.0))
            available_count += available
            out_rows.append({
                "drug_id": drug,
                "target_id": target,
                "support_target_rate": rate,
                "support_log_count": float(np.float32(np.log1p(count))),
                "support_positive_similarity": pos_sim,
                "support_negative_similarity": neg_sim,
                "support_available": available,
            })
        output = args.output_dir / f"{split}_support.csv"
        pd.DataFrame(out_rows, columns=["drug_id", "target_id", *SUPPORT_COLUMNS]).to_csv(output, index=False)
        output_hashes[output.name] = sha(output)
        coverage[split] = {
            "rows": len(frame),
            "support_available": available_count,
            "support_coverage": available_count / len(frame) if len(frame) else 0.0,
        }

    mapping_text = "\n".join(
        f"{split}\t{target}\t{drug}\t{donor}"
        for split, targets in sorted(donor_by_split_target.items())
        for target, mapping in sorted(targets.items())
        for drug, donor in sorted(mapping.items())
    )
    manifest = {
        "method": "same-target Sattolo permutation of drug Morgan fingerprints before support calculation; train mappings use train drugs only",
        "target_label_rates_and_counts_preserved": True,
        "training_reference_only": True,
        "training_queries_exclude_same_drug_id": True,
        "valid_test_labels_used": False,
        "seed": args.seed,
        "smoothing": args.smoothing,
        "global_train_positive_rate": global_rate,
        "train_targets_with_single_drug_no_permutation": sum(len(v) < 2 for v in train_target_drugs.values()),
        "fingerprint_mapping_sha256": hashlib.sha256(mapping_text.encode("utf-8")).hexdigest(),
        "input_sha256": {split: sha(path) for split, path in paths.items()},
        "output_sha256": output_hashes,
        "feature_columns": list(SUPPORT_COLUMNS),
        "split_coverage": coverage,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
