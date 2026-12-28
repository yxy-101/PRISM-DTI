#!/usr/bin/env python
"""Prepare train-only local chemical support columns for model training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from src.data.chemical_support import ChemicalSupportBank, SUPPORT_COLUMNS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--valid-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smoothing", type=float, default=20.0)
    args = parser.parse_args()
    paths = {name: getattr(args, name + "_csv").resolve() for name in ("train", "valid", "test")}
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    required = {"drug_id", "target_id", "smiles", "label"}
    for name, frame in frames.items():
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} CSV missing columns: {sorted(missing)}")
    bank = ChemicalSupportBank(frames["train"].to_dict("records"), smoothing=args.smoothing)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output_hashes = {}
    coverage = {}
    for name, frame in frames.items():
        support = bank.transform(frame.to_dict("records"))
        sidecar = frame[["drug_id", "target_id"]].copy()
        sidecar["drug_id"] = sidecar.drug_id.astype(str)
        sidecar["target_id"] = sidecar.target_id.astype(str)
        if sidecar.duplicated(["drug_id", "target_id"]).any():
            raise ValueError(f"{name} split has duplicate drug-target keys; sidecar join would be ambiguous")
        for column_id, column in enumerate(SUPPORT_COLUMNS):
            sidecar[column] = support[:, column_id]
        output = args.output_dir / f"{name}_support.csv"
        sidecar.to_csv(output, index=False)
        output_hashes[output.name] = sha256(output)
        coverage[name] = {
            "rows": len(frame),
            "support_available": int(support[:, 4].sum()),
            "support_coverage": float(support[:, 4].mean()) if len(frame) else 0.0,
        }
    manifest = {
        "method": "same-target radius-2 Morgan positive/negative maximum similarity",
        "training_reference_only": True,
        "training_queries_exclude_same_drug_within_target": True,
        "validation_test_labels_used_for_features": False,
        "smoothing": args.smoothing,
        "train_global_positive_rate": bank.global_rate,
        "input_sha256": {name: sha256(path) for name, path in paths.items()},
        "output_sha256": output_hashes,
        "feature_columns": list(SUPPORT_COLUMNS),
        "split_coverage": coverage,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
