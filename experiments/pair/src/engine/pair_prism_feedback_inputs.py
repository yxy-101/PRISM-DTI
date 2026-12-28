"""Replay matched PRISM checkpoints for a frozen Raw-head feedback comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.predict import build_feature_store, load_checkpoint, load_config
from src.data.chemical_support import attach_support_sidecar
from src.data.collate import collate_dti_batch
from src.data.dataset import DTIDataset
from src.engine.drugban_prior_replication import load_splits, sha, write_json
from src.models.evi_tapb_dti import EviTAPBDTI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("bindingdb", "biosnap", "davis", "kiba"), required=True)
    parser.add_argument("--seed", type=int, choices=(7, 42, 2024), default=7)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--probe-rows", type=int)
    args = parser.parse_args()
    if args.probe_rows is not None and args.probe_rows < 1:
        parser.error("Probe size must be positive")
    torch.set_num_threads(1)
    root = Path.cwd()
    frames, split_hashes = load_splits(root, args.dataset)
    keys = ["drug_id", "target_id", "label"]
    artifacts, receipts = {}, {}
    teacher_frame = frames["valid"][keys].copy()
    if not args.probe_rows:
        args.cache.mkdir(parents=True, exist_ok=False)
        args.teacher.mkdir(parents=True, exist_ok=False)
    for arm, splits in (("base", ("valid", "test")), ("chemical_support", ("valid",)),
                        ("permuted_support", ("valid",))):
        stem = f"{args.dataset}_{arm}_seed{args.seed}"
        config_file = root / "outputs/chemical_support_configs_20261118_v4" / f"{stem}.yaml"
        config = load_config(str(config_file))
        checkpoint = root / config["checkpoint_path"]
        receipts[arm] = dict(checkpoint=sha(checkpoint), config=sha(config_file))
        model = EviTAPBDTI.from_config(config).eval()
        load_checkpoint(model, str(checkpoint))
        store = build_feature_store(config)
        for split in splits:
            csv_path = root / f"data/processed/{args.dataset}_{split}.csv"
            if split_hashes.get(csv_path.relative_to(root).as_posix()) != sha(csv_path):
                raise ValueError(f"Unexpected PRISM split: {csv_path}")
            dataset = DTIDataset(csv_path=csv_path, max_samples=args.probe_rows)
            if arm != "base":
                sidecar = root / config["chemical_support_features"][f"{split}_csv"]
                receipts[arm][f"{split}_support"] = sha(sidecar)
                attach_support_sidecar(dataset.records, sidecar)
            loader = DataLoader(dataset, batch_size=min(32, int(config["batch_size"])),
                                shuffle=False, collate_fn=collate_dti_batch)
            scores, features, seen = [], [], []

            def collect(_module, inputs):
                features.append(inputs[0].detach().cpu().numpy().copy())

            hook = model.evidential_head.register_forward_pre_hook(collect) if arm == "base" else None
            with torch.inference_mode():
                for records in loader:
                    batch = store.build_model_batch(records, device=torch.device("cpu"))
                    values = model(batch)["p_raw" if arm == "base" else "p_pair"][:, 1]
                    scores.append(values.numpy().copy())
                    seen.extend(zip(records["drug_id"], records["target_id"], map(int, records["label"])))
            if hook:
                hook.remove()
            expected = [tuple(row) for row in frames[split][keys].head(len(dataset)).to_numpy()]
            probability = np.concatenate(scores)
            if seen != expected or not (np.isfinite(probability).all()
                                        and ((probability >= 0) & (probability <= 1)).all()):
                raise ValueError(f"Raw or Pair prediction rows are invalid: {arm}/{split}")
            if arm == "base":
                fused = np.concatenate(features)
                if len(fused) != len(seen) or not np.isfinite(fused).all():
                    raise ValueError(f"Invalid fused features: {split}")
                dimension = fused.shape[1]
                if not args.probe_rows:
                    for kind, values in (("raw", probability), ("fused", fused)):
                        path = args.cache / f"{split}_{kind}.npy"
                        np.save(path, values.astype(np.float32, copy=False))
                        artifacts[path.name] = sha(path)
                    if split == "valid":
                        teacher_frame["p_raw"] = probability
            elif not args.probe_rows:
                teacher_frame["p_real" if arm == "chemical_support" else "p_permuted"] = probability
            print(dict(arm=arm, split=split, rows=len(seen), feature_dim=dimension), flush=True)
            del loader, dataset, scores, features, seen
        del model, store
    if not args.probe_rows:
        cache = dict(status="complete", dataset=args.dataset, seed=args.seed, architecture="prism",
                     feature_dim=dimension, split_hashes=split_hashes,
                     checkpoint_sha256=receipts["base"]["checkpoint"], artifacts=artifacts)
        write_json(args.cache / "manifest.json", cache)
        teacher_frame.to_csv(args.teacher / "valid_predictions.csv", index=False)
        write_json(args.teacher / "manifest.json", dict(status="complete", cache=cache,
                   source_receipts=receipts, initialization_protocol="matched PRISM training arms"))


if __name__ == "__main__":
    main()
