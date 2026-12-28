"""Export CPU fusion features from a BindingDB cold-scaffold Raw checkpoint."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from scripts.predict import build_feature_store, load_checkpoint, load_config
from src.data.collate import collate_dti_batch
from src.data.dataset import DTIDataset
from src.engine.drugban_prior_replication import load_splits, sha, write_json
from src.models.evi_tapb_dti import EviTAPBDTI


DATASET = "bindingdb_cold_scaffold"
KEYS = ["drug_id", "target_id", "label"]
REPLAY_TOLERANCE = 1e-4


def export_split(model, store, dataset, batch_size, device=torch.device("cpu")):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_dti_batch)
    scores, features, identifiers = [], [], []

    def capture(_module, inputs):
        features.append(inputs[0].detach().cpu().numpy().copy())

    hook = model.evidential_head.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            for records in loader:
                batch = store.build_model_batch(records, device=device)
                scores.append(model(batch)["p_raw"][:, 1].detach().cpu().numpy().copy())
                identifiers.extend(zip(records["drug_id"], records["target_id"], map(int, records["label"])))
    finally:
        hook.remove()
    probabilities, fused = np.concatenate(scores), np.concatenate(features)
    if len(probabilities) != len(fused) or not np.isfinite(fused).all():
        raise ValueError("Invalid fusion features")
    if not ((0 <= probabilities) & (probabilities <= 1)).all():
        raise ValueError("Invalid Raw probabilities")
    return identifiers, probabilities, fused


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(7, 42, 2024), required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--probe-rows", type=int)
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--cpu-reference", action="store_true",
                        help="Fit against this CPU execution as a separate exploratory reference")
    args = parser.parse_args()
    if sum((args.cache is not None, args.probe_rows is not None, args.replay_only)) != 1:
        parser.error("Specify exactly one of --cache, --probe-rows or --replay-only")
    if args.probe_rows is not None and args.probe_rows < 1:
        parser.error("--probe-rows must be positive")
    if args.cpu_reference and args.cache is None:
        parser.error("--cpu-reference requires --cache")

    torch.set_num_threads(1)
    root = Path.cwd()
    split_paths = {split: f"data/processed/{DATASET}_{split}.csv" for split in ("train", "valid", "test")}
    frames, hashes = load_splits(root, DATASET, split_paths)
    scaffold_sets = [set(frame.scaffold_id) for frame in frames.values()]
    if any(a & b for i, a in enumerate(scaffold_sets) for b in scaffold_sets[i + 1:]):
        raise ValueError("Cold-scaffold split has overlapping scaffolds")

    stem = f"{DATASET}_raw_evidti_seed{args.seed}"
    config_path = Path("outputs/resolved_configs/bindingdb_cold_raw_baseline") / f"{stem}_test.yaml"
    config = load_config(str(config_path))
    if Path(config["train_csv"]) != Path(split_paths["train"]) or config["seed"] != args.seed:
        raise ValueError("Cold configuration does not match the selected training split and seed")
    checkpoint = Path(config["checkpoint_path"])
    model = EviTAPBDTI.from_config(config).eval()
    load_checkpoint(model, str(checkpoint))
    store = build_feature_store(config, mmap=True)
    artifacts, replay = {}, {}
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=False)
    splits = ("train", "valid", "test") if args.cache else ("valid", "test")
    for split in splits:
        data = DTIDataset(csv_path=Path(split_paths[split]), max_samples=args.probe_rows)
        ids, raw, fused = export_split(model, store, data, min(32, config["batch_size"]))
        expected = list(frames[split][KEYS].head(len(data)).itertuples(index=False, name=None))
        if ids != expected:
            raise ValueError(f"Raw export does not match {split} pair order")
        if split != "train":
            reference = Path("outputs/predictions") / f"{stem}_{split}_predictions.csv"
            archived = pd.read_csv(reference, dtype={"drug_id": str, "target_id": str})
            if list(archived[KEYS].itertuples(index=False, name=None)) != list(
                frames[split][KEYS].itertuples(index=False, name=None)
            ):
                raise ValueError(f"Historical {split} prediction IDs or labels do not match")
            historical = archived.p_raw.to_numpy()[:len(data)]
            if not ((0 <= historical) & (historical <= 1)).all():
                raise ValueError(f"Invalid historical {split} probabilities")
            delta = abs(raw - historical)
            replay[split] = dict(rows=len(data), reference_sha256=sha(reference),
                                 max_abs_diff=float(delta.max()),
                                 outside_tolerance=int((delta > REPLAY_TOLERANCE).sum()),
                                 class_flips_at_0_5=int(np.count_nonzero((raw >= 0.5) != (historical >= 0.5))),
                                 hcfp_flips_at_0_8=int(np.count_nonzero(
                                     (frames[split].label.to_numpy()[:len(data)] == 0)
                                     & ((raw >= 0.8) != (historical >= 0.8)))))
        if args.cache:
            for suffix, values in (("raw", raw), ("fused", fused)):
                path = args.cache / f"{split}_{suffix}.npy"
                np.save(path, values.astype(np.float32, copy=False))
                artifacts[path.name] = sha(path)
        print(split, len(data), fused.shape[1], replay.get(split), flush=True)

    accepted = not any(row["outside_tolerance"] for row in replay.values())
    if args.cache:
        write_json(args.cache / "manifest.json", dict(
            status="complete" if accepted or args.cpu_reference else "replay_mismatch",
            raw_reference_protocol="same_cpu_exploratory" if args.cpu_reference else "historical_replay",
            historical_raw_replay_pass=accepted,
            dataset=DATASET, seed=args.seed, architecture="prism", split_paths=split_paths,
            split_hashes=hashes, artifacts=artifacts, feature_dim=fused.shape[1],
            checkpoint_sha256=sha(checkpoint), config_sha256=sha(config_path),
            replay_tolerance=REPLAY_TOLERANCE, replay=replay,
        ))
    if not accepted and not args.cpu_reference:
        raise SystemExit("Historical Raw replay exceeded the fixed tolerance")


if __name__ == "__main__":
    main()
