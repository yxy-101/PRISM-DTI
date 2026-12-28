"""Export a same-device Raw reference and features for frozen scaffold screening."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.predict import build_feature_store, load_checkpoint, load_config
from src.data.dataset import DTIDataset
from src.engine.drugban_prior_replication import load_splits, sha, write_json
from src.engine.pair_cold_scaffold_cache import export_split
from src.models.evi_tapb_dti import EviTAPBDTI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("biosnap", "davis", "kiba"), required=True)
    parser.add_argument("--seed", type=int, choices=(7, 42, 2024), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("GPU export requires CUDA")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    dataset = f"{args.dataset}_cold_scaffold"
    stem = f"{dataset}_raw_evidti_seed{args.seed}"
    root = Path.cwd()
    experiment = Path("outputs/cross_benchmark_scaffold_20261121")
    split_paths = {s: f"data/processed/{dataset}_{s}.csv" for s in ("train", "valid", "test")}
    frames, split_hashes = load_splits(root, dataset, split_paths)
    groups = [set(frame.scaffold_id) for frame in frames.values()]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        raise ValueError("Scaffold overlap across splits")
    config_path = experiment / "configs" / f"{stem}_train.yaml"
    config = load_config(str(config_path))
    log = experiment / "train_logs" / f"{stem}.log"
    if args.dataset == "biosnap" and args.seed == 7:
        log = experiment / "biosnap_seed7_train.log"
    if '"status": "ok"' not in log.read_text():
        raise ValueError(f"Training has not reported success: {log}")
    if tuple(config[k] for k in ("train_csv", "valid_csv", "seed")) != (
            split_paths["train"], split_paths["valid"], args.seed):
        raise ValueError("Configuration does not match the cold splits and seed")
    support_root = experiment / args.dataset
    for arm in ("real", "permuted"):
        directory = support_root / arm
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["input_sha256"] != {s: split_hashes[p] for s, p in split_paths.items()}:
            raise ValueError(f"Support split identity mismatch: {directory}")
        for name, digest in manifest["output_sha256"].items():
            if sha(directory / name) != digest:
                raise ValueError(f"Support digest mismatch: {directory / name}")

    checkpoint = Path(config["checkpoint_path"])
    model = EviTAPBDTI.from_config(config)
    load_checkpoint(model, str(checkpoint))
    model.to(device).eval()
    store = build_feature_store(config)
    out = experiment / "gpu_cache" / f"{args.dataset}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    artifacts = {}
    for split, frame in frames.items():
        data = DTIDataset(csv_path=Path(split_paths[split]))
        keys, scores, fused = export_split(model, store, data, config["batch_size"], device)
        if keys != list(frame[["drug_id", "target_id", "label"]].itertuples(index=False, name=None)):
            raise ValueError(f"Export identity mismatch: {split}")
        for name, values in (("raw", scores), ("fused", fused)):
            path = out / f"{split}_{name}.npy"
            np.save(path, values.astype(np.float32, copy=False))
            artifacts[path.name] = sha(path)
        print(split, len(data), fused.shape[1], flush=True)
    write_json(out / "manifest.json", dict(
        status="complete", dataset=dataset, seed=args.seed, architecture="prism",
        feature_dim=fused.shape[1], split_paths=split_paths, split_hashes=split_hashes,
        support_root=str(support_root), raw_reference_protocol="same_gpu_exploratory",
        checkpoint_sha256=sha(checkpoint), config_sha256=sha(config_path), artifacts=artifacts,
    ))


if __name__ == "__main__":
    main()
