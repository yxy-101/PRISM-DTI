#!/usr/bin/env python
"""Generate matched base/true-support/permuted-support configs for four DTI datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = {
    "bindingdb": "configs/train_real3d_q2/stage5_bindingdb_realprotein_real2d_real3d_edl.yaml",
    "biosnap": "configs/train_real3d_q2/biosnap_realprotein_real2d_real3d_edl.yaml",
    "davis": "configs/train_real3d_q2/davis_evidti_parity_auc_raw.yaml",
    "kiba": "configs/train_real3d_q2/kiba_realprotein_real2d_real3d_edl.yaml",
}
SEEDS = (7, 42, 2024)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pair-loss-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.pair_loss_weight <= 0:
        raise ValueError("pair-loss-weight must be positive")
    outdir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "scope": "four-dataset matched base, true chemical support, and same-target permuted-support evidence branch",
        "seeds": list(SEEDS),
        "datasets": {},
        "pair_loss_weight": args.pair_loss_weight,
        "chemical_support_residual_scale": 0.1,
        "device": "cuda",
        "test_used_for_config_selection": False,
        "config_paths": [],
    }
    for dataset, relative in TEMPLATES.items():
        template_path = ROOT / relative
        template = yaml.safe_load(template_path.read_text(encoding="utf-8")) or {}
        manifest["datasets"][dataset] = {
            "template": relative,
            "template_sha256": sha(template_path),
        }
        for seed in SEEDS:
            for arm in ("base", "chemical_support", "permuted_support"):
                enabled = arm != "base"
                config = json.loads(json.dumps(template))
                model_config = config.setdefault("model", {})
                model_config["chemical_support_adapter"] = enabled
                model_config.setdefault("chemical_support_hidden_dim", 64)
                model_config.setdefault("chemical_support_residual_scale", 0.1)
                config["seed"] = seed
                name = f"{dataset}_{arm}_seed{seed}"
                config["experiment_name"] = "chemical_support_" + name
                config["checkpoint_path"] = f"outputs/checkpoints/chemical_support_{name}.pt"
                config["output_prediction_path"] = f"outputs/predictions/chemical_support_{name}_valid.csv"
                config.setdefault("trainer", {})["device"] = "cuda"
                config.setdefault("loss", {})["pair_support_loss_weight"] = (
                    args.pair_loss_weight if enabled else 0.0
                )
                monitor = config.setdefault("performance_monitor", {})
                monitor["enabled"] = True
                monitor["metric"] = "valid_pair_aupr" if enabled else "valid_raw_aupr"
                monitor["mode"] = "max"
                monitor.setdefault("save_best", True)
                monitor.setdefault("interval_epochs", 1)
                if arm == "chemical_support":
                    support_root = f"outputs/chemical_support_features_v2/{dataset}"
                    config["chemical_support_features"] = {
                        split + "_csv": f"{support_root}/{split}_support.csv"
                        for split in ("train", "valid", "test")
                    }
                elif arm == "permuted_support":
                    support_root = f"outputs/chemical_support_features_permuted_v2/{dataset}"
                    config["chemical_support_features"] = {
                        split + "_csv": f"{support_root}/{split}_support.csv"
                        for split in ("train", "valid", "test")
                    }
                else:
                    config.pop("chemical_support_features", None)
                config_path = outdir / f"{name}.yaml"
                config_path.write_text(
                    yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                manifest["config_paths"].append(config_path.relative_to(ROOT).as_posix())
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"configs": len(manifest["config_paths"]), "output_dir": str(outdir),
                      "seeds": SEEDS, "datasets": tuple(TEMPLATES)}, indent=2))


if __name__ == "__main__":
    main()
