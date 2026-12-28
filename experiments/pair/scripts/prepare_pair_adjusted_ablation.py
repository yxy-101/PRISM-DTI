"""Prepare matched Adjusted-component ablations with Pair enabled."""
import argparse
import copy
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.core_component_ablation import VARIANTS, apply_ablation


def read(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    prior = Path("outputs/chemical_support_configs_20261118_v4")
    tasks = []
    variants = ("no_backdoor", "no_causal_loss", "no_cam", "no_target_randomization")
    assert set(variants) == set(VARIANTS)
    for dataset in ("bindingdb", "biosnap", "davis", "kiba"):
        for seed in (7, 42, 2024):
            archived = prior / f"{dataset}_chemical_support_seed{seed}.yaml"
            full = read(archived)
            if dataset == "davis":
                source = Path(f"configs/perf_davis_residue_raw_priority_seed{seed}_train.yaml")
                full = read(source)
                pair = read(archived)
                for key in ("chemical_support_adapter", "chemical_support_hidden_dim", "chemical_support_residual_scale"):
                    full["model"][key] = pair["model"][key]
                full["model"]["chemical_support_backprop_to_fusion"] = True
                full["chemical_support_features"] = pair["chemical_support_features"]
                full["loss"]["pair_support_loss_weight"] = pair["loss"]["pair_support_loss_weight"]
                full["performance_monitor"]["metric"] = pair["performance_monitor"]["metric"]
                full["trainer"]["device"] = "cuda"
                reference = output / f"{dataset}_full_seed{seed}.yaml"
                tasks.append((reference, full, dataset, seed, "full", str(source), str(reference)))
            else:
                source = reference = archived
            assert full["module_switches"]["causal_branch"]
            assert full["model"]["chemical_support_adapter"]
            assert full["performance_monitor"]["metric"] == "valid_pair_aupr"
            for variant in variants:
                config = apply_ablation(full, variant)
                assert config != full
                assert config["model"] == full["model"]
                assert config["chemical_support_features"] == full["chemical_support_features"]
                assert config["performance_monitor"] == full["performance_monitor"]
                tasks.append((output / f"{dataset}_{variant}_seed{seed}.yaml", config,
                              dataset, seed, variant, str(source), str(reference)))
    output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for path, config, dataset, seed, variant, source, reference in tasks:
        config = copy.deepcopy(config)
        config["experiment_name"] = f"pair_adjusted_component_{path.stem}"
        config["checkpoint_path"] = (output / "checkpoints" / f"{path.stem}.pt").as_posix()
        config["output_prediction_path"] = (output / "predictions" / f"{path.stem}_valid.csv").as_posix()
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        manifest.append(dict(dataset=dataset, seed=seed, variant=variant,
                             config=path.as_posix(), source=source, full_reference=reference))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(tasks)} configs; no model training started.")


if __name__ == "__main__":
    main()
