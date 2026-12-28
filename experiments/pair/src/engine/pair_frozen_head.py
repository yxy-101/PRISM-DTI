"""Compare matched Pair heads on a fixed backbone feature cache."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.engine.drugban_prior_replication import load_splits, sha, write_json
from src.engine.pair_branch_transfer import align_support
from src.models.chemical_support_adapter import ChemicalSupportEvidenceAdapter
from src.models.evidential_head import EvidentialHead


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    receipt = json.loads((a.cache / "manifest.json").read_text(encoding="utf-8"))
    dataset, seed = receipt["dataset"], int(receipt["seed"])
    frames, splits = load_splits(Path.cwd(), dataset, receipt.get("split_paths"))
    if receipt["status"] != "complete" or receipt["split_hashes"] != splits:
        raise ValueError("Incomplete cache or split hash mismatch")
    blobs = {}
    for split, frame in frames.items():
        for kind, shape in (("fused", (len(frame), receipt["feature_dim"])), ("raw", (len(frame),))):
            name = f"{split}_{kind}.npy"
            if sha(a.cache / name) != receipt["artifacts"][name]:
                raise ValueError(f"Cache hash mismatch: {name}")
            array = np.load(a.cache / name, mmap_mode="r", allow_pickle=False)
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"Cache shape or dtype mismatch: {name}")
            blobs[split, kind] = array
    y = {split: torch.from_numpy(frame.label.to_numpy().astype(np.float32))
         for split, frame in frames.items()}
    supports, support_hashes = {}, {}
    for arm, directory in (("real", "chemical_support_features_v2"),
                           ("permuted", "chemical_support_features_permuted_v2")):
        for split, frame in frames.items():
            support_root = receipt.get("support_root")
            folder = Path(support_root) / arm if support_root else Path("outputs") / directory / dataset
            path = folder / f"{split}_support.csv"
            supports[arm, split] = align_support(frame, path)
            support_hashes[f"{arm}/{split}"] = sha(path)
    a.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    head = EvidentialHead(input_dim=receipt["feature_dim"])
    adapter_template = ChemicalSupportEvidenceAdapter(receipt["feature_dim"])
    batch_size, warm_epochs, pair_epochs = 256, 20, 10

    def rows(split, indices):
        return torch.from_numpy(np.array(blobs[split, "fused"][indices], copy=True))

    def fit(current, arm=None, adapter=None):
        params = list(current.parameters()) + ([] if adapter is None else list(adapter.parameters()))
        opt = torch.optim.Adam(params, lr=1e-3)
        g = torch.Generator().manual_seed(seed + (0 if arm is None else 1))
        for _ in range(warm_epochs if arm is None else pair_epochs):
            order = torch.randperm(len(y["train"]), generator=g).numpy()
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                fused = rows("train", idx)
                if adapter is not None:
                    support = (torch.zeros(len(idx), 5) if arm == "neutral"
                               else supports[arm, "train"][idx])
                    fused = adapter(fused, support)
                q = current(fused)["p_raw"][:, 1]
                labels = y["train"][idx]
                if arm is None:
                    teacher = torch.from_numpy(np.array(blobs["train", "raw"][idx], copy=True))
                    labels = 0.5 * labels + 0.5 * teacher
                loss = F.binary_cross_entropy(q, labels)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite head training loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return current

    fit(head)
    torch.save(head.state_dict(), a.output / "shared_head.pt")
    fitted = {}
    for arm in ("neutral", "real", "permuted"):
        current, adapter = copy.deepcopy(head), copy.deepcopy(adapter_template)
        fit(current, arm, adapter)
        fitted[arm] = current.eval(), adapter.eval()
        torch.save(dict(head=current.state_dict(), adapter=adapter.state_dict()),
                   a.output / f"{arm}.pt")

    from scripts.evaluate_chemical_support_three_arm import metric_set, paired_bootstrap

    result, intervals = [], {}
    with torch.inference_mode():
        for split in ("valid", "test"):
            f = frames[split][["drug_id", "target_id", "label"]].copy()
            f["p_raw"] = blobs[split, "raw"]
            for arm, (current, adapter) in fitted.items():
                margins = []
                for i in range(0, len(f), batch_size):
                    idx = slice(i, min(i + batch_size, len(f)))
                    v = rows(split, idx)
                    z = torch.zeros(len(v), 5) if arm == "neutral" else supports[arm, split][idx]
                    margins.extend(current(adapter(v, z))["p_raw"][:, 1].tolist())
                f[f"p_{arm}"] = margins
            f.to_csv(a.output / f"{split}_predictions.csv", index=False)
            labels = f.label.to_numpy()
            for arm in ("raw", "neutral", "real", "permuted"):
                result.append(dict(split=split, arm=arm,
                                   **metric_set(labels, f[f"p_{arm}"].to_numpy(float))))
            if split == "test":
                for ref in ("permuted", "neutral", "raw"):
                    intervals[f"real_vs_{ref}"] = paired_bootstrap(
                        labels, f.target_id.to_numpy(), f.p_real.to_numpy(),
                        f[f"p_{ref}"].to_numpy(), 500, np.random.default_rng(20261119),
                    )
    pd.DataFrame(result).to_csv(a.output / "metrics.csv", index=False)
    write_json(a.output / "manifest.json", dict(status="complete", cache=receipt,
        support_hashes=support_hashes, seed=seed, warm_epochs=warm_epochs,
        pair_epochs=pair_epochs, batch_size=batch_size, bootstrap_intervals=intervals,
        contrast_direction="positive supports real", independent_confirmation=False))
    print(pd.DataFrame(result).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
