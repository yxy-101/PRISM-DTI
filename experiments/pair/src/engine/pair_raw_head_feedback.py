"""Test whether Pair supervision improves the original DTI classifier."""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.evaluate_chemical_support_three_arm import metric_set, paired_bootstrap
from src.engine.drugban_prior_replication import dependencies, load_splits, sha, write_json


def save_graphormer_raw_checkpoint(base_path, head, output, test_scores, score):
    """Save and replay the Graphormer checkpoint with only its out layer replaced."""
    prefix = "out."
    state = torch.load(base_path, map_location="cpu")[0]
    trained = head.state_dict()
    for name, value in trained.items():
        previous = state[prefix + name]
        if previous.shape != value.shape or previous.dtype != value.dtype:
            raise ValueError(f"Graphormer classifier parameter mismatch: {name}")
    updated = {**state, **{prefix + name: value for name, value in trained.items()}}
    path = output / "graphormer_raw_feedback.pt"
    torch.save([updated], path)
    saved = torch.load(path, map_location="cpu")[0]
    if saved.keys() != state.keys() or any(not torch.equal(saved[k], v) for k, v in state.items()
                                          if not k.startswith(prefix)):
        raise ValueError("Graphormer checkpoint changed outside its original classifier")
    reloaded = copy.deepcopy(head)
    reloaded.load_state_dict({k[len(prefix):]: v for k, v in saved.items() if k.startswith(prefix)})
    predictions = score(reloaded, "test")
    np.testing.assert_array_equal(predictions, test_scores)
    return dict(file=path.name, sha256=sha(path), test_rows=len(predictions),
                parameter_prefix=prefix, test_fused_score_replay="exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "teacher", "checkpoint", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipt = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))
    teacher = json.loads((args.teacher / "manifest.json").read_text(encoding="utf-8"))
    frames, splits = load_splits(Path.cwd(), receipt["dataset"])
    architecture = receipt["architecture"]
    if (architecture not in ("drugban", "graphormer", "prism") or receipt["status"] != "complete"
            or teacher["status"] != "complete" or teacher["cache"] != receipt
            or receipt["split_hashes"] != splits or receipt["checkpoint_sha256"] != sha(args.checkpoint)):
        raise ValueError("Expected a completed classifier export and matched Pair teachers")
    keys = ["drug_id", "target_id", "label"]
    arrays, source = {}, {}
    for split in ("valid", "test"):
        for kind in ("fused", "raw"):
            name = f"{split}_{kind}.npy"
            path = args.cache / name
            if sha(path) != receipt["artifacts"][name]:
                raise ValueError(f"Cache hash mismatch: {name}")
            arrays[split, kind] = np.load(path, mmap_mode="r", allow_pickle=False)
        source[split] = frames[split][keys].copy()
    teacher_valid = pd.read_csv(args.teacher / "valid_predictions.csv",
                                dtype={"drug_id": str, "target_id": str})
    if (not teacher_valid[keys].equals(source["valid"])
            or not np.allclose(teacher_valid.p_raw, arrays["valid", "raw"], rtol=0, atol=1e-7)):
        raise ValueError("Validation teacher rows do not match the frozen cache")

    def held_out(target):
        return int(hashlib.sha256(("feedback-v1:" + target).encode()).hexdigest()[:8], 16) % 10 < 3

    selection = source["valid"].target_id.map(held_out).to_numpy()
    fit = np.flatnonzero(~selection)
    if not len(fit) or source["valid"].label[selection].nunique() != 2:
        raise ValueError("Invalid group split for feedback fitting and operating point selection")
    torch.manual_seed(receipt["seed"])
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if architecture == "prism":
        from src.models.evidential_head import EvidentialHead

        state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        prefix = "evidential_head."
        hidden_dim, input_dim = state[prefix + "mlp.0.weight"].shape
        classes = state[prefix + "mlp.2.weight"].shape[0]
        if input_dim != receipt["feature_dim"] or classes != 2:
            raise ValueError("PRISM Raw head differs from the captured feature dimensions")
        native = EvidentialHead(input_dim, hidden_dim, classes).eval()
    elif architecture == "drugban":
        _, cfg, model_type, *_ = dependencies(Path.cwd(), "cpu")
        native = model_type(**cfg).mlp_classifier.eval()
        prefix = "mlp_classifier."
    else:
        native = torch.nn.Linear(receipt["feature_dim"], 2).eval()
        prefix = "out."
    if architecture != "prism":
        if not isinstance(checkpoint, list) or len(checkpoint) != 1:
            raise ValueError("Expected a no-branch classifier checkpoint")
        state = checkpoint[0]
    native.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    del checkpoint, state

    def tensor(split, idx):
        return torch.from_numpy(np.array(arrays[split, "fused"][idx], copy=True))

    def positive_logit(head, fused):
        logits = head(fused)
        if architecture == "prism":
            alpha = logits["alpha_raw"].log()
            return alpha[:, 1] - alpha[:, 0]
        if architecture == "graphormer":
            return logits[:, 1] - logits[:, 0]
        return logits.flatten()

    @torch.no_grad()
    def score(head, split):
        return np.concatenate([positive_logit(head, tensor(split, slice(i, i + 256))).sigmoid().numpy()
                               for i in range(0, len(source[split]), 256)])

    for split in source:
        if not np.allclose(score(native, split), arrays[split, "raw"], rtol=0, atol=1e-5):
            raise ValueError(f"Native classifier does not reproduce frozen Raw scores: {split}")
    results = []
    args.output.mkdir(parents=True, exist_ok=False)
    y_valid = source["valid"].label.to_numpy(np.float32)
    for arm in ("raw", "label_only", "permuted", "real"):
        head = copy.deepcopy(native)
        if arm != "raw":
            q = y_valid.copy()
            if arm != "label_only":
                p = teacher_valid[f"p_{arm}"].to_numpy(np.float32)
                if not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()):
                    raise ValueError(f"Invalid teacher probabilities: {arm}")
                q = (q + p) / 2
            opt = torch.optim.Adam(head.parameters(), lr=1e-4)
            rng = np.random.default_rng(receipt["seed"])
            for _ in range(5):
                order = rng.permutation(fit)
                for i in range(0, len(order), 256):
                    idx = order[i:i + 256]
                    loss = F.binary_cross_entropy_with_logits(
                        positive_logit(head, tensor("valid", idx)), torch.from_numpy(q[idx]))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            torch.save(head.state_dict(), args.output / f"{arm}_raw_classifier.pt")
        held_p = score(head, "valid")[selection]
        held_y = y_valid[selection]
        positives = np.sort(held_p[held_y == 1])[::-1]
        threshold = float(positives[math.ceil(.9 * len(positives)) - 1])
        for split, values, label in (("held_valid", held_p, held_y),
                                     ("test", score(head, "test"), source["test"].label.to_numpy())):
            pred = values >= threshold
            results.append(dict(arm=arm, split=split, threshold=threshold,
                                workpoint_tp=int(((label == 1) & pred).sum()),
                                workpoint_fp=int(((label == 0) & pred).sum()),
                                **metric_set(label, values)))
            if split == "test":
                source[split][f"p_{arm}"] = values
    out = source["test"]
    intervals = {ref: paired_bootstrap(out.label.to_numpy(), out.target_id.to_numpy(),
                                      out.p_real.to_numpy(), out[f"p_{ref}"].to_numpy(), 500,
                                      np.random.default_rng(20261119))
                 for ref in ("raw", "label_only", "permuted")}
    out.to_csv(args.output / "test_predictions.csv", index=False)
    pd.DataFrame(results).to_csv(args.output / "metrics.csv", index=False)
    result = dict(status="complete", cache=receipt,
        teacher_valid_sha256=sha(args.teacher / "valid_predictions.csv"),
        fit_rows=len(fit), held_valid_rows=int(selection.sum()), bootstrap_intervals=intervals,
        classifier_prefix=prefix, epochs=5, batch_size=256, learning_rate=1e-4,
        independent_confirmation=False)
    if architecture == "graphormer":
        result["native_checkpoint"] = save_graphormer_raw_checkpoint(
            args.checkpoint, head, args.output, out.p_real.to_numpy(), score)
    write_json(args.output / "manifest.json", result)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
