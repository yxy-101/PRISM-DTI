"""Train one matched chemical-support Pair transfer arm."""

import argparse
import json
from functools import lru_cache
import os
from pathlib import Path
import pickle
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.chemical_support import SUPPORT_COLUMNS
from src.engine.drugban_prior_replication import dependencies, load_splits, metrics, sha, write_json
from src.models.chemical_support_adapter import ChemicalSupportEvidenceAdapter
from src.models.evidential_head import EvidentialHead

KEYS = ["drug_id", "target_id"]


def align_support(frame, path):
    sidecar = pd.read_csv(path, dtype={k: str for k in KEYS})
    joined = frame[KEYS].merge(sidecar[KEYS + list(SUPPORT_COLUMNS)], on=KEYS,
                               how="left", validate="one_to_one", sort=False)
    values = joined[list(SUPPORT_COLUMNS)].to_numpy(dtype=np.float32)
    if len(sidecar) != len(frame) or not np.isfinite(values).all():
        raise ValueError(f"Support rows do not match split: {path}")
    return torch.from_numpy(values)


def drugban_components(root, frames, device, graph_cache_limit=None):
    _, cfg, model_type, dataset_type, collate, encode, _, _ = dependencies(root, str(device))
    model = model_type(**cfg).to(device)
    merged = pd.concat(frames.values(), ignore_index=True)
    drug_rows = {row.drug_id: row for row in merged.drop_duplicates("drug_id").itertuples(index=False)}

    @lru_cache(maxsize=graph_cache_limit)
    def graph_for(drug):
        row = drug_rows[drug]
        item = pd.DataFrame([{"SMILES": row.smiles, "Protein": row.protein_sequence, "Y": row.label}])
        return dataset_type([0], item, max_drug_nodes=cfg.DRUG.MAX_NODES)[0][0]

    if graph_cache_limit is None:
        for drug in drug_rows:
            graph_for(drug)
    proteins = {row.target_id: encode(row.protein_sequence)
                for row in merged.drop_duplicates("target_id").itertuples(index=False)}

    def batch(split, indices):
        f = frames[split].iloc[indices]
        graph, protein, _ = collate([(graph_for(r.drug_id).clone(), proteins[r.target_id], int(r.label))
                                     for r in f.itertuples(index=False)])
        _, _, fused, logits = model(graph.to(device), protein.to(device))
        return fused, logits.reshape(-1)

    return model, batch, cfg.DECODER.IN_DIM, 64, 5e-5


def pad_graphormer_compounds(compounds, num_atoms, max_atoms=150):
    sizes = num_atoms.flatten().tolist()
    kept = [min(n, max_atoms) for n in sizes]
    padded = [F.pad(v[:n], (0, 0, 0, max_atoms - n))
              for v, n in zip(compounds.split(sizes, dim=0), kept)]
    return torch.stack(padded), num_atoms.new_tensor(kept).reshape(-1, 1)


def graphormer_components(root, runtime, dataset, cache_seed, frames, device, graph_cache_limit=None,
                          skip_classifier_reinit=False):
    # Run in its own process because the vendored implementation uses bare imports.
    sys.path.insert(0, str(root / "src/models/baselines/graphormer"))
    from drugparameter import drugparameter
    from hyperparameter import hyperparameter
    from model import AttentionDTI
    from molecules import MoleculeDataset, MoleculeDatasetDGL, MoleculeDGL
    from molecules_graph_transformer.graph_transformer_net import GraphTransformerNet
    from proteins import collate_fn

    title = {"bindingdb": "BindingDB", "kiba": "KIBA"}[dataset]
    pairs = {}
    for split, frame in frames.items():
        pair_path = runtime / "protein_data" / f"{title}_{split}.txt"
        pairs[split] = pair_path.read_text(encoding="utf-8").splitlines()
        actual = [tuple(line.split()[-4:]) for line in pairs[split]]
        expected = [(str(r.drug_id), str(r.target_id), str(r.protein_sequence), str(int(r.label)))
                    for r in frame.itertuples(index=False)]
        if len(actual) != len(expected) or any(
            a[:3] != b[:3] or float(a[3]) != float(b[3]) for a, b in zip(actual, expected)
        ):
            raise ValueError(f"Graphormer input order differs from frozen split: {pair_path}")
    if graph_cache_limit is None:
        # The upstream cache serializes these classes under __main__.
        main_module = sys.modules["__main__"]
        main_module.MoleculeDatasetDGL = MoleculeDatasetDGL
        main_module.MoleculeDGL = MoleculeDGL
        previous = Path.cwd()
        try:
            os.chdir(runtime)
            molecules = MoleculeDataset(f"{title}_transductive_setting_{cache_seed}")
        finally:
            os.chdir(previous)
        graphs = {"train": molecules.train, "valid": molecules.val, "test": molecules.test}
        if any(len(graphs[k]) != len(pairs[k]) for k in graphs):
            raise ValueError("Graph cache and fixed pairs have different lengths")

        def load_graph(split, index):
            return graphs[split][index]
    else:
        from preprocess_transductive_setting import MoleculeDGL as PrepareMoleculeDGL

        graph_root = runtime / f"{title}_drugs"
        drug_ids = {split: frame.drug_id.astype(str).tolist() for split, frame in frames.items()}
        unique_ids = set().union(*drug_ids.values())
        if any(Path(drug_id).name != drug_id or not (graph_root / f"{drug_id}.pkl").is_file()
               for drug_id in unique_ids):
            raise ValueError(f"Per-drug Graphormer cache is incomplete: {graph_root}")

        @lru_cache(maxsize=graph_cache_limit)
        def prepare_graph(drug_id):
            with (graph_root / f"{drug_id}.pkl").open("rb") as stream:
                molecule = pickle.load(stream)
            return PrepareMoleculeDGL([molecule])[0]

        def load_graph(split, index):
            return prepare_graph(drug_ids[split][index])
    hp, graph_hp = hyperparameter(), drugparameter()
    model = AttentionDTI(hp).to(device)
    if not skip_classifier_reinit:
        for parameter in model.parameters():
            if parameter.ndim > 1:
                torch.nn.init.xavier_uniform_(parameter)
    # Match the reference's exclusion of the graph encoder from the optimizer.
    graph_model = GraphTransformerNet(graph_hp).to(device).eval().requires_grad_(False)

    def encode_compounds(graphs):
        graph, atoms, indeg, outdeg, spatial, edges = MoleculeDataset.collate(
            graphs)
        graph = graph.to(device)
        with torch.no_grad():
            compound = graph_model(graph, graph.ndata["feat"], edges.to(device),
                                   indeg.to(device), outdeg.to(device), spatial.to(device))
            return pad_graphormer_compounds(compound, atoms.to(device))

    @lru_cache(maxsize=16)
    def encode_single_drug(drug_id):
        return encode_compounds([prepare_graph(drug_id)])

    def batch(split, indices, *, reuse_single_drug=False):
        protein, _ = collate_fn([pairs[split][i] for i in indices])
        if reuse_single_drug:
            if graph_cache_limit is None or len(indices) != 1 or not torch.is_inference_mode_enabled():
                raise ValueError("Drug encoding reuse requires singleton inference with per-drug graphs")
            compound, n = encode_single_drug(drug_ids[split][indices[0]])
        else:
            compound, n = encode_compounds([load_graph(split, i) for i in indices])
        logits, fused = model(compound, n, protein.to(device), return_fused=True)
        return fused, logits[:, 1] - logits[:, 0]

    return model, batch, model.out.in_features, hp.Batch_size, hp.Learning_rate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--architecture", choices=("drugban", "graphormer"), required=True)
    p.add_argument("--dataset", choices=("bindingdb", "kiba"), required=True)
    p.add_argument("--seed", type=int, choices=(7, 42, 2024), required=True)
    p.add_argument("--arm", choices=("base", "real", "permuted"), required=True)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--graph-cache-source", type=Path)
    p.add_argument("--graph-cache-seed", type=int, default=7)
    p.add_argument("--epochs", type=int)
    p.add_argument("--warm-start", type=Path)
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke-only", action="store_true")
    a = p.parse_args()
    root = a.project_root.resolve()
    frames, splits = load_splits(root, a.dataset)
    device = torch.device(a.device)
    epochs = a.epochs if a.epochs is not None else (100 if a.architecture == "drugban" else 50)
    if epochs < 1:
        p.error("--epochs must be positive")
    if a.max_train_batches is not None and a.max_train_batches < 1:
        p.error("--max-train-batches must be positive")
    support = {}
    support_hashes = {}
    if a.arm != "base":
        subdir = "chemical_support_features_v2" if a.arm == "real" else "chemical_support_features_permuted_v2"
        for split, frame in frames.items():
            path = root / "outputs" / subdir / a.dataset / f"{split}_support.csv"
            support[split] = align_support(frame, path)
            support_hashes[split] = sha(path)
    identity = dict(architecture=a.architecture, dataset=a.dataset, seed=a.seed, arm=a.arm,
                    epochs=epochs, device=a.device, split_hashes=splits, support_hashes=support_hashes,
                    selection="maximum validation Raw average precision; earliest tie",
                    Pair_loss="0.5 times NLL of Dirichlet mean probability")
    if a.architecture == "graphormer" and a.graph_cache_source is not None:
        title = {"bindingdb": "BindingDB", "kiba": "KIBA"}[a.dataset]
        cache_path = (a.graph_cache_source / "molecule_data"
                      / f"{title}_transductive_setting_{a.graph_cache_seed}.pkl")
        if not cache_path.is_file():
            cache_path = cache_path.with_suffix(".pkl.gz")
        # Stream the cache hash to avoid duplicating its memory footprint.
        import hashlib
        digest = hashlib.sha256()
        with cache_path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        identity["graph_cache_sha256"] = digest.hexdigest()
    if a.prepare_only:
        print(identity)
        return
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.architecture == "drugban":
        model, batch, dimension, batch_size, lr = drugban_components(root, frames, device)
    else:
        if a.graph_cache_source is None:
            p.error("Graphormer needs --graph-cache-source from its fixed-split preparation")
        model, batch, dimension, batch_size, lr = graphormer_components(
            root, a.graph_cache_source.resolve(), a.dataset, a.graph_cache_seed, frames, device
        )
    identity["implementation_sha256"] = sha(Path(__file__))
    identity["batch_size"] = batch_size
    identity["learning_rate"] = lr
    identity["max_train_batches"] = a.max_train_batches
    if a.warm_start is not None:
        receipt = json.loads(a.warm_start.with_name("run.json").read_text(encoding="utf-8"))
        expected = dict(status="complete", architecture=a.architecture, dataset=a.dataset,
                        seed=a.seed, arm="base", split_hashes=splits)
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise ValueError("Warm-start receipt does not match the frozen experiment")
        checkpoint = torch.load(a.warm_start, map_location="cpu")
        if not isinstance(checkpoint, list) or len(checkpoint) != 1:
            raise ValueError("Expected a completed no-branch model checkpoint")
        model.load_state_dict(checkpoint[0], strict=True)
        identity["warm_start_sha256"] = sha(a.warm_start)
    # Reset the main RNG after creating optional branch parameters so base and
    # support arms share the same backbone initialization and dropout stream.
    rng = torch.random.get_rng_state()
    adapter = head = None
    if a.arm != "base":
        adapter = ChemicalSupportEvidenceAdapter(dimension).to(device)
        head = EvidentialHead(input_dim=dimension).to(device)
    torch.random.set_rng_state(rng)
    modules = [model] if adapter is None else [model, adapter, head]
    optimizer_type = torch.optim.Adam if a.architecture == "drugban" else torch.optim.AdamW
    optimizer = optimizer_type((p for m in modules for p in m.parameters()), lr=lr, weight_decay=0)
    labels = {k: torch.tensor(f.label.to_numpy(), dtype=torch.long) for k, f in frames.items()}
    generator = torch.Generator().manual_seed(a.seed)
    # A single index feeds graphs, proteins, labels and support together.
    loaders = {k: DataLoader(range(len(f)), batch_size=batch_size, shuffle=k == "train",
                             generator=generator if k == "train" else None,
                             drop_last=(k == "train" and a.architecture == "drugban"
                                        and len(f) % batch_size == 1))
               for k, f in frames.items()}
    def run(split, max_batches=None):
        training = split == "train"
        for module in modules:
            module.train(training)
        raw_values, pair_values = [], []
        with torch.set_grad_enabled(training):
            for batch_index, indices in enumerate(loaders[split]):
                target = labels[split][indices].to(device)
                fused, logits = batch(split, indices.tolist())
                p_pair = None
                loss = F.binary_cross_entropy_with_logits(logits, target.float())
                if adapter is not None:
                    result = head(adapter(fused, support[split][indices].to(device)))
                    p_pair = result["p_raw"][:, 1]
                    loss = loss + 0.5 * F.nll_loss(result["p_raw"].clamp_min(1e-8).log(), target)
                if training:
                    if not torch.isfinite(loss):
                        raise RuntimeError("Nonfinite training loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                else:
                    raw_values.extend(logits.sigmoid().cpu().tolist())
                    if p_pair is not None:
                        pair_values.extend(p_pair.cpu().tolist())
                if max_batches is not None and batch_index + 1 >= max_batches:
                    break
        return raw_values, pair_values

    if a.smoke_only:
        run("train", max_batches=1)
        raw, pair = run("valid", max_batches=1)
        if not raw or (adapter is not None and len(raw) != len(pair)):
            raise RuntimeError("Invalid number of smoke predictions")
        print(dict(status="smoke_complete", raw_rows=len(raw), pair_rows=len(pair), **identity),
              flush=True)
        return

    a.output.mkdir(parents=True, exist_ok=False)
    write_json(a.output / "run.json", dict(status="running", **identity))
    best = -np.inf
    best_epoch = None
    history = []
    for epoch in range(1, epochs + 1):
        run("train", max_batches=a.max_train_batches)
        raw, pair = run("valid")
        value = metrics(frames["valid"].label, np.asarray(raw))["aupr"]
        history.append(dict(epoch=epoch, valid_raw_aupr=value))
        if value > best:
            best, best_epoch = value, epoch
            temp = a.output / "best.pt.tmp"
            torch.save([m.state_dict() for m in modules], temp)
            temp.replace(a.output / "best.pt")
        print(history[-1], flush=True)
        write_json(a.output / "history.json", history)
    for module, state in zip(modules, torch.load(a.output / "best.pt", map_location=device)):
        module.load_state_dict(state)
    for split in ("valid", "test"):
        if split != "valid" or epochs != 1:
            raw, pair = run(split)
        frame = frames[split][KEYS + ["label"]].copy()
        frame["p_raw"] = raw
        if adapter is not None:
            frame["p_pair"] = pair
        frame.to_csv(a.output / f"{split}_predictions.csv", index=False)
    write_json(a.output / "run.json", dict(status="complete", best_epoch=best_epoch, **identity))


if __name__ == "__main__":
    main()
