"""Same-split DrugBAN graph-model replication of the target-prior/HCFP audit.

Uses the vendored DrugBAN architecture; this is a local training adaptation,
not a claim of pristine upstream reproduction. No PRISM branch is fabricated.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

DATASETS = ('bindingdb', 'biosnap', 'davis', 'kiba')
SEEDS = (7, 42, 2024)
DEFAULT_OUTPUT = 'outputs/metrics/drugban_prior_replication_20261018'
VENDOR_FILES = ('models.py', 'ban.py', 'configs.py', 'utils.py', 'dataloader.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def locations(root):
    here = Path(__file__).resolve().parent
    if (here / 'drugban').is_dir():
        return here / 'drugban', here / 'audit.py'
    return (root / 'src/models/baselines/drugban',
            root / 'src/utils/cross_model_evidence_supplement.py')


def load_audit(path):
    spec = importlib.util.spec_from_file_location('drugban_locked_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def protocol(root):
    vendor, audit = locations(root)
    files = [Path(__file__).resolve(), audit] + [vendor / f for f in VENDOR_FILES]
    files += [root / 'configs/submission/final_frozen_predictions.json']
    return dict(model='DrugBAN_vendored_same_split_binary', datasets=list(DATASETS),
                seeds=list(SEEDS), epochs=100, batch_size=64, learning_rate=5e-5,
                optimizer='Adam; weight_decay=0', domain_adaptation=False,
                selection='maximum validation AUROC; earliest tie; test only after selection',
                thresholds=[.7, .8, .9], primary_threshold=.8, bootstrap=2000,
                bootstrap_seed=20261016, subsets=['all_seen', 'train_n_ge20'],
                ece='10 equal-width predicted-class-confidence bins; correctness at p>=0.5',
                scope='retrospective additional architecture; not external confirmation or PCS validation',
                sources={p.relative_to(root).as_posix(): sha(p) for p in files})


def load_splits(root, dataset, split_paths=None):
    import pandas as pd
    if split_paths is None:
        manifest = json.loads((root / 'configs/submission/final_frozen_predictions.json').read_text())
        entry = manifest['datasets'][dataset]
        split_paths = {split: entry[split + '_csv'] for split in ('train', 'valid', 'test')}
    frames, hashes = {}, {}
    required = ['drug_id', 'target_id', 'smiles', 'protein_sequence', 'label']
    for split in ('train', 'valid', 'test'):
        path = root / split_paths[split]
        frame = pd.read_csv(path, dtype={'drug_id': str, 'target_id': str})
        if not set(required).issubset(frame) or frame[required].isna().any().any():
            raise ValueError('Missing columns/values: ' + str(path))
        if not frame.label.isin([0, 1]).all() or frame.label.nunique() != 2:
            raise ValueError('Both binary classes required: ' + str(path))
        if frame.duplicated(['drug_id', 'target_id']).any():
            raise ValueError('Duplicate pairs: ' + str(path))
        frames[split] = frame.reset_index(drop=True)
        hashes[path.relative_to(root).as_posix()] = sha(path)
    pairs = {s: set(zip(f.drug_id, f.target_id)) for s, f in frames.items()}
    for a, b in (('train', 'valid'), ('train', 'test'), ('valid', 'test')):
        if pairs[a] & pairs[b]:
            raise ValueError('Split pair overlap: ' + dataset + ':' + a + '/' + b)
    merged = pd.concat(list(frames.values()), ignore_index=True)
    for key, val in (('drug_id', 'smiles'), ('target_id', 'protein_sequence')):
        if (merged.groupby(key)[val].nunique() != 1).any():
            raise ValueError('Inconsistent ID/input mapping: ' + key)
    return frames, hashes


def dependencies(root, device):
    os.environ.setdefault('DGLBACKEND', 'pytorch')
    vendor, _ = locations(root)
    sys.path.insert(0, str(vendor))
    # These upstream files use bare imports. Refuse an accidental module collision.
    for name in ('models', 'configs', 'utils', 'ban'):
        if name in sys.modules and Path(sys.modules[name].__file__).parent != vendor:
            raise RuntimeError('Module name collision: ' + name)
    import torch
    import dgl
    import dgllife
    import rdkit
    import numpy
    import pandas
    import sklearn
    from configs import get_cfg_defaults
    from models import DrugBAN
    from dataloader import DTIDataset
    from utils import graph_collate_func, integer_label_protein, set_seed
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run preflight in the intended training environment')
    cfg = get_cfg_defaults()
    cfg.SOLVER.MAX_EPOCH = 100
    cfg.DA.USE = False
    cfg.DA.TASK = False
    cfg.COMET.USE = False
    runtime = dict(torch=torch.__version__, dgl=dgl.__version__, dgllife=dgllife.__version__,
                   rdkit=rdkit.__version__, cuda=torch.version.cuda, device=device,
                   python=sys.version, numpy=numpy.__version__, pandas=pandas.__version__,
                   sklearn=sklearn.__version__, cudnn=torch.backends.cudnn.version(),
                   matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                   cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                   gpu=torch.cuda.get_device_name(0) if device == 'cuda' else None)
    return (torch, cfg, DrugBAN, DTIDataset, graph_collate_func, integer_label_protein,
            set_seed, runtime)


def validate_molecules(frames, max_nodes):
    import pandas as pd
    from rdkit import Chem
    smiles = pd.concat(list(frames.values())).smiles.unique()
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not 1 <= mol.GetNumAtoms() <= max_nodes:
            raise ValueError('Invalid/empty/oversize molecule; do not silently drop or truncate: ' + smi)
    return len(smiles)


def metrics(y, p):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid predicted probabilities')
    conf, correct = np.maximum(p, 1-p), ((p >= .5) == y)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(np.mean(bins == i) * abs(conf[bins == i].mean()-correct[bins == i].mean())
              for i in range(10) if (bins == i).any())
    clipped = np.clip(p, 1e-7, 1-1e-7)
    return dict(auroc=float(roc_auc_score(y, p)), aupr=float(average_precision_score(y, p)),
                brier=float(np.mean((y-p)**2)), ece_confidence_10=float(ece),
                nll=float(-np.mean(y*np.log(clipped)+(1-y)*np.log1p(-clipped))))


class CachedPairs:
    """Cache unique upstream graph/sequence encodings, clone mutable graphs per pair."""
    def __init__(self, frame, graphs, proteins):
        self.rows = list(zip(frame.drug_id, frame.target_id, frame.label))
        self.graphs, self.proteins = graphs, proteins

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        drug, target, label = self.rows[index]
        return self.graphs[drug].clone(), self.proteins[target], int(label)


def predict(model, loader, torch, device):
    import numpy as np
    values = []
    model.eval()
    with torch.no_grad():
        for graph, protein, _ in loader:
            logits = model(graph.to(device), protein.to(device))[3]
            values.extend(torch.sigmoid(logits).reshape(-1).cpu().tolist())
    return np.asarray(values)


def load_checkpoint(torch, path, device='cpu'):
    # Only locally created, hash-bound trusted experiment checkpoints.
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def train_job(root, out, ds, seed, frames, inputs, fixed, dep, resume):
    import numpy as np
    import pandas as pd
    torch, cfg, Model, Dataset, collate, encode, set_seed, runtime = dep
    job = out / (ds + '_seed' + str(seed))
    record = job / 'run.json'
    identity = dict(protocol=fixed, inputs=inputs, dataset=ds, seed=seed, runtime=runtime)
    if record.exists():
        old = json.loads(record.read_text())
        if old['identity'] != identity:
            raise RuntimeError('Existing job input/code/protocol/runtime differs: ' + str(job))
        if old['status'] == 'complete':
            for name, digest in old['outputs'].items():
                if sha(job / name) != digest:
                    raise RuntimeError('Completed artifact changed: ' + str(job / name))
            print('Reusing verified completed job: ' + str(job), flush=True)
            return
        if not resume:
            raise RuntimeError('Interrupted job: rerun same command with --resume; ' + str(job))
    elif job.exists() and any(job.iterdir()):
        raise RuntimeError('Unrecorded partial artifacts: ' + str(job))
    job.mkdir(parents=True, exist_ok=True)
    write_json(record, dict(status='started', identity=identity))
    set_seed(seed)
    torch.cuda.manual_seed_all(seed) if runtime['device'] == 'cuda' else None
    device = runtime['device']
    model = Model(**cfg).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=fixed['learning_rate'])
    merged = pd.concat(list(frames.values()), ignore_index=True)
    graphs, proteins = {}, {}
    for row in merged.drop_duplicates('drug_id').to_dict('records'):
        single = pd.DataFrame([dict(SMILES=row['smiles'], Protein=row['protein_sequence'], Y=row['label'])])
        graphs[row['drug_id']] = Dataset([0], single, max_drug_nodes=cfg.DRUG.MAX_NODES)[0][0]
    for row in merged.drop_duplicates('target_id').to_dict('records'):
        proteins[row['target_id']] = encode(row['protein_sequence'])
    generator = torch.Generator().manual_seed(seed)
    loaders = {s: torch.utils.data.DataLoader(CachedPairs(f, graphs, proteins),
               batch_size=fixed['batch_size'], shuffle=(s == 'train'), num_workers=0,
               drop_last=False, collate_fn=collate, generator=generator if s == 'train' else None)
               for s, f in frames.items()}
    if len(frames['train']) % fixed['batch_size'] == 1:
        raise RuntimeError('Singleton training tail incompatible with BatchNorm; revise protocol before running')
    epoch0, best_auc, best_epoch, best_state, history = 0, -1., None, None, []
    last = job / 'last.pt'
    if last.exists():
        state = load_checkpoint(torch, last)
        if state['identity'] != identity:
            raise RuntimeError('Checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        optim.load_state_dict(state['optimizer'])
        for param_state in optim.state.values():
            for key, value in param_state.items():
                if torch.is_tensor(value):
                    param_state[key] = value.to(device)
        epoch0, best_auc = state['next_epoch'], state['best_auc']
        best_epoch, best_state, history = state['best_epoch'], state['best_state'], state['history']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        generator.set_state(state['loader_rng'])
        if device == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        print(json.dumps(dict(dataset=ds, seed=seed, resume_epoch=epoch0)), flush=True)
    for epoch in range(epoch0, fixed['epochs']):
        start = time.monotonic()
        model.train()
        for graph, protein, y in loaders['train']:
            optim.zero_grad()
            logits = model(graph.to(device), protein.to(device))[3].reshape(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.to(device).float())
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            loss.backward()
            optim.step()
        vm = metrics(frames['valid'].label, predict(model, loaders['valid'], torch, device))
        if vm['auroc'] > best_auc:
            best_auc, best_epoch = vm['auroc'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = dict(dataset=ds, seed=seed, epoch=epoch, valid=vm, elapsed_seconds=time.monotonic()-start)
        history.append(row)
        state = dict(identity=identity, model=model.state_dict(), optimizer=optim.state_dict(),
                     next_epoch=epoch+1, best_auc=best_auc, best_epoch=best_epoch,
                     best_state=best_state, history=history, python_rng=random.getstate(),
                     numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                     loader_rng=generator.get_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device == 'cuda' else None)
        torch.save(state, job / 'last.pt.tmp')
        (job / 'last.pt.tmp').replace(last)
        print(json.dumps(row), flush=True)
    model.load_state_dict(best_state)
    torch.save(dict(model=best_state, identity=identity, best_epoch=best_epoch), job / 'best.pt.tmp')
    (job / 'best.pt.tmp').replace(job / 'best.pt')
    scores = {}
    for split in ('valid', 'test'):
        probabilities = predict(model, loaders[split], torch, device)
        scores[split] = metrics(frames[split].label, probabilities)
        frame = frames[split][['drug_id', 'target_id', 'label']].copy()
        frame['p_raw'] = probabilities  # standardized predictor column; no Reference/PCS exists.
        temp = job / (split + '_predictions.csv.tmp')
        frame.to_csv(temp, index=False)
        temp.replace(job / (split + '_predictions.csv'))
    write_json(job / 'history.json', history)
    outputs = {n: sha(job / n) for n in ('last.pt', 'best.pt', 'history.json',
                                         'valid_predictions.csv', 'test_predictions.csv')}
    write_json(record, dict(status='complete', identity=identity, best_epoch=best_epoch,
                            metrics=scores, outputs=outputs,
                            resume_scope='completed epoch state; same environment; no cross-device exactness claim'))
    print(json.dumps(dict(dataset=ds, seed=seed, status='complete', metrics=scores)), flush=True)


def audit_jobs(root, out, selected, fixed):
    import pandas as pd
    audit = load_audit(locations(root)[1])
    associations, qualities, sources = [], [], {}
    for ds in selected:
        frames, hashes = load_splits(root, ds)
        sources.update(hashes)
        for seed in SEEDS:
            job = out / (ds + '_seed' + str(seed))
            record = json.loads((job / 'run.json').read_text())
            if record['status'] != 'complete' or record['identity']['protocol'] != fixed:
                raise RuntimeError('Incomplete or changed job: ' + str(job))
            if record['identity']['inputs'] != hashes:
                raise RuntimeError('Current split hashes differ: ' + str(job))
            for name, digest in record['outputs'].items():
                if sha(job / name) != digest:
                    raise RuntimeError('Artifact identity mismatch: ' + name)
            sources[str(job / 'run.json')] = sha(job / 'run.json')
            for split in ('valid', 'test'):
                path = job / (split + '_predictions.csv')
                pred = audit.read(path, True)
                ref = frames[split][audit.KEY].sort_values(audit.KEY[:2]).reset_index(drop=True)
                if not pred[audit.KEY].equals(ref):
                    raise ValueError('Pair/label mismatch: ' + str(path))
                sources[str(path)] = sha(path)
                qualities.append(dict(dataset=ds, seed=seed, split=split, **metrics(pred.label, pred.p_raw)))
                for q in fixed['thresholds']:
                    target, excluded = audit.target_table(frames['train'], pred, q)
                    for subset in fixed['subsets']:
                        table = target if subset == 'all_seen' else target[target.train_n >= 20]
                        result = audit.association(table, fixed['bootstrap'], fixed['bootstrap_seed'])
                        associations.append(dict(dataset=ds, model=fixed['model'], seed=seed, split=split,
                              threshold=q, sensitivity=subset, excluded_unseen_target_negatives=excluded, **result))
    destination = out / ('analysis_' + '_'.join(selected))
    if destination.exists():
        raise FileExistsError('Retain existing analysis; do not overwrite: ' + str(destination))
    destination.mkdir()
    pd.DataFrame(associations).to_csv(destination / 'associations.csv', index=False)
    pd.DataFrame(qualities).to_csv(destination / 'metrics.csv', index=False)
    lines = ['# DrugBAN additional-architecture prior/HCFP replication', '',
             'Retrospective, pointwise target-bootstrap intervals. Seeds share data/targets.',
             'Local training adaptation; no pristine reproduction, causality, biological negativity,',
             'PCS specificity, performance superiority or external-confirmation claim.', '',
             '|Dataset|Seed|Targets|Effect per prior SD|95% pointwise interval|',
             '|---|---:|---:|---:|---|']
    for r in associations:
        if r['split'] == 'test' and r['threshold'] == .8 and r['sensitivity'] == 'all_seen':
            if r['status'] == 'estimated':
                lines.append('|{dataset}|{seed}|{targets}|{adjusted_risk_difference_per_prior_sd:.6f}|'
                             '[{ci_low:.6f}, {ci_high:.6f}]|'.format(**r))
            else:
                lines.append('|{dataset}|{seed}|{targets}|{status}|NA|'.format(**r))
    (destination / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(destination / 'run.json', dict(status='complete', protocol=fixed, sources=sources,
               association_rows=len(associations), outputs={p.name: sha(p) for p in destination.iterdir()}))
    print('\n'.join(lines), flush=True)


def gpu_guard():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                             '--format=csv,noheader'], capture_output=True, text=True, check=True)
    active = [line for line in result.stdout.splitlines()
              if line.strip() and line.split(',')[0].strip() != str(os.getpid())]
    if active:
        raise RuntimeError('GPU has other compute processes; finish them first:\n' + '\n'.join(active))


def main(root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'run', 'analyze'), default='preflight')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--output', default=DEFAULT_OUTPUT)
    parser.add_argument('--resume', action='store_true', help='continue interrupted jobs from completed epoch')
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    if (bundle / 'MANIFEST.json').is_file() and (bundle / 'drugban').is_dir():
        manifest = json.loads((bundle / 'MANIFEST.json').read_text())
        for name, digest in manifest['files'].items():
            if sha(bundle / name) != digest:
                raise RuntimeError('Bundle hash mismatch: ' + name)
    root = Path(root or Path.cwd()).resolve()
    fixed = protocol(root)
    out = Path(args.output)
    out = out if out.is_absolute() else root / out
    selected = list(dict.fromkeys(args.datasets))
    if args.mode == 'analyze':
        audit_jobs(root, out, selected, fixed)
        return
    if args.mode == 'run' and args.device == 'cuda':
        gpu_guard()
    dep = dependencies(root, args.device)
    print(json.dumps(dict(runtime=dep[-1], mode=args.mode)), flush=True)
    # Complete all requested input qualification before beginning any fit.
    for ds in selected:
        frames, hashes = load_splits(root, ds)
        molecules = validate_molecules(frames, dep[1].DRUG.MAX_NODES)
        print(json.dumps(dict(dataset=ds, split_sizes={s: len(f) for s, f in frames.items()},
                              unique_molecules=molecules, split_sha256=hashes)), flush=True)
    # Exercise the actual DGL/DGLLife/model interface before long training.
    torch, cfg, Model, Dataset, collate, *_ = dep
    sample = frames['train'].head(2).rename(columns={'smiles': 'SMILES', 'protein_sequence': 'Protein', 'label': 'Y'})
    data = Dataset([0, 1], sample, max_drug_nodes=cfg.DRUG.MAX_NODES)
    graph, protein, _ = collate([data[0], data[1]])
    model = Model(**cfg).to(args.device).eval()
    with torch.no_grad():
        logits = model(graph.to(args.device), protein.to(args.device))[3]
    if tuple(logits.shape) != (2, 1) or not torch.isfinite(logits).all():
        raise RuntimeError('Model smoke forward failed')
    del model, graph, protein, logits, data
    if args.mode == 'preflight':
        print('Preflight passed; no training. Planned fits: ' + str(3 * len(selected)), flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    lock = out / 'scheduler.lock'
    if lock.exists():
        pid = int(lock.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            lock.unlink()
        else:
            raise RuntimeError('Scheduler lock belongs to live PID: ' + str(pid))
    fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        if (out / 'protocol.json').exists():
            if json.loads((out / 'protocol.json').read_text()) != fixed:
                raise RuntimeError('Protocol/code changed; existing experiment retained')
        else:
            write_json(out / 'protocol.json', fixed)
        for ds in selected:
            frames, hashes = load_splits(root, ds)
            for seed in SEEDS:
                train_job(root, out, ds, seed, frames, hashes, fixed, dep, args.resume)
    finally:
        lock.unlink()
    print('All selected fits complete. Run --mode analyze for the fixed CPU audit.', flush=True)


if __name__ == '__main__':
    main()
