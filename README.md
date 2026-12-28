# PRISM-DTI

Source code for drug–target interaction prediction and target-prior confidence analysis. This repository contains model/training/prediction code, fixed configurations and benchmark inputs. No trained model weights, prediction exports, experimental metrics, logs or historical result reports are included. Software license selection is deferred by the authors.

## Environment

Recommended: Linux, Python 3.10, PyTorch 2.0.0 and CUDA 11.8. The manuscript reports a 32 GB GPU; actual memory requirements depend on batch size and feature extraction. Other dependencies (NumPy, pandas, SciPy, scikit-learn, RDKit, Transformers, PyYAML and SentencePiece) are pinned in the supplied files. This is a reconstructed installation recipe, not an archived historical environment.

```bash
conda env create -f environment.yaml
conda activate prism-dti
python scripts/unpack_data.py
```

ProtT5 pretrained weights and generated feature banks must be obtained/built separately. No DTI checkpoint is required to train from scratch; prediction requires a checkpoint produced by training.

## Data and features

`data/README.md` describes source repositories, labels and fixed splits. Included data archive contain benchmark pairs/labels/sequences, not model outputs. Do not re-normalize the supplied cleaned BioSNAP split. Original Davis/KIBA affinity sources are linked, with their final normalized inputs included here.

For each dataset, replacing `biosnap` consistently:

```bash
python scripts/build_protein_features.py --dataset biosnap --mode prottrans --model_path /path/to/prot_t5_xl_uniref50 --representation residue --storage_dtype float16 --max_length 1024 --output data/features/protein/biosnap_protein_prottrans_residue_fp16.pt
python scripts/build_drug_morgan_features.py --dataset biosnap
python scripts/build_drug3d_features_from_evidti.py --dataset biosnap
python scripts/build_confounder_dict.py --processed_csv data/processed/biosnap_train.csv --protein_feature_path data/features/protein/biosnap_protein_prottrans_residue_fp16.pt --num-clusters 8 --seed 7 --output-dir data/confounder/biosnap_prottrans_residue
```

BindingDB/KIBA also require five-view fingerprints; the separate performance protocol requires these for BioSNAP/Davis too:

```bash
python scripts/build_drug_multiview_features.py --dataset bindingdb --output data/features/drug/bindingdb_drug_multiview2048.pt --failed-output outputs/preparation/bindingdb_multiview_failed.csv
```

## Train and predict

Run from the repository root. Replace the dataset with bindingdb, biosnap, davis or kiba. Execute the stages in order:

```bash
python scripts/reproduce.py --dataset biosnap --mode preflight
python scripts/reproduce.py --dataset biosnap --mode train
python scripts/reproduce.py --dataset biosnap --mode predict
python scripts/reproduce.py --dataset biosnap --mode ensemble
python scripts/reproduce.py --dataset biosnap --mode metrics
```

Default `--protocol branch-audit` supplies the calibration/risk analyses (6/3/3/6 members). The separate performance protocol uses `--protocol performance` (six Raw-priority members per dataset). These protocols use different BioSNAP/Davis model members on identical evaluation pairs. Fixed fingerprint-pair weights are applied within seeds, then seeds are averaged; historical weight-selection provenance remains unverified. Do not interchange their outputs. Missing external features cause an explicit error.

`src/` contains reusable implementations; `scripts/` contains main entrypoints; `configs/` retains final and prerequisite settings. Full historical training-to-table reproduction and the reconstructed CUDA environment have not been independently certified.

Benchmark input CSVs are losslessly stored in `data/benchmark_inputs.tar.xz`; run `python scripts/unpack_data.py` before training. SHA256 checks verify the expanded files.

## Repository layout

- src/: model, data loading, losses, training and prediction implementations.
- scripts/: main runnable commands and input unpacking.
- configs/: fixed final and prerequisite configurations.
- data/: benchmark source notes, checksums and compressed benchmark inputs; no predictions or experimental results.
- environment.yaml and requirements.txt: reconstructed runtime dependencies.

Run commands from the repository root after cloning. The benchmark input archive is data storage only, not a trained checkpoint or experimental result.

## Pair experiments

The experimental training stack lives under `experiments/pair` to keep the original Raw and Adjusted entrypoints intact. It uses the benchmark inputs already in this repository. It does not contain model weights, cached features, scores or experiment reports.

Use the environment above and run `python scripts/unpack_data.py` from the repository root. Prepare the feature stores and confounder dictionaries specified in the four standard templates (`bindingdb.yaml`, `biosnap.yaml`, `davis.yaml` and `kiba.yaml`) under `experiments/pair/configs/`. The standard Pair templates use pooled ProtT5 features for BindingDB and BioSNAP, and simple protein stores for Davis and KIBA. Check each template for the exact file names. The Davis Adjusted controls use a separate residue-level template, `configs/davis_ablation.yaml`, relative to the Pair working directory. Run the generators below to expand the templates for seeds 7, 42 and 2024 before training. In the following Linux commands the relative data link shares the unpacked inputs.

```bash
cd experiments/pair
ln -s ../../data data
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs/checkpoints outputs/predictions outputs/ismb_audit_1216 outputs/metrics/paired_screening_closure
for d in bindingdb biosnap davis kiba; do
  inputs=(--train-csv data/processed/${d}_train.csv --valid-csv data/processed/${d}_valid.csv --test-csv data/processed/${d}_test.csv)
  python scripts/prepare_chemical_support_features.py "${inputs[@]}" --output-dir outputs/chemical_support_features_v2/$d
  python scripts/prepare_permuted_chemical_support_features.py "${inputs[@]}" --seed 20261118 --output-dir outputs/chemical_support_features_permuted_v2/$d
done
python scripts/prepare_chemical_support_experiment_configs.py --output-dir outputs/chemical_support_configs_20261118_v4
python scripts/prepare_pair_attribution_controls.py --output outputs/pair_attribution_controls_20261202
python scripts/prepare_pair_adjusted_ablation.py --output outputs/adjusted_controls
```

Use fresh output directories. The standard generator creates three arms per benchmark and seed (7, 42, 2024). The attribution generator covers positive-only, negative-only, leave-one-out and direct concatenation. The Adjusted generator creates matched component controls, including separate Davis references.

```bash
# One training and test run. Repeat for the other generated YAML files.
cfg=outputs/chemical_support_configs_20261118_v4/davis_chemical_support_seed7.yaml
python scripts/train.py --config "$cfg"
python - "$cfg" <<'PY'
import sys, yaml
from pathlib import Path
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
cfg['valid_csv'] = cfg['test_csv']
cfg['max_valid_samples'] = None
Path('outputs/test_config.yaml').write_text(yaml.safe_dump(cfg))
PY
python scripts/predict.py --config outputs/test_config.yaml --checkpoint outputs/checkpoints/chemical_support_davis_chemical_support_seed7.pt --output-prediction outputs/ismb_audit_1216/chemical_support_davis_chemical_support_seed7_test.csv
```

Use a separate test configuration for prediction only. After generating all 36 standard test exports, run the following from the same working directory.

```bash
python scripts/evaluate_chemical_support_three_arm.py --prediction-dir outputs/ismb_audit_1216 --output-dir outputs/three_arm
python scripts/evaluate_regular_support_only.py --output-dir outputs/support_only_regular_20261214
# Example for one seed, after all three corresponding checkpoints exist
python -m src.engine.pair_prism_feedback_inputs --dataset davis --seed 7 --cache outputs/feedback/davis_seed7/cache --teacher outputs/feedback/davis_seed7/teacher
cp outputs/feedback/davis_seed7/teacher/valid_predictions.csv outputs/ismb_audit_1216/davis_seed7_teacher.csv
python -m src.engine.pair_raw_head_feedback --cache outputs/feedback/davis_seed7/cache --teacher outputs/feedback/davis_seed7/teacher --checkpoint outputs/checkpoints/chemical_support_davis_base_seed7.pt --output outputs/feedback/davis_seed7/student
# After preparing all 12 validation teacher files as above
python scripts/audit_ismb_pair_1216.py
python scripts/audit_hcfp60_replay.py
```

For scaffold splits run `python scripts/prepare_bindingdb_cold_splits.py --dataset biosnap --kind scaffold --split-seed 2024` for each dataset. Train a separate backbone on each corresponding split before using the cache and frozen-head modules (`python -m src.engine.pair_scaffold_gpu_cache --help`, `python -m src.engine.pair_frozen_head --help`). The cold-screening scripts require the resulting split-specific support files and prediction exports at the paths defined in those scripts. Protein overlap checks similarly require cold-target predictions. External backbone adapters require their respective upstream packages. Generated files stay local.
