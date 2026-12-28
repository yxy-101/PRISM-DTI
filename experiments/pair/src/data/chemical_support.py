"""Leakage-conscious local chemical support features from training labels."""

from __future__ import annotations

from collections import defaultdict
import csv
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


SUPPORT_COLUMNS = (
    "support_target_rate",
    "support_log_count",
    "support_positive_similarity",
    "support_negative_similarity",
    "support_available",
)


def attach_support_sidecar(records: List[Dict], path: Path) -> None:
    """Attach a keyed support CSV to dataset records, rejecting ambiguity."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Missing chemical-support sidecar: %s" % path)
    support = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"drug_id", "target_id", *SUPPORT_COLUMNS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Chemical-support sidecar missing columns: %s" % sorted(missing))
        for row in reader:
            key = (str(row["drug_id"]).strip(), str(row["target_id"]).strip())
            if key in support:
                raise ValueError("Duplicate chemical-support key: %s" % (key,))
            support[key] = {column: float(row[column]) for column in SUPPORT_COLUMNS}
    missing_keys = []
    for record in records:
        key = (str(record["drug_id"]), str(record["target_id"]))
        values = support.get(key)
        if values is None:
            missing_keys.append(key)
        else:
            record.update(values)
    if missing_keys:
        raise ValueError("Chemical-support sidecar lacks %d rows; first=%s" % (len(missing_keys), missing_keys[0]))


class ChemicalSupportBank:
    """Build target-local Morgan-neighbour features from train rows only.

    Query rows are excluded by drug ID within each target. This prevents a
    training row from retrieving its own labelled molecule as a perfect
    neighbour. Validation/test rows only query the immutable training bank.
    """

    def __init__(self, train_records: Iterable[Dict], smoothing: float = 20.0) -> None:
        self.smoothing = float(smoothing)
        if self.smoothing < 0:
            raise ValueError("smoothing must be nonnegative")
        structures: Dict[str, str] = {}
        rows = []
        for record in train_records:
            drug = str(record["drug_id"])
            smiles = str(record["smiles"])
            if drug in structures and structures[drug] != smiles:
                raise ValueError("A drug ID maps to conflicting SMILES: " + drug)
            structures[drug] = smiles
            rows.append((drug, str(record["target_id"]), int(record["label"])))
        self.fingerprints = {}
        self.structures = structures
        generator = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
        for drug, smiles in structures.items():
            mol = Chem.MolFromSmiles(smiles)
            self.fingerprints[drug] = generator.GetFingerprint(mol) if mol is not None else None
        self.total = len(rows)
        self.positive = sum(label for _, _, label in rows)
        self.global_rate = self.positive / max(1, self.total)
        self.counts = defaultdict(lambda: [0, 0])
        self.neighbours = defaultdict(lambda: [[], []])
        for drug, target, label in rows:
            positive, count = self.counts[target]
            self.counts[target] = [positive + label, count + 1]
            fp = self.fingerprints[drug]
            if fp is not None:
                self.neighbours[target][label].append((drug, fp))

    def transform(self, records: Iterable[Dict]) -> np.ndarray:
        records = list(records)
        result = np.zeros((len(records), len(SUPPORT_COLUMNS)), dtype=np.float32)
        for i, record in enumerate(records):
            drug, target = str(record["drug_id"]), str(record["target_id"])
            positive, count = self.counts[target]
            rate = (positive + self.smoothing * self.global_rate) / (
                count + self.smoothing
            ) if count + self.smoothing else self.global_rate
            smiles = str(record["smiles"])
            if drug in self.structures and self.structures[drug] != smiles:
                raise ValueError("Query drug ID maps to a conflicting SMILES: " + drug)
            fp = self.fingerprints.get(drug)
            if drug not in self.fingerprints:
                molecule = Chem.MolFromSmiles(smiles)
                fp = AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(molecule) if molecule is not None else None
            pos_refs = [(rid, rfp) for rid, rfp in self.neighbours[target][1] if rid != drug]
            neg_refs = [(rid, rfp) for rid, rfp in self.neighbours[target][0] if rid != drug]
            pos_sim = max(DataStructs.BulkTanimotoSimilarity(fp, [v for _, v in pos_refs]), default=0.0) if fp is not None else 0.0
            neg_sim = max(DataStructs.BulkTanimotoSimilarity(fp, [v for _, v in neg_refs]), default=0.0) if fp is not None else 0.0
            result[i] = (rate, np.log1p(count), pos_sim, neg_sim,
                         float(fp is not None and (pos_sim > 0.0 or neg_sim > 0.0)))
        return result
