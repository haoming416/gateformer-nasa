"""Independent records for NASA telemetry and the six-target attitude protocol."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from .injection import FAMILIES, STRENGTHS, _verified_npz
from .preprocessing import AttitudePreprocessor, Preprocessor, SessionWindows

__all__ = [
    "NASA_ENTITIES", "Inputs", "InsufficientNormalData", "load_inputs",
    "SessionWindows", "Preprocessor", "AttitudePreprocessor",
]

# P-2 has two metadata rows and is excluded from the unique-ID protocol.
NASA_ENTITIES = {
    "SMAP": (
        "A-1", "A-2", "A-3", "A-4", "A-5", "A-6", "A-7", "A-8", "A-9", "B-1",
        "D-1", "D-11", "D-12", "D-13", "D-2", "D-3", "D-4", "D-5", "D-6", "D-7",
        "D-8", "D-9", "E-1", "E-10", "E-11", "E-12", "E-13", "E-2", "E-3", "E-4",
        "E-5", "E-6", "E-7", "E-8", "E-9", "F-1", "F-2", "F-3", "G-1", "G-2",
        "G-3", "G-4", "G-6", "G-7", "P-1", "P-3", "P-4", "P-7", "R-1", "S-1",
        "T-1", "T-2", "T-3",
    ),
    "MSL": (
        "C-2", "D-14", "D-15", "D-16", "F-4", "F-5", "F-7", "F-8", "M-1", "M-2",
        "M-3", "M-4", "M-5", "M-6", "M-7", "P-10", "P-11", "P-14", "P-15", "S-2",
        "T-12", "T-13", "T-4", "T-5", "T-8", "T-9",
    ),
}


class InsufficientNormalData(ValueError):
    """The specified split would leave too few nominal observations."""


@dataclass
class Inputs:
    train: list
    validation: list
    calibration: list
    provenance: dict
    case_loader: Callable[[], Iterator[dict]]
    expected_cases: list


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _matrix(a):
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or not a.size or a.dtype.kind not in "fiu":
        raise ValueError("Expected a nonempty real-valued matrix [time, channels]")
    a = np.asarray(a, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite input")
    return a


def _labels(path, dataset, entity, n):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["chan_id"] == entity]
    if len(rows) != 1 or rows[0]["spacecraft"] != dataset:
        raise ValueError(f"Expected one metadata row for {dataset}/{entity}")
    if int(rows[0]["num_values"]) != n:
        raise ValueError(f"Test length differs from metadata for {entity}")
    y = np.zeros(n, dtype=np.int8)
    for lo, hi in ast.literal_eval(rows[0]["anomaly_sequences"]):
        if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi < n:
            raise ValueError(f"Invalid inclusive anomaly interval for {entity}")
        y[lo:hi + 1] = 1
    return y


def _nasa(root, dataset, entity, independent):
    if entity not in NASA_ENTITIES[dataset]:
        raise ValueError(f"Unknown entity in the {dataset} protocol: {entity}")
    train_file = root / "train" / f"{entity}.npy"
    test_file = root / "test" / f"{entity}.npy"
    metadata = root / "labeled_anomalies.csv"
    a = _matrix(np.load(train_file, allow_pickle=False))
    n = len(a)
    if independent:
        c = max(300, math.ceil(n * 0.15))
        v = max(110, math.ceil(n * 0.10))
        t = n - v - c
    else:
        c = 0
        t = min(round(n * 0.9), n - 110)
        v = n - t
    if t < 110:
        raise InsufficientNormalData(
            f"{dataset}/{entity}: {n} nominal rows leave fewer than 110 for training "
            f"with {v} validation and {c} calibration rows"
        )

    def case_loader():
        x = _matrix(np.load(test_file, allow_pickle=False))
        if len(x) < 100 or x.shape[1] != a.shape[1]:
            raise ValueError(f"Test data for {entity} need >=100 rows and {a.shape[1]} columns")
        y = _labels(metadata, dataset, entity, len(x))
        index = np.arange(len(x), dtype=np.int64)
        # NASA files provide ordered sample indices, without physical timestamps.
        yield dict(case_id=entity, session_id=entity, kind="observed", family=None,
                   strength=None, data=x, labels=y, timestamp_ns=index, source_row_numbers=index)

    provenance = dict(train_sha256=_sha256(train_file), test_sha256=_sha256(test_file),
                      metadata_sha256=_sha256(metadata), split_row=t, time_base="sample index",
                      test_scope=dict(mission=dataset, entity=entity))
    if independent:
        provenance["matched_normal_boundaries"] = [0, t, t + v, n]
    return Inputs([(entity + "_train", a[:t])], [(entity + "_validation", a[t:t + v])],
                  [(entity + "_calibration", a[t + v:])] if c else [],
                  provenance, case_loader, [entity])


def _attitude(root, entity):
    if not re.fullmatch(r"target_[0-5]", entity):
        raise ValueError("Attitude entity must be target_0 through target_5")
    target = int(entity[-1])
    order = [target] + [i for i in range(6) if i != target]
    path = root / "dataset_manifest.json"
    m = json.loads(path.read_text(encoding="utf-8-sig"))
    sessions = {s["session_id"]: s for s in m["sessions"]}
    allocation = m["allocation"]
    seen = set()
    for split, count in (("train", 14), ("validation", 2), ("calibration", 2), ("test", 6)):
        ids = allocation[split]
        if len(ids) != count or len(set(ids)) != count or seen.intersection(ids):
            raise ValueError(f"Incorrect or overlapping attitude {split} allocation")
        if any(sid not in sessions or sessions[sid]["split"] != split for sid in ids):
            raise ValueError(f"Attitude session metadata disagree with {split} allocation")
        seen.update(ids)
    if len(m["sessions"]) != len(seen):
        raise ValueError("Unexpected attitude session count")
    if len({s["file"] for s in sessions.values()}) != len(seen):
        raise ValueError("Repeated file across attitude sessions")

    def read(entry):
        a = _verified_npz(root, m, entry["file"])
        x = _matrix(a["data"])
        if x.shape[1] != 6 or any(a[k].shape != (len(x),) for k in
                                  ("label", "modified_mask", "timestamp_ns", "source_row_numbers")):
            raise ValueError("Expected six channels with aligned labels, masks and timestamps")
        if not np.isin(a["label"], [0, 1]).all():
            raise ValueError("Nonbinary attitude labels")
        a["data"] = np.ascontiguousarray(x[:, order])
        return a

    parts = {}
    for split in ("train", "validation", "calibration"):
        parts[split] = []
        for sid in allocation[split]:
            a = read(sessions[sid])
            if np.any(a["label"]) or np.any(a["modified_mask"]):
                raise ValueError("Nominal split contains interventions")
            parts[split].append((sid, a["data"]))

    selected = [c for c in m["cases"] if c["target_column_original"] in (None, target)]
    expected = {(sid, "clean", None, None, None) for sid in allocation["test"]}
    expected.update((sid, "synthetic", target, family, strength)
                    for sid in allocation["test"] for family in FAMILIES for strength in STRENGTHS)
    actual = {(c["session_id"], c["kind"], c["target_column_original"], c["family"], c["strength"])
              for c in selected}
    ids = [c["case_id"] for c in selected]
    if actual != expected or len(ids) != len(expected) or len(set(ids)) != len(ids):
        raise ValueError(f"Missing, duplicated or misplaced attitude cases for {entity}")

    def case_loader():
        for c in selected:
            a = read(c)
            if c["kind"] == "clean" and (
                c["file"] != sessions[c["session_id"]]["file"] or
                np.any(a["label"]) or np.any(a["modified_mask"])
            ):
                raise ValueError("Invalid clean attitude test case")
            yield dict(c, data=a["data"], labels=a["label"], timestamp_ns=a["timestamp_ns"],
                       source_row_numbers=a["source_row_numbers"])

    provenance = dict(dataset_manifest_sha256=_sha256(path), files=m["files"],
                      source_sha256={sid: s["source_csv_sha256"] for sid, s in sessions.items()},
                      column_order=order, allocation=allocation)
    return Inputs(parts["train"], parts["validation"], parts["calibration"], provenance,
                  case_loader, ids)


def load_inputs(root: Path, dataset: str, entity: str, independent: bool = False) -> Inputs:
    """Load raw sessions and expose test labels lazily via case_loader().

    For NASA, root contains train/, test/ and labeled_anomalies.csv. Independent
    mode reserves a third nominal segment for calibration. For attitude, root
    contains dataset_manifest.json and the prepared sessions/ and cases/ trees.
    The attitude protocol always includes separate calibration sessions.
    """
    dataset = dataset.upper()
    root = Path(root).resolve()
    if dataset == "ATTITUDE":
        return _attitude(root, entity)
    if dataset not in NASA_ENTITIES:
        raise ValueError("Dataset must be SMAP, MSL or ATTITUDE")
    return _nasa(root, dataset, entity, independent)
