"""Local run records, artifact hashes and restart checks."""
import csv
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(x) for x in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Nonfinite value cannot be silently written to a result")
    if isinstance(value, Path):
        return str(value)
    return value


def digest_object(obj):
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def completed(directory, identity):
    path = directory/'complete.json'
    if not path.exists():
        return False
    stamp = json.loads(path.read_text(encoding='utf-8'))
    if stamp['fingerprint'] != identity:
        raise ValueError(f'Existing results use different inputs/settings/code: {directory}; select a new --out')
    for name, expected in stamp['artifacts'].items():
        p = directory/name
        if not p.is_file() or file_hash(p) != expected:
            raise ValueError(f'Completed artifact changed: {p}')
    return True


def bind(directory, identity, record):
    directory.mkdir(parents=True, exist_ok=True)
    plan = directory/'plan.json'
    if not plan.exists() and any(directory.iterdir()):
        raise ValueError(f"Unrecognised nonempty output directory: {directory}")
    if plan.exists() and json.loads(plan.read_text(encoding='utf-8'))['fingerprint'] != identity:
        raise ValueError(f'Incomplete run has different settings: {directory}; choose a new output')
    atomic_json(plan, dict(fingerprint=identity, **record))


def commit(directory, identity, names):
    atomic_json(directory/'complete.json', dict(fingerprint=identity,
                artifacts={n: file_hash(directory/n) for n in names}))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
