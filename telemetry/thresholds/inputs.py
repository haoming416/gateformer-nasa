"""Score files from the reconstruction network only. All indices are zero-based."""
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def series(data, prefix=""):
    scores, mask = data[prefix + "scores"], data[prefix + "mask"]
    if (scores.ndim != 1 or mask.shape != scores.shape or not np.isin(mask, [0, 1]).all()
            or not mask.any()):
        raise ValueError("Expected aligned 1D scores and a nonempty binary mask")
    ix = np.flatnonzero(mask)
    values = scores[ix].astype(float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite score on the evaluation support")
    return values, ix


def case(data, info, cutoff, prefix=""):
    scores, ix = series(data, prefix)
    labels = data[prefix + "labels"]
    if labels.shape != data[prefix + "mask"].shape or not np.isin(labels[ix], [0, 1]).all():
        raise ValueError("Invalid test labels")
    if info["kind"] == "clean" and labels[ix].any():
        raise ValueError("Anomaly in a nominal case")
    key = "old_raw_prediction" if prefix else "raw_prediction"
    if key in data and not np.array_equal(data[key][ix], scores >= cutoff):
        raise ValueError("Cannot reproduce saved alarms for " + info["case_id"])
    return info, scores, ix, labels[ix]


def load_eval(path, dataset, entity):
    reference = read_json(path / "threshold.json")
    cutoff = float(reference["threshold"])
    if reference.get("comparison", ">=") != ">=":
        raise ValueError("Expected a >= threshold comparison")
    source = reference.get("source", "independent")
    if source == "disjoint normal calibration only":
        source = "independent"
    if source not in ("independent", "validation", "offline"):
        raise ValueError(f"Unknown calibration source {source}")
    files = {p.stem[len("calibration_"):]: p for p in sorted(path.glob("calibration_*.npz"))}
    order = reference.get("sessions", sorted(files))
    plan = path.parent / "plan.json"
    if "sessions" not in reference and plan.exists():
        allocation = read_json(plan).get("inputs", {}).get("allocation", {})
        order = allocation.get("calibration", order)
    if source == "offline":
        if files:
            raise ValueError("Unexpected calibration files for an offline-only run")
        order = []
    elif not files or len(order) != len(set(order)) or set(order) != set(files):
        raise ValueError("Missing or inconsistent calibration files")
    calibration = []
    for session in order:
        with np.load(files[session], allow_pickle=False) as data:
            scores, _ = series(data)
            calibration.append((session, scores))
    rows = read_json(path / "metrics.json")
    tests = {p.stem: p for p in path.glob("*.npz") if p not in files.values()}
    if not rows or len(rows) != len(tests) or {r["case_id"] for r in rows} != set(tests):
        raise ValueError("Test files do not match metrics.json")
    cases = []
    for row in rows:
        if (row.get("dataset", dataset) != dataset or row.get("entity", entity) != entity
                or row.get("variant", "full_retrain") != "full_retrain"):
            raise ValueError("Case does not belong to this run")
        info = {k: row.get(k) for k in ("case_id", "session_id", "kind", "family", "strength")}
        if not info["kind"]:
            info["kind"] = "observed"
        with np.load(tests[info["case_id"]], allow_pickle=False) as data:
            cases.append(case(data, info, cutoff))
    return source, (calibration, cutoff, cases)


def load_cache(path, dataset, entity):
    record = path / "entity.json"
    row = read_json(record) if record.exists() else {}
    if (row.get("method", "ni") != "ni" or row.get("dataset", dataset) != dataset
            or row.get("entity", entity) != entity):
        raise ValueError("Cache identity mismatch")
    info = dict(case_id=entity, session_id=entity, kind="observed", family=None, strength=None)
    with np.load(path / "arrays.npz", allow_pickle=False) as data:
        val, _ = series(data, "validation_")
        x, _ = series(data, "test_")
        # Legacy NASA caches used the complete test stream for the native cutoff.
        cutoff = float(row.get("old_threshold", np.quantile(x, .995)))
        test = case(data, info, cutoff, "test_")
    return "validation_cache", ([(entity, val)], cutoff, [test])


def jobs(root, cache):
    """Keep each run and calibration source separate, including incomplete rosters."""
    for base, model, reader, patterns in (
        (root, "full_retrain", load_eval, ("jobs/*/", "*/", "")),
        (cache, "ni", load_cache, ("*/jobs/", "jobs/", "")),
    ):
        if base is None:
            continue
        base = Path(base).resolve()
        datasets = ("SMAP", "MSL", "ATTITUDE") if model == "full_retrain" else ("SMAP", "MSL")
        found = set()
        for pattern in patterns:
            for path in sorted(base.glob(pattern + model + "/*/*")):
                if not path.is_dir():
                    continue
                group = path.parents[2]
                run = group.parent.name if group.name == "jobs" else group.name
                dataset, entity = path.parent.name, path.name
                if dataset.upper() not in datasets:
                    continue
                key = run, dataset, entity
                if key in found:
                    raise ValueError(f"Duplicate job {key} under {base}")
                found.add(key)
                directory = path / "eval" if model == "full_retrain" else path
                try:
                    protocol, inputs = reader(directory, dataset, entity)
                except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                    raise ValueError(f"{directory}: {exc}") from exc
                yield dict(protocol=protocol, run=run, dataset=dataset, entity=entity), inputs
        if not found:
            raise ValueError(f"No {model} score directories under {base}")
