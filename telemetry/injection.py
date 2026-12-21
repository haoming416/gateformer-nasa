"""Prepare the six-target attitude protocol from 24 nominal ground sessions.

Each GB18030 CSV contains one record. Include YYYY.MM.DD.HH.MM.SS in
the filename and use DD:MM HH:MM:SS:fff in field 0. Fields 5 through 10
are zero-based and must match MEASUREMENT_NAMES. Samples retain their
original timestamps. Output goes to a new directory outside the CSV tree.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np


SCIENTIFIC_SCOPE = "real ground normal background with synthetic anomalies; not real fault confirmation"
SEED = 20260914
WINDOW = 100
MEASUREMENT_INDICES = tuple(range(5, 11))
MEASUREMENT_NAMES = ("俯仰轴角速度(°/s)", "滚转轴角速度(°/s)", "偏航轴角速度(°/s)",
                     "俯仰轴角度(°)", "滚转轴角度(°)", "偏航轴角度(°)")
FAMILIES = ("point_spike", "level_shift", "drift", "stuck_at")
STRENGTHS = {"low": .1, "medium": .3, "high": .5}


def _require(value, message):
    if not value:
        raise ValueError(message)


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _array_hash(a):
    a = np.ascontiguousarray(a)
    return _sha(str(a.dtype).encode() + repr(a.shape).encode() + a.tobytes())


def _safe_path(root, name):
    _require(isinstance(name, str) and bool(name), "Missing relative artifact path")
    name = name.replace("\\", "/")
    p = PurePosixPath(name)
    _require(not p.is_absolute() and ".." not in p.parts and ":" not in name and bool(p.parts),
             "Unsafe artifact path")
    path = (root / p.as_posix()).resolve()
    _require(path.is_relative_to(root), "Artifact path escapes dataset root")
    return path


def _timestamp(value, filename_date):
    match = re.fullmatch(r"(\d{1,2}):(\d{1,2}) (\d{1,2}):(\d{2}):(\d{2}):(\d{1,3})", value)
    _require(match is not None, f"Unrecognized CSV timestamp: {value}")
    day, month, hour, minute, second, millisecond = map(int, match.groups())
    # Calendar coordinates only: original timezone is not provided or inferred.
    stamp = datetime(filename_date.year, month, day, hour, minute, second, millisecond * 1000)
    _require(stamp.date() == filename_date.date(), "CSV date differs from filename date")
    delta = stamp - datetime(1970, 1, 1)
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


def read_session(path, session_id):
    path = Path(path)
    blob = path.read_bytes()
    match = re.search(r"(\d{4}\.\d{2}\.\d{2}\.\d{2}\.\d{2}\.\d{2})", path.name)
    _require(match is not None, "CSV filename must include its recording date/time")
    file_time = datetime.strptime(match.group(1), "%Y.%m.%d.%H.%M.%S")
    reader = csv.reader(io.StringIO(blob.decode("gb18030"), newline=""))
    header = next(reader)
    _require(len(header) >= 11 and tuple(header[i] for i in MEASUREMENT_INDICES) == MEASUREMENT_NAMES,
             "First six positional response measurements do not match the declared schema")
    data, stamps, source_rows, repeated_headers, widths = [], [], [], [], Counter()
    for row in reader:
        widths[len(row)] += 1
        if row == header or (row and row[0] == header[0]):
            _require(row == header, "Unexpected partial repeated header")
            repeated_headers.append(reader.line_num)
            continue
        _require(len(row) >= 11, f"CSV row lacks positional measurements: {path.name}:{reader.line_num}")
        values = [float(row[i]) for i in MEASUREMENT_INDICES]
        _require(np.isfinite(values).all(), "Nonfinite original measurement")
        data.append(values)
        stamps.append(_timestamp(row[0], file_time))
        source_rows.append(reader.line_num)
    raw = np.asarray(data, dtype=np.float64)
    _require(raw.ndim == 2 and raw.shape[1] == 6 and len(raw) > 0, "No CSV measurements")
    a = raw.astype(np.float32)
    _require(np.isfinite(a).all(), "Source measurement overflows float32")
    stamps = np.asarray(stamps, dtype=np.int64)
    intervals = np.diff(stamps)
    _require((intervals > 0).all(), "Session timestamps must be strictly increasing; no silent sort/deduplication")
    metadata = {
        "session_id": session_id, "source_filename": path.name, "source_csv_sha256": _sha(blob),
        "source_bytes": len(blob), "encoding": "gb18030_strict", "filename_start_local": file_time.isoformat(),
        "rows": len(a), "source_column_indices_zero_based": list(MEASUREMENT_INDICES),
        "measurement_names": list(MEASUREMENT_NAMES), "header_columns": len(header),
        "data_row_width_counts": dict(sorted(widths.items())),
        "duplicate_header_names": {k: [i for i, name in enumerate(header) if name == k]
                                   for k, count in Counter(header).items() if count > 1 and k},
        "repeated_header_source_rows_ignored": repeated_headers,
        "time_encoding": "int64 calendar nanoseconds from a naive 1970 epoch; timezone unspecified, not asserted UTC",
        "first_timestamp_original": str(stamps[0]), "last_timestamp_original": str(stamps[-1]),
        "timestamp_delta_ms": {"min": float(intervals.min() / 1e6),
                               "median": float(np.median(intervals) / 1e6),
                               "max": float(intervals.max() / 1e6)} if len(intervals) else None,
        "sampling": "Observed irregular stored timestamps retained; no 10 Hz assumption or resampling",
        "float32_representation": {
            "all_finite": True,
            "maximum_absolute_conversion_error_per_column": np.max(np.abs(a.astype(np.float64) - raw), axis=0).tolist(),
            "converted_values_differ_from_float64_per_column": (a.astype(np.float64) != raw).sum(axis=0).tolist(),
            "distinct_float64_values_per_column": [len(np.unique(raw[:, i])) for i in range(6)],
            "distinct_float32_values_per_column": [len(np.unique(a[:, i])) for i in range(6)]},
        "normality_source": "Source records assumed nominal by protocol.",
        "session_boundary": "Each original CSV is one session; storage concatenation does not authorize cross-session windows"}
    return metadata, a, stamps, np.asarray(source_rows, dtype=np.int64)


def _robust_scales(arrays):
    # Training observations only, including short sessions with no L100 windows.
    train = np.concatenate(arrays).astype(np.float64)
    median = np.median(train, axis=0)
    mad = np.median(np.abs(train - median), axis=0) / .6744897501960817
    q25, q75 = np.quantile(train, [.25, .75], axis=0)
    iqr = (q75 - q25) / 1.3489795003921634
    scale = np.maximum(mad, iqr)
    return {"source": "All nominal training observations only; validation, calibration and test excluded",
            "rule": "max(MAD / 0.6744897501960817, IQR / 1.3489795003921634), no nonzero fallback",
            "training_observations": len(train), "median": median.tolist(), "scaled_mad": mad.tolist(),
            "scaled_iqr": iqr.tolist(), "scale": scale.tolist(),
            "exact_zero_scale_columns": np.flatnonzero(scale == 0).tolist(),
            "zero_scale_policy": "Retain zero-scale targets and cases, record unchanged/nonrepresentable interventions; do not inflate amplitudes, select another column, or remove difficult cases"}


def inject_case(clean, target, family, strength, scale, session_id):
    """One intervention on a fresh clean copy; labels describe intended operation."""
    _require(clean.dtype == np.float32 and clean.ndim == 2 and clean.shape[1] == 6,
             "Injection input must be float32 [T,6]")
    _require(type(target) is int and 0 <= target < 6 and family in FAMILIES
             and strength in STRENGTHS and np.isfinite(scale) and scale >= 0, "Invalid frozen injection parameters")
    n = len(clean)
    _require(n > WINDOW, "Test session must provide eligible endpoints after the L100 warmup")
    start = WINDOW + (n - WINDOW) // 4
    duration = 1 if family == "point_spike" else max(8, int(np.floor((n - WINDOW) * .4)))
    _require(start + duration <= n, "Test session too short for fixed intervention interval; no silent relocation")
    end = start + duration
    # Signs are fixed by session, target and family, shared by all strength tiers.
    stream = int.from_bytes(hashlib.sha256(f"{session_id}/{target}/{family}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(np.random.SeedSequence([SEED, stream]))
    sign = int(rng.choice([-1, 1]))
    amplitude = sign * STRENGTHS[strength] * scale
    before = clean[start:end, target].astype(np.float64)
    if family in ("point_spike", "level_shift"):
        requested = before + amplitude
        formula = "observed clean target + signed multiplier * training robust scale"
    elif family == "drift":
        requested = before + amplitude * (np.arange(1, duration + 1, dtype=np.float64) / duration)
        formula = "observed clean target + signed multiplier * training robust scale * linear ramp [1/duration,1]"
    else:
        requested = np.full(duration, float(clean[start - 1, target]) + amplitude)
        formula = "hold preceding clean target + signed multiplier * training robust scale throughout interval; synthetic freeze with offset, no assigned physical fault mechanism"
    after = requested.astype(np.float32)
    _require(np.isfinite(after).all(), "Fixed injection overflows float32; cannot silently adjust strength")
    injected = clean.copy()
    injected[start:end, target] = after
    labels = np.zeros(n, dtype=np.int64)
    labels[start:end] = 1
    modified = np.any(injected != clean, axis=1)
    requested_changes = requested != before
    survived = after.astype(np.float64) != before
    details = {"family": family, "strength": strength, "multiplier": STRENGTHS[strength],
               "training_scale": float(scale), "signed_amplitude": float(amplitude), "sign": sign,
               "rng_root_seed": SEED, "rng_stream": f"{session_id}/{target}/{family}",
               "start_zero_based": start, "end_exclusive": end, "duration_samples": duration,
               "placement_rule": "start = 100 + floor((n-100)*0.25); one point for spike, otherwise max(8,floor((n-100)*0.4)); separate clean copy per family/strength",
               "formula": formula, "target_column_original": target, "target_name": MEASUREMENT_NAMES[target],
               "csv_column_zero_based": MEASUREMENT_INDICES[target],
               "original_values_float32_promoted": before.tolist(),
               "requested_values_float64": requested.tolist(), "modified_values_float32_promoted": after.astype(np.float64).tolist(),
               "float32_representability": {
                   "all_finite": True, "requested_changed_points": int(requested_changes.sum()),
                   "effective_changed_points": int(survived.sum()),
                   "requested_changes_lost_to_rounding": int((requested_changes & ~survived).sum()),
                   "maximum_absolute_rounding_error": float(np.max(np.abs(requested - after.astype(np.float64)))),
                   "training_scale_exact_zero": scale == 0,
                   "entire_case_unobservable_after_float32": not bool(modified.any())},
               "truth_definition": "Binary intended synthetic-operation interval, not confirmed real fault labels and not a promise every labeled sample numerically changed. modified_mask records exact float32 changes separately.",
               "before_array_sha256": _array_hash(clean), "after_array_sha256": _array_hash(injected)}
    return injected, labels, modified, details


def prepare_injected(source_dir, output_dir):
    """Prepare all six targets, 6 clean sessions and 432 synthetic cases deterministically."""
    source, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    _require(not output.is_relative_to(source), "Output must be separate from original CSV tree")
    if output.exists():
        raise FileExistsError("Prepared data require a new output directory; never overwrite a frozen bundle")
    paths = list(source.glob("*.csv"))
    _require(len(paths) == 24, "This fixed protocol requires 24 nominal CSV sessions")
    # Assign the session ID by acquisition order, independent of any filename prefix.
    parsed = [read_session(path, None) for path in paths]
    parsed.sort(key=lambda x: x[0]["filename_start_local"])
    _require(len({p[0]["filename_start_local"] for p in parsed}) == len(paths),
             "Session start times must be distinct")
    _require(all(p[0]["rows"] >= 110 for p in parsed[18:]),
             "Test sessions need at least 110 samples for the fixed intervention")
    for i, (metadata, *_rest) in enumerate(parsed):
        metadata["session_id"] = f"session_{i:02d}"
        metadata["split"] = "train" if i < 14 else "validation" if i < 16 else "calibration" if i < 18 else "test"
        metadata["available_L100_windows"] = max(0, metadata["rows"] - WINDOW + 1)
        metadata["retained_but_no_L100_windows"] = metadata["rows"] < WINDOW
    _require(all(p[0]["rows"] > WINDOW for p in parsed[14:]), "Fixed held-out sessions are too short")
    scales = _robust_scales([p[1] for p in parsed[:14]])
    output.mkdir(parents=True, exist_ok=False)
    files = {}

    def save_npz(name, **values):
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **values)
        files[name] = _sha(path.read_bytes())
        return files[name]

    sessions, cases = [], []
    for metadata, clean, stamps, rows in parsed:
        sid = metadata["session_id"]
        metadata["file"] = f"sessions/{sid}.npz"
        metadata["sha256"] = save_npz(metadata["file"], data=clean, label=np.zeros(len(clean), dtype=np.int64),
                                     modified_mask=np.zeros(len(clean), dtype=bool), timestamp_ns=stamps,
                                     source_row_numbers=rows)
        metadata["array_sha256"] = _array_hash(clean)
        metadata["source_slice_zero_based_end_exclusive"] = [0, len(clean)]
        metadata["first_csv_source_row_one_based"] = int(rows[0])
        metadata["last_csv_source_row_one_based"] = int(rows[-1])
        sessions.append(metadata)
        if metadata["split"] != "test":
            continue
        cases.append({"case_id": f"clean_{sid}", "session_id": sid, "kind": "clean", "family": None,
                      "strength": None, "target_column_original": None, "file": metadata["file"],
                      "sha256": metadata["sha256"], "case_manifest_file": None,
                      "purpose": "Unmodified all-normal test negative control; evaluate normal-point FPR separately"})
        for target in range(6):
            for family in FAMILIES:
                for strength in STRENGTHS:
                    injected, labels, modified, details = inject_case(clean, target, family, strength,
                                                                    scales["scale"][target], sid)
                    case_id = f"target_{target}_{sid}_{family}_{strength}"
                    name = f"cases/{case_id}.npz"
                    after_sha = save_npz(name, data=injected, label=labels, modified_mask=modified,
                                         timestamp_ns=stamps, source_row_numbers=rows)
                    start, end = details["start_zero_based"], details["end_exclusive"]
                    details.update(case_id=case_id, session_id=sid, scientific_scope=SCIENTIFIC_SCOPE,
                                   source_csv_filename=metadata["source_filename"], source_csv_sha256=metadata["source_csv_sha256"],
                                   before_file=metadata["file"], before_file_sha256=metadata["sha256"],
                                   after_file=name, after_file_sha256=after_sha,
                                   intervention_source_rows_one_based=rows[start:end].tolist(),
                                   intervention_timestamp_ns_local_clock=stamps[start:end].tolist(),
                                   first_affected_timestamp_ns_local_clock=int(stamps[start]),
                                   last_affected_timestamp_ns_local_clock=int(stamps[end - 1]),
                                   actual_time_between_first_and_last_affected_samples_seconds=float((stamps[end - 1] - stamps[start]) / 1e9))
                    detail_name = f"cases/{case_id}.json"
                    _dump(output / detail_name, details)
                    files[detail_name] = _sha((output / detail_name).read_bytes())
                    cases.append({"case_id": case_id, "session_id": sid, "kind": "synthetic", "family": family,
                                  "strength": strength, "target_column_original": target, "target_name": MEASUREMENT_NAMES[target],
                                  "file": name, "sha256": after_sha, "case_manifest_file": detail_name,
                                  "effective_changed_points": int(modified.sum()),
                                  "intended_positive_points": int(labels.sum()),
                                  "entire_case_unobservable_after_float32": not bool(modified.any())})
    allocation = {split: [s["session_id"] for s in sessions if s["split"] == split]
                  for split in ("train", "validation", "calibration", "test")}
    manifest = {
        "schema": "ground_normal_synthetic_v1", "preparation_version": "v2_smaller_relative_amplitudes", "status": "prepared_not_trained", "scientific_scope": SCIENTIFIC_SCOPE,
        "normality_source": "This protocol requires 24 nominal ground recordings.",
        "window": WINDOW, "injection_seed": SEED, "target_columns": list(range(6)),
        "target_names": list(MEASUREMENT_NAMES), "source_csv_indices_zero_based": list(MEASUREMENT_INDICES),
        "source_csv_count": len(paths),
        "source_rows_total": sum(s["rows"] for s in sessions), "sessions": sessions, "allocation": allocation,
        "split_rule": "Chronological sessions: 14 train, 2 validation, 2 calibration, 6 test",
        "short_session_policy": "Short train records contribute to scaling but yield no windows.",
        "session_boundary_rule": "Windows stay within records.",
        "preprocessing": "GB18030, measurement fields 5..10, float32, original timestamps.",
        "normal_scale": scales, "families": list(FAMILIES), "strengths": STRENGTHS,
        "case_policy": "Each case starts from a clean copy with one intervention. "
                       "The three amplitudes share placement and sign within a family and target.",
        "cases": cases, "unique_clean_test_sessions": 6, "synthetic_cases": len(cases) - 6,
        "cases_per_target_including_clean": 78,
        "degenerate_cases": [c["case_id"] for c in cases if c.get("entire_case_unobservable_after_float32")],
        "files": files, "generator_sha256": _sha(Path(__file__).read_bytes()),
        "limitations": ["Cases from a shared clean session are dependent.",
                        "Multipliers express fractions of the training scale.",
                        "Labels describe intended interventions. See modified_mask for actual changes."]}
    _dump(output / "dataset_manifest.json", manifest)
    _dump(output / "complete.json", {"status": "prepared_not_trained", "scientific_scope": SCIENTIFIC_SCOPE,
                                     "dataset_manifest_sha256": _sha((output / "dataset_manifest.json").read_bytes()),
                                     "files": {"dataset_manifest.json": _sha((output / "dataset_manifest.json").read_bytes()), **files}})
    return manifest


def _verified_npz(root, manifest, name):
    path = _safe_path(root, name)
    blob = path.read_bytes()
    _require(name in manifest["files"] and _sha(blob) == manifest["files"][name], f"Dataset artifact hash mismatch: {name}")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def inspect_prepared(data_root):
    """Verify every prepared file by bytes only; do not load test values or labels."""
    root = Path(data_root).resolve()
    manifest_blob = (root / "dataset_manifest.json").read_bytes()
    completion_blob = (root / "complete.json").read_bytes()
    m, completion = json.loads(manifest_blob), json.loads(completion_blob)
    _require(m["schema"] == "ground_normal_synthetic_v1" and m["status"] == "prepared_not_trained"
             and m["scientific_scope"] == SCIENTIFIC_SCOPE
             and completion["status"] == "prepared_not_trained"
             and _sha(manifest_blob) == completion["dataset_manifest_sha256"], "Invalid prepared dataset completion")
    expected = {"dataset_manifest.json": _sha(manifest_blob), **m["files"]}
    _require(completion["files"] == expected, "Prepared completion/file list mismatch")
    for name, digest in expected.items():
        _require(_sha(_safe_path(root, name).read_bytes()) == digest, f"Prepared file hash mismatch: {name}")
    data_files = {**expected, "complete.json": _sha(completion_blob)}
    targets = []
    for column, name in enumerate(m["target_names"]):
        case_ids = [c["case_id"] for c in m["cases"] if c["target_column_original"] in (None, column)]
        _require(len(case_ids) == len(set(case_ids)) == 78, "Target test case coverage mismatch")
        targets.append({"target_column": column, "name": name, "expected_case_ids": case_ids})
    return {"data_files": data_files, "targets": targets, "case_policy": m["case_policy"],
            "scientific_scope": m["scientific_scope"], "manifest_file": "dataset_manifest.json",
            "manifest_sha256": _sha(manifest_blob), "schema": m["schema"], "allocation": m["allocation"],
            "normal_scale": m["normal_scale"], "source_csv_count": m["source_csv_count"],
            "source_csv_hashes": {s["source_filename"]: s["source_csv_sha256"] for s in m["sessions"]},
            "window": m["window"], "injection_seed": m["injection_seed"],
            "normality_source": m["normality_source"], "limitations": m["limitations"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    m = prepare_injected(args.source_dir, args.output_dir)
    print(json.dumps({"status": m["status"], "source_rows_total": m["source_rows_total"],
                      "allocation": m["allocation"], "synthetic_cases": m["synthetic_cases"],
                      "normal_scale": m["normal_scale"]["scale"], "scientific_scope": SCIENTIFIC_SCOPE}, ensure_ascii=False))


if __name__ == "__main__":
    main()
