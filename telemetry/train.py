"""Run a target-channel reconstruction experiment on local data."""
import argparse
from copy import deepcopy
from pathlib import Path
import re
import sys

import numpy as np
import torch

from .data import (
    NASA_ENTITIES, AttitudePreprocessor, InsufficientNormalData, Preprocessor, load_inputs,
)
from .engine import DEFAULTS, WINDOW, score_session, session_seed, train, validate_settings
from .io import (
    atomic_json, atomic_npz, bind, commit, completed, digest_object, file_hash, seed_all,
)
from .models import VARIANTS, make_model
from .thresholds import evaluate

ENTITIES = {**NASA_ENTITIES, "ATTITUDE": tuple(f"target_{i}" for i in range(6))}


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value) or value.startswith("calibration_"):
        raise ValueError(f"Invalid session or case ID {value!r}")
    return value


def evaluate_cases(model, initial, inputs, processor, directory, record):
    destination = directory / "eval"
    destination.mkdir(exist_ok=True)
    settings = record["settings"]
    source = record["protocol"]
    q = record["q"]

    def score(sid, data, paired=None):
        return score_session(model, data, processor, record["device"], settings["batch_size"],
                             session_seed(settings["seed"], sid), paired=paired)

    parts = {"independent": inputs.calibration, "validation": inputs.validation, "offline": []}
    refs = []
    for sid, data in parts[source]:
        scores, mask = score(sid, data)
        refs.append(scores[mask])
        atomic_npz(destination / f"calibration_{safe_id(sid)}.npz", scores=scores, mask=mask)
    if source != "offline" and not refs:
        raise ValueError("Missing nominal reference for the selected calibration protocol")
    cutoff = float(np.quantile(np.concatenate(refs), q)) if refs else None
    if source == "offline" and len(inputs.expected_cases) != 1:
        raise ValueError("Offline calibration requires one NASA test series per entity")
    results = []
    for case in inputs.case_loader():
        name = safe_id(case["case_id"])
        labels = np.asarray(case["labels"])
        if labels.shape != (len(case["data"]),) or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"Invalid labels for {name}")
        paired = None
        if initial is not None:
            paired = (initial, directory / "features" / f"{name}.csv.gz", labels)
        scores, mask = score(case["session_id"], case["data"], paired=paired)
        if source == "offline":
            cutoff = float(np.quantile(scores[mask], q))
        pred = mask & (scores >= cutoff)
        row, _ = evaluate(labels[mask], pred[mask], np.flatnonzero(mask))
        info = {k: case[k] for k in ("case_id", "session_id", "kind", "family", "strength")}
        results.append(dict(dataset=record["dataset"], entity=record["entity"],
                            variant=record["variant"], threshold=cutoff, **info, **row))
        atomic_npz(destination / f"{name}.npz", scores=scores, mask=mask, labels=labels,
                   raw_prediction=pred, timestamp_ns=case["timestamp_ns"],
                   source_row_numbers=case["source_row_numbers"])
    if not results or sorted(r["case_id"] for r in results) != sorted(inputs.expected_cases):
        raise ValueError("Incomplete test coverage")
    atomic_json(destination / "threshold.json", dict(threshold=cutoff, q=q, source=source,
                comparison=">=", sessions=[sid for sid, _ in parts[source]]))
    atomic_json(destination / "metrics.json", results)


def run_one(args, entity, device, settings):
    inputs = load_inputs(args.root, args.dataset, entity, independent=args.protocol == "independent")
    if args.dataset == "ATTITUDE":
        processor = AttitudePreprocessor(inputs.train, alpha=args.alpha)
    else:
        processor = Preprocessor("raw", inputs.train)
    package = Path(__file__).parent
    code = {p.relative_to(package).as_posix(): file_hash(p) for p in package.rglob("*.py")}
    record = dict(dataset=args.dataset, entity=entity, variant=args.variant, inputs=inputs.provenance,
                  device=device, settings=settings, protocol=args.protocol, q=args.q, window=WINDOW,
                  preprocess=processor.record(), features=args.features, code=code,
                  python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__)
    identity = digest_object(record)
    directory = args.out / args.variant / args.dataset / entity
    if completed(directory, identity):
        print(f"Already complete: {directory}")
        return
    bind(directory, identity, record)
    seed_all(settings["seed"])
    model = make_model(args.variant, inputs.train[0][1].shape[1], device=device)
    train(model, inputs, processor, directory / "train", identity, settings, device)
    initial = None
    if args.features:
        initial = deepcopy(model)
        initial.load_state_dict(torch.load(directory / "train" / "epoch_0000.pth",
                                           map_location=device, weights_only=True))
    evaluate_cases(model, initial, inputs, processor, directory, record)
    artifacts = [p.relative_to(directory).as_posix() for p in sorted(directory.rglob("*"))
                 if p.is_file() and p.name != "resume.pth"]
    commit(directory, identity, artifacts)
    print(f"Complete: {directory}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Prepared dataset directory")
    parser.add_argument("--out", type=Path, required=True, help="Separate run directory")
    parser.add_argument("--dataset", type=str.upper, choices=ENTITIES, required=True)
    parser.add_argument("--entity", required=True, help="Entity ID, target_0 through target_5, or all")
    parser.add_argument("--variant", choices=VARIANTS, default="full_retrain")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--protocol", choices=("independent", "validation", "offline"),
                        default="independent", help="Threshold reference, default independent")
    parser.add_argument("--q", type=float, default=0.995, help="Score quantile")
    parser.add_argument("--alpha", type=float, help="Attitude EMA current-sample weight, default 0.8")
    parser.add_argument("--features", action="store_true", help="Save paired full-model target tokens")
    for name, default in DEFAULTS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    args = parser.parse_args(argv)
    if args.dataset == "ATTITUDE" and args.protocol != "independent":
        parser.error("Attitude uses independent calibration sessions")
    if args.alpha is not None and args.dataset != "ATTITUDE":
        parser.error("--alpha applies to ATTITUDE only")
    if args.alpha is None:
        args.alpha = 0.8
    if args.features and args.variant != "full_retrain":
        parser.error("--features requires full_retrain")
    if not 0 < args.q < 1:
        parser.error("Require 0 < q < 1")
    args.root, args.out = args.root.resolve(), args.out.resolve()
    if not args.root.is_dir():
        parser.error("Dataset directory does not exist")
    if args.out.is_relative_to(args.root) or args.root.is_relative_to(args.out):
        parser.error("Use separate input and output directories")
    entities = ENTITIES[args.dataset]
    if args.entity != "all":
        if args.entity not in entities:
            parser.error(f"Unknown {args.dataset} target {args.entity!r}")
        entities = (args.entity,)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    settings = {k: getattr(args, k) for k in DEFAULTS}
    validate_settings(settings)
    torch.set_num_threads(settings["threads"])
    skipped = []
    for entity in entities:
        try:
            run_one(args, entity, device, settings)
        except InsufficientNormalData as exc:
            if args.entity != "all":
                raise
            skipped.append(entity)
            print(f"Skipped: {exc}", flush=True)
    print(f"Completed {len(entities) - len(skipped)}/{len(entities)}. Skipped: {skipped}")
    if len(skipped) == len(entities):
        raise SystemExit("No eligible entities")


if __name__ == "__main__":
    main()
