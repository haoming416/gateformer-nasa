"""Compare threshold rules on the same score support, preserving case boundaries."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .inputs import jobs
from .rules import evaluate
from .strategies import DEFAULT_Q, Strategies, quantiles


METRICS = ("raw_p", "raw_r", "raw_f1", "pa_p", "pa_r", "pa_f1")
CASE_FIELDS = ("case_id", "session_id", "kind", "family", "strength")
EVENT_FIELDS = ("protocol", "run", "dataset", "entity", "rule", *CASE_FIELDS,
                "start", "end", "length", "hit", "delay")


def average(rows, name):
    values = [r[name] for r in rows if r[name] is not None]
    return mean(values) if values else None


def aggregate(tags, records, delays, macro=False):
    detection = normal = records
    if not macro and tags["dataset"].upper() == "ATTITUDE":
        detection = [r for r in records if r["kind"] != "clean"]
        normal = [r for r in records if r["kind"] == "clean"]
    metrics = {k: average(detection, k) for k in METRICS}
    counts = {k: sum(r[k] for r in normal) for k in ("fp", "normal", "false_runs")}
    hits = sum(r["hit"] for r in detection)
    events = sum(r["events"] for r in detection)
    return dict(**tags, **metrics, fpr=average(normal, "fpr"), **counts, hit=hits, events=events,
                event_recall=hits / events if events else None,
                median_delay_on_hits=median(delays) if delays else None)


def write(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(root, cache, out, qs=DEFAULT_Q, window=100):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    cases, events, entities, summary = [], [], [], []
    groups, delays = defaultdict(list), defaultdict(list)
    for tags, (calibration, native, tests) in jobs(root, cache):
        engine = Strategies(calibration, native, qs, window)
        by_rule, by_delay = defaultdict(list), defaultdict(list)
        for info, scores, ix, labels in tests:
            predictions, cutoffs = engine.predict(scores, ix)
            for rule, alarms in predictions.items():
                row, evt = evaluate(labels, alarms, ix)
                meta = dict(**tags, rule=rule, **info)
                case = dict(**meta, cutoff=cutoffs.get(rule), **row)
                cases.append(case)
                by_rule[rule].append(case)
                events.extend(dict(**meta, **item) for item in evt)
                by_delay[rule].extend(item["delay"] for item in evt if item["hit"])
        for rule, records in by_rule.items():
            if len(records) != len(tests):
                raise ValueError(f"Incomplete case coverage for {rule}")
            row = aggregate(dict(**tags, rule=rule, cases=len(tests)), records, by_delay[rule])
            entities.append(row)
            key = tags["protocol"], tags["run"], tags["dataset"], rule
            groups[key].append(row)
            delays[key].extend(by_delay[rule])
    if not entities:
        raise ValueError("Supply a score root or a NASA cache")
    for key, records in sorted(groups.items()):
        protocol, run, dataset, rule = key
        tags = dict(protocol=protocol, run=run, dataset=dataset, rule=rule, entities=len(records))
        summary.append(aggregate(tags, records, delays[key], macro=True))
    out.mkdir(parents=True)
    write(out / "cases.csv", cases)
    write(out / "events.csv", events, EVENT_FIELDS)
    write(out / "entities.csv", entities)
    write(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Offline rules use the complete test score stream. Native uses the saved cutoff "
        "or the test 0.995 quantile for a NASA cache without metadata. "
        "Offline-only runs replay only native, offline and past-only rules. "
        "Metrics are fractions. Attitude FPR uses clean records only."))
    parser.add_argument("--root", type=Path, help="Structure root or run containing full_retrain")
    parser.add_argument("--cache", type=Path, help="NASA replay run containing jobs/ni")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--q", type=quantiles, default=DEFAULT_Q, help="Comma-separated quantiles")
    parser.add_argument("--window", type=int, default=100, help="History for median shifts")
    args = parser.parse_args()
    if args.root is None and args.cache is None:
        parser.error("Specify --root, --cache or both")
    replay(args.root, args.cache, args.out, args.q, args.window)
    print(f"Threshold comparison saved to {args.out}")


if __name__ == "__main__":
    main()
