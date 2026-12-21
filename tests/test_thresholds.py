"""Synthetic fixtures only."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from telemetry.thresholds import Strategies, evaluate
from telemetry.thresholds.__main__ import replay


def save_case(base, dataset="SMAP", source="independent", variant="full_retrain"):
    path = base / variant / dataset / "unit" / "eval"
    path.mkdir(parents=True)
    mask = np.array([False, True, True, True])
    if source != "offline":
        np.savez(path / "calibration_a.npz", scores=[np.nan, 0., .5, 1.], mask=mask)
    reference = {"threshold": 1., "source": source}
    (path / "threshold.json").write_text(json.dumps(reference))
    attitude = dataset == "ATTITUDE"
    rows = [{"case_id": "test", "kind": "synthetic" if attitude else "observed"}]
    np.savez(path / "test.npz", scores=[np.nan, 1., 0., 2.], labels=[0, 0, 1, 1], mask=mask)
    if attitude:
        rows.append({"case_id": "normal", "kind": "clean"})
        np.savez(path / "normal.npz", scores=np.zeros(4), labels=np.zeros(4), mask=mask)
    (path / "metrics.json").write_text(json.dumps(rows))
    return path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class ThresholdTests(unittest.TestCase):
    def test_gap_breaks_event(self):
        row, events = evaluate([0, 1, 1, 1], [1, 0, 1, 0], [0, 1, 2, 5])
        self.assertEqual((row["events"], row["hit"], row["fp"]), (2, 1, 1))
        self.assertEqual([event["delay"] for event in events], [1, None])
        self.assertAlmostEqual(row["raw_r"], 1 / 3)
        self.assertAlmostEqual(row["pa_r"], 2 / 3)
        with self.assertRaises(ValueError):
            evaluate([1, 0], [0, 1], [1, 1])

    def test_online_history(self):
        engine = Strategies([("cal", np.arange(200))], 100, window=2)
        old, _ = engine.predict([1, 3, 7, 8], [0, 1, 5, 6])
        new, _ = engine.predict([1, 3, 7, 500], [0, 1, 5, 6])
        self.assertEqual(len(old), 23)
        self.assertEqual(old["past_only_q995_w1000"].tolist(), [False, True, False, True])
        for name in old:
            if not name.startswith("offline_"):
                np.testing.assert_array_equal(old[name][:3], new[name][:3])

    def test_structure_and_legacy_cache(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "structure"
            run = root / "jobs" / "example"
            save_case(run, variant="other")
            save_case(run)
            save_case(run, dataset="ATTITUDE")
            cache = base / "cache" / "jobs" / "ni" / "MSL" / "unit"
            cache.mkdir(parents=True)
            np.savez(cache / "arrays.npz", validation_scores=[0, 1], validation_mask=[1, 1],
                     test_scores=[1, 2], test_labels=[0, 1], test_mask=[1, 1])
            out = base / "new"
            replay(root, base / "cache", out)
            rows = read(out / "summary.csv")
            self.assertEqual(len(rows), 3 * 23)
            native = {r["dataset"]: r for r in rows if r["rule"] == "native"}
            self.assertEqual(native["MSL"]["protocol"], "validation_cache")
            self.assertEqual(native["ATTITUDE"]["fpr"], "0.0")
            self.assertEqual(native["SMAP"]["fpr"], "1.0")
            self.assertEqual(native["ATTITUDE"]["raw_f1"], "0.5")
            self.assertEqual(native["SMAP"]["median_delay_on_hits"], "1")
            self.assertTrue(read(out / "events.csv"))
            with self.assertRaises(FileExistsError):
                replay(root, None, out)

    def test_direct_offline_and_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_case(root, source="offline")
            save_case(root, dataset="MSL", source="validation")
            replay(root, None, root / "out")
            rows = read(root / "out" / "entities.csv")
            offline = [r for r in rows if r["protocol"] == "offline"]
            self.assertEqual(len(offline), 6)
            self.assertFalse(any(r["rule"].startswith("normal_") for r in offline))
            self.assertEqual(sum(r["protocol"] == "validation" for r in rows), 23)

    def test_missing_scores(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = save_case(root)
            (path / "metrics.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "metrics.json"):
                replay(root, None, root / "new")
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
