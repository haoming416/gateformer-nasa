"""Synthetic fixtures for the telemetry loaders and preprocessing contracts."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from telemetry.data import (
    NASA_ENTITIES, AttitudePreprocessor, InsufficientNormalData, Preprocessor,
    SessionWindows, load_inputs,
)
from telemetry.injection import MEASUREMENT_NAMES, inject_case, prepare_injected


class TestNASA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for part, n in (("train", 1000), ("test", 150)):
            (self.root / part).mkdir()
            np.save(self.root / part / "A-1.npy", np.arange(n))
        self.csv = self.root / "labeled_anomalies.csv"
        self.csv.write_text(
            'chan_id,spacecraft,anomaly_sequences,num_values\n'
            'A-1,SMAP,"[[4,5],[5,7],[149,149]]",150\n', encoding="utf-8"
        )

    def test_inclusive_union_and_chronological_splits(self):
        self.assertEqual({k: len(v) for k, v in NASA_ENTITIES.items()}, {"SMAP": 53, "MSL": 26})
        self.assertNotIn("P-2", NASA_ENTITIES["SMAP"])
        for independent, lengths in ((False, [890, 110]), (True, [590, 110, 300])):
            inputs = load_inputs(self.root, "SMAP", "A-1", independent)
            arrays = [x for _, x in inputs.train + inputs.validation + inputs.calibration]
            self.assertEqual([len(x) for x in arrays], lengths)
            np.testing.assert_array_equal(np.concatenate(arrays), np.arange(1000)[:, None])
            case, = inputs.case_loader()
            self.assertEqual(case["data"].shape, (150, 1))
            self.assertEqual(np.flatnonzero(case["labels"]).tolist(), [4, 5, 6, 7, 149])

    def test_invalid_inputs(self):
        np.save(self.root / "train/A-1.npy", np.zeros(519))
        with self.assertRaises(InsufficientNormalData):
            load_inputs(self.root, "SMAP", "A-1", True)
        self.csv.write_text(self.csv.read_text() + 'A-1,SMAP,[],150\n')
        with self.assertRaisesRegex(ValueError, "one metadata row"):
            list(load_inputs(self.root, "SMAP", "A-1").case_loader())
        np.save(self.root / "test/A-1.npy", np.zeros((150, 2)))
        with self.assertRaisesRegex(ValueError, "columns"):
            list(load_inputs(self.root, "SMAP", "A-1").case_loader())


class TestPreprocessing(unittest.TestCase):
    def test_train_only_scaling_and_session_local_filter(self):
        train = [("train", np.array([[0, 3], [2, 3]]))]
        proc = AttitudePreprocessor(train)
        self.assertEqual(proc.record()["alpha"], 0.8)
        np.testing.assert_allclose(proc.transform(np.array([[1, 3], [3, 5]])), [[0, 0], [1.6, 1.6]])
        np.testing.assert_allclose(proc.transform(np.array([[11, 4]])), [[10, 1]])
        scale = Preprocessor("minmax", train)
        np.testing.assert_allclose(scale.transform(np.array([[4, 4]])), [[2, 1]])

    def test_windows_do_not_span_records(self):
        records = [(str(i), np.full((n, 1), i, dtype=np.float32)) for i, n in enumerate([3, 2, 4])]
        windows = SessionWindows(records, 3)
        self.assertEqual(windows.counts, [1, 0, 2])
        self.assertEqual([windows.locate(i) for i in range(3)], [(0, 0), (2, 0), (2, 1)])
        np.testing.assert_equal(windows[1][0].numpy(), np.full((3, 1), 2.0))
        with self.assertRaises(IndexError):
            windows[3]


class TestAttitude(unittest.TestCase):
    def test_unobservable_shift_retains_intended_label(self):
        x = np.zeros((200, 6), dtype=np.float32)
        y, labels, changed, _ = inject_case(x, 0, "level_shift", "medium", 0.0, "test")
        np.testing.assert_equal(x, y)
        self.assertTrue(labels.any())
        self.assertFalse(changed.any())

    def test_prepare_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "csv", Path(tmp) / "prepared"
            src.mkdir()
            for h in range(24):
                file = src / f"2000.01.01.{h:02}.00.00.csv"
                with file.open("w", encoding="gb18030", newline="") as stream:
                    rows = csv.writer(stream)
                    rows.writerow(["time", "a", "b", "c", "d", *MEASUREMENT_NAMES])
                    for i in range(120):
                        rows.writerow([f"01:01 {h:02}:00:00:{i:03}", 0, 0, 0, 0, *range(i, i + 6)])
            m = prepare_injected(src, dst)
            for independent in (True, False):
                inputs = load_inputs(dst, "ATTITUDE", "target_5", independent)
                self.assertEqual([len(inputs.train), len(inputs.validation), len(inputs.calibration)],
                                 [14, 2, 2])
                self.assertEqual(len(inputs.expected_cases), 78)
            clean, spike, *rest = inputs.case_loader()
            np.testing.assert_equal(clean["data"][0], [5, 0, 1, 2, 3, 4])
            np.testing.assert_equal(spike["data"][:, 1:], clean["data"][:, 1:])
            np.testing.assert_equal(spike["data"][:, 0] != clean["data"][:, 0], spike["labels"])
            self.assertEqual(len(rest), 76)
            m["allocation"]["validation"][0] = m["allocation"]["train"][0]
            (dst / "dataset_manifest.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                load_inputs(dst, "ATTITUDE", "target_5")
