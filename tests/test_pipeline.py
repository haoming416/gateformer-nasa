"""Use small arrays to exercise the file contracts without fitting a model."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from telemetry.data import Preprocessor
from telemetry.engine import DEFAULTS, score_session, train
from telemetry.thresholds.__main__ import replay
from telemetry.train import main


class ZeroReconstruction(torch.nn.Module):
    def forward(self, x):
        return {"recon": torch.zeros_like(x[:, :, :1])}


def save_initial(model, inputs, processor, directory, identity, settings, device):
    directory.mkdir()
    torch.save(model.state_dict(), directory / "epoch_0000.pth")


class PipelineTests(unittest.TestCase):
    def test_overlap_and_support(self):
        x = np.arange(220, dtype=np.float32).reshape(110, 2)
        processor = Preprocessor("raw", [("example", x)])
        scores, mask = score_session(ZeroReconstruction(), x, processor, "cpu", 4, 0)
        np.testing.assert_array_equal(scores, x[:, 0] ** 2)
        np.testing.assert_array_equal(mask, np.arange(110) >= 100)

    def test_restart_without_optimizer_updates(self):
        data = [("session", np.ones((104, 1), np.float32))]
        inputs = SimpleNamespace(train=data, validation=data)
        processor = Preprocessor("raw", data)

        class Scale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.5))

            def forward(self, x):
                return {"recon": self.weight * x}

        with TemporaryDirectory() as tmp, patch("torch.optim.Adam.step") as step:
            model = Scale()
            directory = Path(tmp) / "train"
            options = dict(DEFAULTS, epochs=1)
            args = (model, inputs, processor, directory, "synthetic", options, "cpu")
            with patch("telemetry.engine.commit", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    train(*args)
            summary = train(*args)
            self.assertEqual(summary["epochs_completed"], 1)
            self.assertEqual(summary["best_val_loss"], 0.25)
            self.assertEqual(train(*args), summary)
            step.assert_called_once()
            self.assertEqual(model.weight.item(), 0.5)

    def test_evaluation_and_replay(self):
        with TemporaryDirectory() as tmp, patch("telemetry.train.train", side_effect=save_initial) as fit:
            root = Path(tmp) / "data"
            for part, n in (("train", 1300), ("test", 250)):
                (root / part).mkdir(parents=True)
                x = np.random.default_rng(42).normal(size=(n, 1)).astype("float32")
                np.save(root / part / "A-1.npy", x)
            (root / "labeled_anomalies.csv").write_text(
                'chan_id,spacecraft,anomaly_sequences,num_values\n'
                'A-1,SMAP,"[[212,215]]",250\n', encoding="utf-8")
            for protocol in ("independent", "validation", "offline"):
                out = Path(tmp) / protocol
                args = ["--dataset", "SMAP", "--entity", "A-1", "--root", str(root),
                        "--out", str(out), "--protocol", protocol, "--device", "cpu", "--features"]
                main(args)
                run = out / "full_retrain" / "SMAP" / "A-1"
                with gzip.open(run / "features" / "A-1.csv.gz", "rt") as file:
                    pairs = np.loadtxt(file, delimiter=",", skiprows=1)
                self.assertEqual(pairs.shape, (151, 257))
                np.testing.assert_array_equal(pairs[:, 1:129], pairs[:, 129:])
                np.testing.assert_array_equal(pairs[:, 0], np.arange(151) >= 113)
                stamp = json.loads((run / "eval" / "threshold.json").read_text())
                self.assertEqual(stamp["source"], protocol)
                report = Path(tmp) / (protocol + "_report")
                replay(out, None, report)
                self.assertTrue((report / "summary.csv").is_file())
                main(args)
                with self.assertRaises(ValueError):
                    main(args + ["--q", "0.99"])
            self.assertEqual(fit.call_count, 3)


if __name__ == "__main__":
    unittest.main()
