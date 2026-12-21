"""Synthetic reconstruction checks. No data, saved weights or training required."""

import unittest

import torch

from telemetry.models import VARIANTS, make_model
from telemetry.models.layers import SequenceCompressor


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, self.rng)
        torch.manual_seed(11)
        self.x = torch.randn(2, 100, 3)
        self.x[1, :, 0] = 3.0

    @torch.inference_mode()
    def test_variants(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                out = make_model(variant, 3).eval()(self.x)
                self.assertEqual(out["recon"].shape, (2, 100, 1))
                self.assertTrue(torch.isfinite(out["recon"]).all())
                for name in ("gate1", "gate2"):
                    gate = out[name]
                    if gate is not None:
                        self.assertEqual(gate.shape, (2, 3, 128))
                        self.assertTrue(((0 <= gate) & (gate <= 1)).all())
                        if name in variant and "fixed_" in variant:
                            self.assertTrue((gate == 0.5).all())

    @torch.inference_mode()
    def test_independent_target_and_cross_variate_control(self):
        other = self.x.clone()
        other[:, :, 1:] = torch.randn_like(other[:, :, 1:])
        model = make_model("full_retrain", 3).eval()
        output = model(self.x)
        self.assertEqual(output["enc_out"].shape, (2, 3, 128))
        torch.testing.assert_close(output["recon"], model(other)["recon"])
        control = make_model("full_attention", 3).eval()
        self.assertFalse(torch.allclose(control(self.x)["recon"], control(other)["recon"]))

    @torch.inference_mode()
    def test_last_patch_handling(self):
        tokens = torch.zeros(1, 13, 1)
        tokens[0, -1] = 3.0
        for variant, final in (("full_retrain", 0.0), ("tail_inclusive", 1.0),
                               ("adaptive_pool", 1.0)):
            with self.subTest(variant=variant):
                pool = SequenceCompressor(1, 2, variant)
                pool.projection = torch.nn.Identity()
                expected = torch.zeros(1, 6, 1)
                expected[0, -1] = final
                torch.testing.assert_close(pool(tokens), expected)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            make_model("unknown", 3)
        with self.assertRaises(ValueError):
            make_model("full_retrain", 0)
        with self.assertRaises(ValueError):
            make_model("tail_inclusive", 3, overrides={"stride": 4})
        with self.assertRaises(ValueError):
            make_model("full_retrain", 3)(self.x[:, :-1, :])


if __name__ == "__main__":
    unittest.main()
