"""Regression tests for the local SimVPv2-gSTA adapter."""

import unittest

import torch

from temporal_review.simvp_v2_gsta import SimVPConfig, SimVPV2GSTA, architecture_manifest, parameter_count
from temporal_review.standard_training import StandardPredictor, StandardSpec, _objective, _optim


class TestSimVPv2GSTA(unittest.TestCase):
    def test_architecture_manifest_is_frozen(self):
        for dataset in ("KTH", "MovingMNIST"):
            for window in (2, 10):
                config = SimVPConfig(dataset, window)
                model = SimVPV2GSTA(config)
                manifest = architecture_manifest(config)
                self.assertEqual(manifest["architecture_id"], "simvp_v2_gsta_adapter_v1")
                self.assertEqual(manifest["parameter_count"], parameter_count(model))
                self.assertEqual(manifest["input_length"], window)
                self.assertEqual(manifest["output_length"], 10)

    def test_forward_shape_and_range(self):
        torch.set_num_threads(1)
        for window in (2, 10):
            config = SimVPConfig("KTH", window)
            model = SimVPV2GSTA(config).eval()
            with torch.no_grad():
                output = model(torch.rand(1, window, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (1, 10, 1, 64, 64))
            self.assertTrue(torch.isfinite(output).all())

    def test_capacity_override_is_bound_and_preserves_shape(self):
        for dataset, window, hid_t in (("KTH", 2, 280), ("KTH", 10, 64),
                                       ("MovingMNIST", 2, 512), ("MovingMNIST", 10, 448)):
            config = SimVPConfig(dataset, window, hid_t_override=hid_t)
            model = SimVPV2GSTA(config).eval()
            manifest = architecture_manifest(config)
            self.assertEqual(manifest["model"]["hid_T"], hid_t)
            self.assertEqual(manifest["parameter_count"], parameter_count(model))
            with torch.no_grad():
                output = model(torch.rand(1, window, 1, 64, 64))
            self.assertEqual(tuple(output.shape), (1, 10, 1, 64, 64))

    def test_one_update_is_finite_and_changes_weights(self):
        torch.set_num_threads(1)
        spec = StandardSpec("simvp_v2_gsta_adapter_v1", 2, 2024, "KTH", "a" * 64, "b" * 64)
        torch.manual_seed(2024)
        model = StandardPredictor(spec)
        optimizer = _optim(model)
        x = torch.rand(1, 2, 1, 64, 64)
        y = torch.rand(1, 10, 1, 64, 64)
        before = next(model.parameters()).detach().clone()
        logits, prediction = model.forward_with_logits(x)
        loss = _objective(logits, y)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(prediction).all())
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, next(model.parameters()).detach()))


if __name__ == "__main__":
    unittest.main()
