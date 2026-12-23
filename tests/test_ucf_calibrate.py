"""Synthetic, CPU-only checks of the count-aware calibration path."""
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from temporal_review.ucf_layout import CalibrationLayout
from tools import ucf_calibrate as cal


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = CalibrationLayout((14,)*88+(13,)*7+(12,)*3+(11,)+(10,)*2,
                                       (3,)*96+(2,)*5)

    def test_digest_and_batches(self):
        self.assertEqual(self.layout.sizes, (1390,298))
        evidence = cal.layout_evidence(self.layout)
        encoded = json.dumps(self.layout.payload(), sort_keys=True, separators=(",", ":"))
        self.assertEqual(evidence["counts_sha256"], hashlib.sha256(encoded.encode()).hexdigest())
        self.assertEqual((evidence["selection_batches"], evidence["last_size"]), (38,2))
        reordered = CalibrationLayout(self.layout.train_counts, self.layout.selection_counts[::-1])
        self.assertNotEqual(evidence, cal.layout_evidence(reordered))

    def test_equal_action_weight_even_with_a_partial_batch(self):
        losses = np.zeros(298)
        losses[-2:] = 1.
        self.assertAlmostEqual(cal.mean_by_class(losses, self.layout), 1/101)
        self.assertNotAlmostEqual(cal.mean_by_class(losses, self.layout), losses.mean())
        with self.assertRaises(ValueError):
            cal.mean_by_class(losses[:-2], self.layout)
        self.assertAlmostEqual(cal.mean_by_class(np.arange(9.), 3), 4.)

    def test_all_batches_contribute(self):
        seen = []
        def fake_batch(data, ids, *args):
            seen.extend(ids.tolist())
            losses = torch.tensor(ids >= 296, dtype=torch.float32).reshape(-1,1,1,1,1)
            return losses, None, torch.zeros_like(losses)

        class FakeModel:
            window = 10

            def eval(self):
                pass

            def predict(self, x, flow):
                return x

        with patch.object(cal, "batch", fake_batch):
            errors = cal.risks(FakeModel(), (range(298), None), "cpu")
        self.assertEqual(seen, list(range(298)))
        self.assertAlmostEqual(cal.mean_by_class(errors, self.layout), 1/101)

    def test_permutations_cross_epoch(self):
        rng = np.random.Generator(np.random.PCG64(2024))
        a = rng.permutation(1390)
        b = rng.permutation(1390)
        order = cal.short_order(1390, 2024, 3000)
        self.assertEqual(order.shape, (3000,8))
        np.testing.assert_array_equal(order.ravel()[:2780], np.concatenate([a,b]))
        np.testing.assert_array_equal(order[173], np.concatenate([a[-6:],b[:2]]))

    def test_probe_uses_five_errors_then_averages(self):
        state = cal.FlowResidual(10, 2024).state_dict()
        archive = (b"[0.0]", state, 0.5)
        select = (range(298), None)
        for recompute, count in ((False, 5), (True, 6)):
            values = [np.full(298, k/10) for k in range(1, count+1)]
            with patch.object(cal, "risks", side_effect=values) as risks, \
                    patch.object(cal, "mean_by_class", wraps=cal.mean_by_class) as means:
                self.assertGreater(cal.run_probe(archive, select, "cpu", self.layout, recompute), 0)
            self.assertEqual(risks.call_count, count)
            np.testing.assert_allclose(means.call_args.args[0], np.mean(values[-5:], axis=0))
            self.assertIs(means.call_args.args[1], self.layout)


if __name__ == "__main__":
    unittest.main()
