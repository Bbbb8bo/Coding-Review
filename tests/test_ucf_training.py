"""Local contract tests for the G4L train/select implementation."""
import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from temporal_review.flow_residual import FlowResidual
from temporal_review.ucf_public import order_for_updates
from temporal_review.ucf_training import (
    ALLOWED_UPDATES,
    _action_metrics,
    _write_jsonl,
    flow_cache,
    train_case,
)


class UCFTrainingContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(8801)
        raw = rng.integers(0, 256, (3, 20, 1, 64, 64), dtype=np.uint8)
        cls.frames = raw.astype(np.float32) / np.float32(255)

    def test_flow_uses_history_only(self):
        first = flow_cache(self.frames)
        changed = self.frames.copy()
        changed[:, 10:] = 0
        second = flow_cache(changed)
        np.testing.assert_array_equal(first, second)

    def test_flow_rejects_non_quantized_cache(self):
        changed = self.frames.copy()
        changed[0, 0, 0, 0, 0] += np.float32(1e-5)
        with self.assertRaises(ValueError):
            flow_cache(changed)

    def test_order_is_seeded_and_shared_across_windows(self):
        a = order_for_updates(1390, 2025, 3000)
        b = order_for_updates(1390, 2025, 3000)
        c = order_for_updates(1390, 2026, 3000)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))
        self.assertEqual(a.shape, (24000,))
        self.assertTrue(np.all((a >= 0) & (a < 1390)))

    def test_action_balanced_aggregation(self):
        rows = [{"action": f"a{i:03d}"} for i in range(101)]
        rows += [{"action": "a000"}]
        scores, aggregate = _action_metrics(rows, np.array([float(i) for i in range(101)] + [101.0]))
        self.assertEqual(len(scores), 101)
        self.assertAlmostEqual(scores[0]["mse"], 50.5)
        self.assertAlmostEqual(aggregate, 50.5)

    def test_jsonl_evidence_writer_uses_text_mode_on_python312(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "selection_metrics.jsonl"
            _write_jsonl(path, [{"step": 0, "mse": 0.25}])
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"step": 0, "mse": 0.25},
            )

    def test_model_provenance_can_be_ufc(self):
        model = FlowResidual(2, 2025, dataset="UCF101",
                             manifest_sha256="a" * 64, config_sha256="b" * 64)
        self.assertEqual(model.spec.dataset, "UCF101")
        self.assertEqual(model.spec.manifest_sha256, "a" * 64)

    def test_only_pilot_and_formal_update_budgets_are_allowed(self):
        self.assertEqual(ALLOWED_UPDATES, (150, 3000))
        with self.assertRaises(ValueError):
            train_case([], np.empty((0, 20, 1, 64, 64), dtype=np.float32),
                       [], np.empty((0, 20, 1, 64, 64), dtype=np.float32),
                       seed=2024, window=2, updates=450,
                       manifest_sha256="a" * 64, config_sha256="b" * 64,
                       output="unused-g4l-test-output")


if __name__ == "__main__":
    unittest.main()
