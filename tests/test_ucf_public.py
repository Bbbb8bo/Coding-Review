"""Metadata-only tests for the UCF101 train/select input contract."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from temporal_review.public_models import ModelSpec
from temporal_review.ucf_public import load_manifest, order_for_updates


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT.parent / "management/acceptance/G4/G4L/study-manifest-v2.json"


class UCFPublicContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest(MANIFEST)

    def test_frozen_counts_and_roles(self):
        self.assertEqual(len(self.manifest["rows"]), 1688)
        self.assertEqual(sorted(self.manifest["counts"]["train"]),
                         [10] * 2 + [11] + [12] * 3 + [13] * 7 + [14] * 88)
        self.assertEqual(sorted(self.manifest["counts"]["selection"]),
                         [2] * 5 + [3] * 96)
        self.assertEqual(self.manifest["rows"][0]["role"], "train")
        self.assertEqual(self.manifest["rows"][-1]["role"], "selection")
        self.assertNotIn("evaluation", {row["role"] for row in self.manifest["rows"]})

    def test_order_is_reproducible_and_keeps_full_batches(self):
        first = order_for_updates(1390, 2024, 3000)
        second = order_for_updates(1390, 2024, 3000)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (24000,))
        self.assertTrue(np.all((first >= 0) & (first < 1390)))
        self.assertEqual(len(set(first[:8].tolist())), 8)
        self.assertFalse(np.array_equal(first[:8], first[8:16]))

    def test_ucf_model_spec_is_explicit(self):
        spec = ModelSpec(
            family="simvp_lite_v1", window=10, seed=2024, dataset="UCF101",
            manifest_sha256=self.manifest["coverage_sha256"],
            config_sha256=self.manifest["protocol_sha256"],
        )
        self.assertEqual(spec.dataset, "UCF101")

    def test_evaluation_row_is_rejected(self):
        payload = copy.deepcopy(self.manifest)
        payload["rows"][0]["role"] = "evaluation"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_unknown_manifest_field_is_rejected(self):
        payload = copy.deepcopy(self.manifest)
        payload["unexpected"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
