"""Contract tests for the frozen UCF101 independent evaluation boundary."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from ucf_evaluate import (CONFIG_SHA256, MANIFEST_SHA256, TRAIN_CONFIG_SHA256,
                          _manifest, read_config)
from temporal_review.flow_residual import FlowResidual
from temporal_review.public_models import state_hash
from temporal_review.ucf_evaluation import (_action_metrics, load_checkpoint,
                                             load_manifest)


MANIFEST = ROOT / "manifest" / "ucf101-evaluation-manifest-v1.json"
TRAIN_MANIFEST_SHA256 = "04082e644b12c4979b18d3dcb292f3bb0869291c60f83caa3f3e65b4d393f118"


class UCFEvaluationContract(unittest.TestCase):
    def test_frozen_config_and_manifest(self):
        config = read_config()
        self.assertEqual(config["evaluation_count"], 694)
        self.assertFalse(config["test_access"])
        payload = load_manifest(MANIFEST, expected_sha256=MANIFEST_SHA256)
        self.assertEqual(payload["counts"], {"evaluation": 694})
        self.assertEqual(len(payload["actions"]), 101)
        self.assertEqual(sum(payload["action_counts"].values()), 694)

    def test_manifest_rejects_role_tampering(self):
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        payload["rows"][0]["role"] = "test"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_manifest_rejects_row_order_tampering(self):
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        payload["rows"][0], payload["rows"][1] = payload["rows"][1], payload["rows"][0]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_action_balanced_aggregation(self):
        rows = [{"action": f"a{i:03d}"} for i in range(101)]
        rows.append({"action": "a000"})
        scores, aggregate = _action_metrics(
            rows, np.array([float(i) for i in range(101)] + [101.0]))
        self.assertEqual(len(scores), 101)
        self.assertAlmostEqual(scores[0]["mse"], 50.5)
        self.assertAlmostEqual(aggregate, 50.5)

    def test_checkpoint_provenance_roundtrip(self):
        model = FlowResidual(2, 2024, dataset="UCF101",
                             manifest_sha256=TRAIN_MANIFEST_SHA256,
                             config_sha256=TRAIN_CONFIG_SHA256)
        payload = {
            "schema": "ucf101_flow_residual_checkpoint_v1",
            "spec": dict(model.spec.__dict__), "step": 3000,
            "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model_sha256": state_hash(model),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(payload, path)
            restored, loaded = load_checkpoint(
                path, seed=2024, window=2,
                manifest_sha256=TRAIN_MANIFEST_SHA256,
                config_sha256=TRAIN_CONFIG_SHA256)
            self.assertEqual(loaded["step"], 3000)
            self.assertEqual(state_hash(restored), payload["model_sha256"])

    def test_checkpoint_rejects_wrong_window(self):
        model = FlowResidual(2, 2024, dataset="UCF101",
                             manifest_sha256=TRAIN_MANIFEST_SHA256,
                             config_sha256=TRAIN_CONFIG_SHA256)
        payload = {
            "schema": "ucf101_flow_residual_checkpoint_v1",
            "spec": dict(model.spec.__dict__), "step": 3000,
            "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model_sha256": state_hash(model),
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            torch.save(payload, path)
            with self.assertRaises(ValueError):
                load_checkpoint(path, seed=2024, window=10,
                                manifest_sha256=TRAIN_MANIFEST_SHA256,
                                config_sha256=TRAIN_CONFIG_SHA256)

    def test_manifest_digest_is_pinned(self):
        digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        self.assertEqual(digest, MANIFEST_SHA256)

    def test_decoder_rebound_manifest_lineage_is_accepted(self):
        config = read_config()
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        payload["source"] = dict(payload["source"])
        payload["source"].update({
            "decoder_reindex_schema": "g4l_evaluation_decoder_reindex_v1",
            "derived_from_manifest_sha256": MANIFEST_SHA256,
        })
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evaluation-manifest-v2.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded_path, loaded = _manifest(path, config)
            self.assertEqual(loaded_path, path.resolve())
            self.assertEqual(loaded["counts"], {"evaluation": 694})

    def test_decoder_rebound_manifest_wrong_lineage_is_rejected(self):
        config = read_config()
        payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        payload["source"] = dict(payload["source"])
        payload["source"].update({
            "decoder_reindex_schema": "g4l_evaluation_decoder_reindex_v1",
            "derived_from_manifest_sha256": "0" * 64,
        })
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evaluation-manifest-v2.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                _manifest(path, config)


if __name__ == "__main__":
    unittest.main()
