"""Unit tests for the G4L action-level bootstrap implementation."""

import unittest
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.g4l_stats import StatsError, _bootstrap_fixed_seed, _bootstrap_seed_and_action, _load_provenance, discover_metrics


class G4LStatsTests(unittest.TestCase):
    @staticmethod
    def _write_fixture(root: Path, duplicate_sample: bool = False, drop_action: bool = False) -> None:
        actions = [{"action": f"A{index:03d}", "mse": 0.01 + index / 100000.0, "count": 1} for index in range(101)]
        samples = [
            {"sample_id": f"sample-{index:03d}", "action": f"A{index % 101:03d}", "mse": 0.02 + index / 100000.0}
            for index in range(694)
        ]
        if duplicate_sample:
            samples[1]["sample_id"] = samples[0]["sample_id"]
        if drop_action:
            actions.pop()
        for kind in ("endpoint", "selection_best"):
            for seed in (2024, 2025, 2026):
                for window in (2, 10):
                    payload = {
                        "seed": seed,
                        "window": window,
                        "checkpoint_kind": kind,
                        "sample_count": 694,
                        "action_count": 101,
                        "dataset": "UCF101",
                        "split": "evaluation",
                        "schema": "ucf101_evaluation_metrics_v1",
                        "config_sha256": "config",
                        "evaluation_manifest_sha256": "manifest",
                        "evaluation_cache_frames_sha256": "frames",
                        "evaluation_cache_rows_sha256": "rows",
                        "evaluation_cache_schema": "ucf101_evaluation_cache_v1",
                        "actions": actions,
                        "samples": samples,
                    }
                    name = f"metrics-seed{seed}-window{window}-{kind}.json"
                    (root / name).write_text(json.dumps(payload), encoding="utf-8")

    def test_fixed_seed_action_bootstrap_is_deterministic(self):
        short = np.ones((3, 101), dtype=float)
        long = short + 0.001
        first = _bootstrap_fixed_seed(short, long, 2000, 20261225)
        second = _bootstrap_fixed_seed(short, long, 2000, 20261225)
        self.assertEqual(first, second)
        self.assertEqual(first["bootstrap_scope"], "fixed_seed_action")
        self.assertAlmostEqual(first["delta_mean"], 0.001, places=12)
        self.assertGreater(first["delta_ci_low"], 0.0009)
        self.assertLess(first["delta_ci_high"], 0.0011)

    def test_seed_and_action_bootstrap_keeps_outer_seed_resampling_explicit(self):
        short = np.ones((3, 101), dtype=float)
        long = short + 0.001
        result = _bootstrap_seed_and_action(short, long, 2000, 20261226)
        self.assertEqual(result["bootstrap_scope"], "seed_and_action")
        self.assertAlmostEqual(result["delta_mean"], 0.001, places=12)
        self.assertEqual(result["bootstrap_mass_nonpositive"], 0.0)
        self.assertGreater(result["delta_ci_low"], 0.0009)
        self.assertLess(result["delta_ci_high"], 0.0011)

    def test_invalid_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            _bootstrap_fixed_seed(np.ones((2, 101)), np.ones((2, 101)), 1000, 1)
        with self.assertRaises(ValueError):
            _bootstrap_seed_and_action(np.ones((3, 100)), np.ones((3, 100)), 1000, 1)

    def test_discover_metrics_validates_complete_grid_and_sample_roster(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            metrics = discover_metrics(root)
            self.assertEqual(len(metrics), 12)
            self.assertEqual(len(next(iter(metrics.values()))["_sample_map"]), 694)

    def test_discover_metrics_rejects_duplicate_sample_or_missing_action(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root, duplicate_sample=True)
            with self.assertRaises(StatsError):
                discover_metrics(root)

    def test_discover_metrics_rejects_shared_metadata_or_action_mapping_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "metrics-seed2025-window10-endpoint.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["evaluation_cache_rows_sha256"] = "different"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(StatsError):
                discover_metrics(root)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            path = root / "metrics-seed2025-window10-endpoint.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["samples"][0]["action"] = "A100"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(StatsError):
                discover_metrics(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root, drop_action=True)
            with self.assertRaises(StatsError):
                discover_metrics(root)

    def test_provenance_is_portable_and_uses_metric_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_fixture(root)
            (root / "reindex").mkdir()
            (root / "reindex" / "reindex.json").write_text(json.dumps({
                "schema": "reindex_v1",
                "archive_sha256": "a" * 64,
                "tools": {"ffmpeg_version": "ffmpeg version 4.4.2", "ffmpeg_sha256": "b" * 64},
            }), encoding="utf-8")
            (root / "input-sha256.txt").write_text(
                "".join(("c" * 64 + "  /tmp/G4L-4090D-12.zip\n", "a" * 64 + "  /tmp/UCF101.rar\n")),
                encoding="utf-8",
            )
            metrics = discover_metrics(root)
            provenance = _load_provenance(root, metrics)
            self.assertEqual(provenance["config_sha256"], "config")
            self.assertEqual(provenance["archive_sha256"], "a" * 64)
            self.assertEqual(provenance["evaluation_package_sha256"], "c" * 64)
            self.assertNotIn("/tmp", json.dumps(provenance))
if __name__ == "__main__":
    unittest.main()
