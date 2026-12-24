"""Metadata-only tests for the UCF101 train/select input contract."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from temporal_review.public_models import ModelSpec
from temporal_review.public_loader import pixel_hash
from temporal_review.ucf_public import (EXPECTED_MANIFEST_SHA256, load_cache,
                                        load_manifest, order_for_updates, sha_file)
import temporal_review.ucf_public as public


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

    def test_pinned_manifest_digest_rejects_same_protocol_mutation(self):
        payload = copy.deepcopy(self.manifest)
        payload["rows"][0]["action"] = "YoYo"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(payload), encoding="utf8")
            with self.assertRaises(ValueError):
                load_manifest(path, expected_sha256=EXPECTED_MANIFEST_SHA256)

    def test_completed_cache_roundtrip_and_row_tamper_rejection(self):
        rng = np.random.default_rng(119)
        frames = rng.random((2, 20, 1, 64, 64), dtype=np.float32)
        frames = np.rint(frames * 255).astype(np.float32) / np.float32(255)
        rows = copy.deepcopy(self.manifest["rows"][:2])
        for position, row in enumerate(rows):
            row["position"] = position
            row["clip_sha256_uint8"] = public._uint8_hash(frames[position])
            row["history_sha256_uint8"] = public._uint8_hash(frames[position, :10])
            row["tail_sha256_uint8"] = public._uint8_hash(frames[position, 8:10])
            row["future_sha256_uint8"] = public._uint8_hash(frames[position, 10:])
            row["source_sha256"] = pixel_hash(frames[position])
            row["protected_tail_sha256"] = pixel_hash(frames[position, 8:10])
            row["target_sha256"] = pixel_hash(frames[position, 10:])
        small_manifest = copy.deepcopy(self.manifest)
        small_manifest["rows"] = rows
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.save(root / "frames.npy", frames, allow_pickle=False)
            with (root / "rows.jsonl").open("w", encoding="utf8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            metadata = {
                "schema": "ucf101_train_select_cache_v1", "role": "train", "rows": 2,
                "shape": [2, 20, 1, 64, 64], "dtype": "float32",
                "manifest": public._sha_bytes(public.canonical(small_manifest)),
                "frames_sha256": sha_file(root / "frames.npy"),
                "rows_sha256": sha_file(root / "rows.jsonl"), "elapsed_s": 0.0,
            }
            (root / "metadata.json").write_bytes(public.canonical(metadata) + b"\n")
            old_train, old_select = public.TRAIN_COUNT, public.SELECTION_COUNT
            public.TRAIN_COUNT, public.SELECTION_COUNT = 2, 2
            try:
                loaded_rows, loaded_frames = load_cache(root, small_manifest, "train")
                self.assertEqual(len(loaded_rows), 2)
                np.testing.assert_array_equal(loaded_frames, frames)
                del loaded_frames
                rows[0]["action"] = "YoYo"
                rows_text = "\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows) + "\n"
                (root / "rows.jsonl").write_text(rows_text, encoding="utf8")
                metadata["rows_sha256"] = sha_file(root / "rows.jsonl")
                (root / "metadata.json").write_bytes(public.canonical(metadata) + b"\n")
                with self.assertRaises(ValueError):
                    load_cache(root, small_manifest, "train")
                rows = copy.deepcopy(self.manifest["rows"][:2])
                for position, row in enumerate(rows):
                    row["position"] = position
                    row["source_sha256"] = pixel_hash(frames[position])
                    row["protected_tail_sha256"] = pixel_hash(frames[position, 8:10])
                    row["target_sha256"] = pixel_hash(frames[position, 10:])
                rows[0]["source_sha256"] = "0" * 64
                (root / "rows.jsonl").write_text("\n".join(
                    json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows) + "\n",
                    encoding="utf8")
                metadata["rows_sha256"] = sha_file(root / "rows.jsonl")
                (root / "metadata.json").write_bytes(public.canonical(metadata) + b"\n")
                with self.assertRaises(ValueError):
                    load_cache(root, small_manifest, "train")
            finally:
                public.TRAIN_COUNT, public.SELECTION_COUNT = old_train, old_select


if __name__ == "__main__":
    unittest.main()
