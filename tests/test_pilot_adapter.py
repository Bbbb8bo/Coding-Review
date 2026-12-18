"""C4a tests: reviewed checkpoints, history-only inference and C3 integration.

Real checkpoint tests use C4A_CHECKPOINT_MANIFEST / C4A_CHECKPOINT_ROOT and
never modify or copy the reviewed weights. They run in the C2-v1-env.
"""

from __future__ import annotations

import inspect
import json
import os
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "numpy") or __name__ != "test_pilot_adapter":
        raise
    raise unittest.SkipTest("C4a needs the training dependencies") from exc

from temporal_review import evaluation, perturbations, pilot_adapter
from temporal_review.synthetic import iter_groups, split_row_for_sample
from tools import c4a_validate as validator


MANIFEST_ENV = "C4A_CHECKPOINT_MANIFEST"
ROOT_ENV = "C4A_CHECKPOINT_ROOT"
MANIFEST = os.environ.get(MANIFEST_ENV)
CHECKPOINT_ROOT = os.environ.get(ROOT_ENV)


def _skip_without_reviewed_checkpoints() -> bool:
    return not (MANIFEST and CHECKPOINT_ROOT)


def _frames(sample) -> torch.Tensor:
    return torch.frombuffer(bytearray(sample.frames.tobytes()), dtype=torch.float32).reshape(
        20, 1, 64, 64
    )


def _dev_samples():
    return [group.members[0] for group in iter_groups("SYN-01", "dev", limit=3)]


@unittest.skipIf(_skip_without_reviewed_checkpoints(), "reviewed checkpoint paths not supplied")
class ReviewedCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.manifest = Path(MANIFEST)
        cls.root = Path(CHECKPOINT_ROOT)
        cls.models = pilot_adapter.load_reviewed_models(cls.manifest, cls.root)
        cls.train_samples = pilot_adapter.expected_training_samples()
        cls.dev_samples = _dev_samples()
        cls.dev_split = [split_row_for_sample(sample) for sample in cls.dev_samples]
        cls.dev_source = {
            evaluation.sample_identity_key(row): np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64)
            for sample, row in zip(cls.dev_samples, cls.dev_split)
        }

    def test_loaded_checkpoints_are_verified_latest_t2_t10(self):
        self.assertEqual([record.context for record in self.models.checkpoints], [2, 10])
        self.assertEqual([record.relative_path for record in self.models.checkpoints], [
            "checkpoints/overfit_T2/latest.pt",
            "checkpoints/overfit_T10/latest.pt",
        ])
        for record in self.models.checkpoints:
            self.assertEqual(record.updates_done, 80)
            self.assertEqual(record.best_update, 80)
            self.assertEqual(record.seed, 2024)
            self.assertEqual(record.source_info["upstream_commit"], pilot_adapter.C2_SOURCE_UPSTREAM_COMMIT)
            self.assertEqual(record.checkpoint_type, "current")
            self.assertEqual(record.size_bytes, record.path.stat().st_size)
        self.assertIsNot(self.models.short, self.models.long)
        self.assertFalse(self.models.short.training)
        self.assertFalse(self.models.long.training)

    def test_checkpoint_swap_is_rejected(self):
        with self.assertRaises(pilot_adapter.PilotAdapterError):
            pilot_adapter.PilotModels(
                self.models.long,
                self.models.short,
                self.models.checkpoints,
            )

    def test_manifest_digest_and_size_mismatch_are_rejected(self):
        original = json.loads(self.manifest.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            temp = Path(directory)
            for name, field, mutate in (
                ("sha", "sha256", lambda entry: entry.__setitem__("sha256", "0" * 64)),
                ("size", "size_bytes", lambda entry: entry.__setitem__("size_bytes", int(entry["size_bytes"]) + 1)),
            ):
                document = json.loads(json.dumps(original))
                target = next(
                    entry for entry in document["checkpoints"]
                    if str(entry["path"]).replace("\\", "/") == "checkpoints/overfit_T2/latest.pt"
                )
                mutate(target)
                path = temp / f"{name}.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(pilot_adapter.PilotAdapterError):
                    pilot_adapter.load_reviewed_models(path, self.root)

    def test_prediction_uses_history_only_and_is_read_only(self):
        self.assertEqual(
            list(inspect.signature(pilot_adapter.PilotModels.predict).parameters),
            ["self", "context", "history"],
        )
        before = self.models.parameter_digests()
        for window in (2, 10):
            sample = self.dev_samples[0]
            frames = _frames(sample)
            history = (frames[8:10] if window == 2 else frames[:10])[None].clone()
            history_before = history.clone()
            batch = self.models.predict(window, history)
            self.assertTrue(batch.input_unchanged)
            self.assertEqual(batch.prediction.shape, (1, 10, 1, 64, 64))
            self.assertEqual(batch.prediction.dtype, np.float32)
            self.assertTrue(np.isfinite(batch.prediction).all())
            self.assertGreaterEqual(float(batch.prediction.min()), 0.0)
            self.assertLessEqual(float(batch.prediction.max()), 1.0)
            self.assertTrue(torch.equal(history, history_before))
            self.assertFalse(self.models.short.training)
            self.assertFalse(self.models.long.training)
        self.assertEqual(self.models.parameter_digests(), before)

    def test_wrong_context_and_raw_long_history_are_rejected(self):
        frames = _frames(self.dev_samples[0])
        short = frames[8:10][None]
        long = frames[:10][None]
        with self.assertRaises(pilot_adapter.PilotAdapterError):
            self.models.predict(10, short)
        with self.assertRaises(pilot_adapter.PilotAdapterError):
            self.models.predict(2, long)
        split = self.dev_split[0]
        plans = perturbations.shuffle_plans_for_sample(
            perturbations.SampleIdentity(
                dataset=split["dataset"],
                split=split["split"],
                mechanism=split["parameters"]["mechanism"],
                group_id=split["group_id"],
                sample_id=split["sample_id"],
                origin=split["origin"],
            ),
            base_seed=2024,
        )
        plan = plans[0]
        perturbed = perturbations.apply_permutation(
            frames[:10][None].numpy(), plan.permutation
        )
        prediction = self.models.predict(10, torch.from_numpy(perturbed.copy())).prediction
        with self.assertRaises(evaluation.EvaluationError) as error:
            evaluation.metric_rows_for_prediction(
                split,
                prediction,
                frames[10:20][None].numpy(),
                run_id=validator.LONG_RUN_ID,
                model=validator.MODEL_NAME,
                seed=2024,
                context=10,
                perturbation="shuffle",
                repeat=1,
                perturbation_seed=plan.seed,
                permutation=plan.permutation,
                pixels_changed=perturbations.changed_pixel_count(
                    frames[:10][None].numpy(), perturbed
                ),
                mechanism=split["parameters"]["mechanism"],
                history=frames[:10][None].numpy(),
            )
        self.assertEqual(error.exception.field, "history")

    def test_tail_batching_order_and_duplicate_inference(self):
        histories = torch.stack([_frames(sample)[:10] for sample in self.dev_samples])
        full = self.models.predict(10, histories).prediction
        first = self.models.predict(10, histories[:2]).prediction
        tail = self.models.predict(10, histories[2:]).prediction
        self.assertTrue(np.array_equal(np.concatenate((first, tail), axis=0), full))
        reversed_prediction = self.models.predict(10, histories.flip(0)).prediction
        self.assertTrue(np.array_equal(reversed_prediction, full[::-1]))
        duplicate = self.models.predict(10, histories).prediction
        self.assertTrue(np.array_equal(duplicate, full))
        self.assertEqual(full.shape[0], 3)

    def test_tail_omission_is_visible_as_incomplete_rows(self):
        two_only = pilot_adapter.build_c3_metric_rows(
            self.models,
            self.dev_split[:2],
            self.dev_source,
            short_run_id=validator.SHORT_RUN_ID,
            long_run_id=validator.LONG_RUN_ID,
            model_name=validator.MODEL_NAME,
            seed=2024,
            base_seed=2024,
            batch_size=2,
        )
        self.assertEqual(len(two_only.main_rows), 140)
        self.assertEqual(len(two_only.extended_rows), 180)
        self.assertNotEqual(len(two_only.main_rows), 210)
        self.assertNotEqual(len(two_only.extended_rows), 270)

    def test_actual_model_history_is_the_c3_scoring_history(self):
        build = pilot_adapter.build_c3_metric_rows(
            self.models,
            self.dev_split,
            self.dev_source,
            short_run_id=validator.SHORT_RUN_ID,
            long_run_id=validator.LONG_RUN_ID,
            model_name=validator.MODEL_NAME,
            seed=2024,
            base_seed=2024,
            batch_size=2,
        )
        self.assertEqual(len(build.main_rows), 210)
        self.assertEqual(len(build.extended_rows), 270)
        self.assertEqual(len(build.batch_checks), 18)
        self.assertEqual(sorted({int(check["batch_size"]) for check in build.batch_checks}), [1, 2])
        split = self.dev_split[0]
        frames = np.frombuffer(self.dev_samples[0].frames, dtype=np.float32).reshape(20, 1, 64, 64)
        plan = perturbations.shuffle_plans_for_sample(
            perturbations.SampleIdentity(
                dataset=split["dataset"],
                split=split["split"],
                mechanism=split["parameters"]["mechanism"],
                group_id=split["group_id"],
                sample_id=split["sample_id"],
                origin=split["origin"],
            ),
            base_seed=2024,
        )[0]
        history = perturbations.apply_permutation(frames[:10][None], plan.permutation)
        prediction = self.models.predict(10, torch.from_numpy(history.copy())).prediction
        direct_scores = evaluation.score_predictions(prediction, frames[10:20][None])
        build_row = next(
            row for row in build.extended_rows
            if row["sample_id"] == split["sample_id"]
            and row["perturbation"] == "shuffle"
            and row["repeat"] == 1
            and row["horizon"] == 1
        )
        self.assertEqual(build_row["mse"], float(direct_scores.mse[0, 0]))
        self.assertEqual(
            build_row["pixels_changed"],
            perturbations.changed_pixel_count(frames[:10][None], history),
        )
        self.assertTrue(all(check["input_unchanged"] for check in build.batch_checks))

    def test_three_dev_groups_rows_d_identity_and_c2_reference(self):
        build = pilot_adapter.build_c3_metric_rows(
            self.models,
            self.dev_split,
            self.dev_source,
            short_run_id=validator.SHORT_RUN_ID,
            long_run_id=validator.LONG_RUN_ID,
            model_name=validator.MODEL_NAME,
            seed=2024,
            base_seed=2024,
            batch_size=2,
        )
        effects = evaluation.per_sample_effects(build.extended_rows, split_rows=self.dev_split)
        groups = evaluation.group_effects(effects)
        strata = evaluation.stratum_effects(groups)
        self.assertEqual(len(effects), 3)
        self.assertEqual(len(groups), 3)
        self.assertEqual(len(strata), 1)
        for effect in list(effects) + list(groups) + list(strata):
            self.assertAlmostEqual(effect.s - effect.g, effect.d, places=15)
        diagnostics = validator._train_diagnostics(
            self.models,
            self.root / "c2_overfit_reference_metrics.csv",
        )
        self.assertEqual(diagnostics["reference_max_abs_delta"], 0.0)
        model2 = next(
            row for row in diagnostics["metric_rows"]
            if row["window"] == 2 and row["method"] == "model_final"
        )
        model10 = next(
            row for row in diagnostics["metric_rows"]
            if row["window"] == 10 and row["method"] == "model_final"
        )
        self.assertAlmostEqual(model2["full_mse_float32"], 0.023407956585288048, places=15)
        self.assertAlmostEqual(model10["full_mse_float32"], 0.003103092312812805, places=15)

    def test_context_rebinding_is_rejected_after_loading(self):
        from copy import copy

        models = copy(self.models)
        models.long = models.short
        with self.assertRaises(pilot_adapter.PilotAdapterError):
            models.predict(10, torch.zeros((1, 10, 1, 64, 64)))

    def test_cannot_relabel_the_training_seed(self):
        with self.assertRaises(pilot_adapter.PilotAdapterError):
            pilot_adapter.build_c3_metric_rows(
                self.models, self.dev_split, self.dev_source,
                short_run_id=validator.SHORT_RUN_ID, long_run_id=validator.LONG_RUN_ID,
                model_name=validator.MODEL_NAME, seed=2025,
            )

    def test_changed_reference_is_rejected(self):
        import csv

        with (self.root / "c2_overfit_reference_metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        row = next(row for row in rows if row["method"] == "model_final" and row["window"] == "2")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.csv"
            for value in ("0.9", "nan"):
                row["full_mse"] = value
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaises(validator.C4aValidationError):
                    validator._train_diagnostics(self.models, path)

    def test_negative_checks_all_reject(self):
        rows = validator._negative_checks(
            self.models,
            self.manifest,
            validator._sha256_file(self.manifest),
            self.root,
            self.dev_split,
            self.dev_source,
        )
        self.assertGreaterEqual(len(rows), 7)
        self.assertTrue(all(row["failed_as_expected"] for row in rows))
        names = {row["case"] for row in rows}
        for required in (
            "checkpoint_swap",
            "wrong_context_long_request_with_short_history",
            "wrong_context_short_request_with_long_history",
            "checkpoint_sha_mismatch",
            "checkpoint_size_mismatch",
            "raw_long_history_for_shuffle",
            "source_frame_mismatch",
        ):
            self.assertIn(required, names)


if __name__ == "__main__":
    unittest.main()
