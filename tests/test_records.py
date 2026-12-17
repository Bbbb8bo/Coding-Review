"""Synthetic-fixture tests for the A4 record interfaces."""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from temporal_review.bootstrap import load_config, validate_config
from temporal_review.records import (
    BatchArray,
    EvaluationSummary,
    METRICS_FILENAME,
    RUN_MANIFEST_FILENAME,
    SPLIT_MANIFEST_FILENAME,
    RecordError,
    read_metrics,
    read_run_manifest,
    read_split_manifest,
    validate_batch,
    validate_evaluation,
    validate_metrics,
    validate_run_manifest,
    validate_split_manifest,
    write_metrics,
    write_run_manifest,
    write_split_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot.toml"
CONFIG_SHA256 = "8e3f1c5a58aadc5d3714ed41b47708bb88487db8128cf487009fdd58a8fe3155"
GIT_SHA = "5ef4c245b529b155e07b8e1dd906cef44a59a86b"
DATASET = "synthetic_fixture"
MODEL = "synthetic-tiny-model"
SHORT_RUN_ID = "synthetic-short"
LONG_RUN_ID = "synthetic-long"
OTHER_MODEL = "synthetic-other-model"
OTHER_SHORT_RUN_ID = "synthetic-other-short"
OTHER_LONG_RUN_ID = "synthetic-other-long"

SAMPLE_SPECS = (
    {
        "sample_id": "sample-b1",
        "source_id": "source-b1",
        "subject_id": "subject-b1",
        "group_id": "group-b",
        "pair_id": "pair-b",
        "origin": 9,
        "generator_seed": 101,
        "source_material": "synthetic-source-b1",
        "protected_material": "shared-protected-tail-b",
        "target_material": "synthetic-target-b1",
    },
    {
        "sample_id": "sample-b2",
        "source_id": "source-b2",
        "subject_id": None,
        "group_id": "group-b",
        "pair_id": "pair-b",
        "origin": 19,
        "generator_seed": 102,
        "source_material": "synthetic-source-b2",
        "protected_material": "shared-protected-tail-b",
        "target_material": "synthetic-target-b2",
    },
    {
        "sample_id": "sample-a1",
        "source_id": "source-a1",
        "subject_id": None,
        "group_id": "group-a",
        "pair_id": None,
        "origin": 29,
        "generator_seed": 103,
        "source_material": "synthetic-source-a1",
        "protected_material": "synthetic-protected-tail-a1",
        "target_material": "synthetic-target-a1",
    },
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _set_origin(row: dict, origin: int) -> None:
    row["origin"] = origin
    row["frame_ids"] = list(range(origin - 9, origin + 1))
    row["target_ids"] = list(range(origin + 1, origin + 11))


def _rotation(offset: int) -> list[int]:
    return [((index + offset) % 8) for index in range(8)]


def _build_split_rows(split: str = "dev") -> list[dict]:
    rows: list[dict] = []
    for spec in SAMPLE_SPECS:
        origin = spec["origin"]
        rows.append(
            {
                "dataset": DATASET,
                "split": split,
                "source_id": spec["source_id"],
                "subject_id": spec["subject_id"],
                "group_id": spec["group_id"],
                "sample_id": spec["sample_id"],
                "origin": origin,
                "frame_ids": list(range(origin - 9, origin + 1)),
                "target_ids": list(range(origin + 1, origin + 11)),
                "source_sha256": _digest(spec["source_material"]),
                "fps": 24.0,
                "preprocessing_version": "synthetic-preprocess-1",
                "pair_id": spec["pair_id"],
                "generator_seed": spec["generator_seed"],
                "generator_version": "synthetic-generator-1",
                "parameters": {
                    "height": 2,
                    "width": 2,
                    "channels": 1,
                    "synthetic": True,
                },
                "protected_tail_sha256": _digest(spec["protected_material"]),
                "target_sha256": _digest(spec["target_material"]),
            }
        )
    return rows


def _build_run_manifest(
    context: int,
    run_id: str,
    data_sha256: str,
    *,
    model: str = MODEL,
    record_type: str = "synthetic_fixture",
) -> dict:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "record_type": record_type,
        "dataset": DATASET,
        "model": model,
        "seed": 2024,
        "context": context,
        "prediction_length": 10,
        "config_sha256": CONFIG_SHA256,
        "data_sha256": data_sha256,
        "git_sha": GIT_SHA,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            "synthetic": True,
        },
        "device": "cpu",
        "updates": 1,
        "selection_rule": "latest",
        "dev_metric": 0.25,
        "elapsed_seconds": 1.5,
        "peak_memory_bytes": 4096,
        "status": "success",
        "failure_reason": None,
    }


def _metric_row(
    sample: dict,
    sample_index: int,
    horizon: int,
    *,
    context: int,
    run_id: str,
    perturbation: str,
    repeat: int,
    perturbation_seed: int | None,
    permutation: list[int] | None,
    pixels_changed: int,
    model: str = MODEL,
) -> dict:
    base = 0.01 * horizon + 0.001 * (sample_index + 1) + 0.0001 * repeat
    return {
        "run_id": run_id,
        "dataset": sample["dataset"],
        "split": sample["split"],
        "source_id": sample["source_id"],
        "group_id": sample["group_id"],
        "sample_id": sample["sample_id"],
        "origin": sample["origin"],
        "target_ids": list(sample["target_ids"]),
        "seed": 2024,
        "model": model,
        "context": context,
        "horizon": horizon,
        "perturbation": perturbation,
        "repeat": repeat,
        "mse": round(base, 8),
        "mae": round(base * 2, 8),
        "perturbation_seed": perturbation_seed,
        "permutation": list(permutation) if permutation is not None else None,
        "protected_tail_sha256": sample["protected_tail_sha256"],
        "target_sha256": sample["target_sha256"],
        "pixels_changed": pixels_changed,
    }


def _build_metrics_rows(
    split_rows: list[dict],
    *,
    include_optional: bool = False,
    model: str = MODEL,
    short_run_id: str = SHORT_RUN_ID,
    long_run_id: str = LONG_RUN_ID,
) -> list[dict]:
    rows: list[dict] = []
    for sample_index, sample in enumerate(split_rows):
        for horizon in range(1, 11):
            rows.append(
                _metric_row(
                    sample,
                    sample_index,
                    horizon,
                    context=2,
                    run_id=short_run_id,
                    perturbation="clean",
                    repeat=0,
                    perturbation_seed=None,
                    permutation=None,
                    pixels_changed=0,
                    model=model,
                )
            )
            rows.append(
                _metric_row(
                    sample,
                    sample_index,
                    horizon,
                    context=10,
                    run_id=long_run_id,
                    perturbation="clean",
                    repeat=0,
                    perturbation_seed=None,
                    permutation=None,
                    pixels_changed=0,
                    model=model,
                )
            )
            for repeat in range(1, 6):
                offset = ((sample_index + repeat - 1) % 7) + 1
                pixels_changed = 10 + sample_index * 10 + repeat
                if sample["sample_id"] == "sample-b1" and repeat == 2:
                    pixels_changed = 0
                rows.append(
                    _metric_row(
                        sample,
                        sample_index,
                        horizon,
                        context=10,
                        run_id=long_run_id,
                        perturbation="shuffle",
                        repeat=repeat,
                        perturbation_seed=5000 + sample_index * 10 + repeat,
                        permutation=_rotation(offset),
                        pixels_changed=pixels_changed,
                        model=model,
                    )
                )

    if include_optional:
        for sample_index, sample in enumerate(split_rows):
            for horizon in range(1, 11):
                for perturbation in ("reverse", "fill"):
                    base_pixels = 3 if perturbation == "reverse" else 8
                    rows.append(
                        _metric_row(
                            sample,
                            sample_index,
                            horizon,
                            context=10,
                            run_id=long_run_id,
                            perturbation=perturbation,
                            repeat=0,
                            perturbation_seed=None,
                            permutation=None,
                            pixels_changed=base_pixels + sample_index,
                            model=model,
                        )
                    )
    return rows


def _filled_values(shape: tuple[int, ...], value: object = 0.25) -> object:
    if not shape:
        return value
    return [_filled_values(shape[1:], value) for _ in range(shape[0])]


def _tree_snapshot(root: Path) -> dict[str, object]:
    snapshot: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            snapshot[relative] = ("directory",)
        else:
            snapshot[relative] = ("file", path.read_bytes())
    return snapshot


class RecordsTestCase(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory(prefix="a4-records-")
        self.addCleanup(self._temp.cleanup)
        self.temp_path = Path(self._temp.name)
        self.root = self.temp_path / "本地 科研 root"
        self.split_rows = _build_split_rows()
        self.data_sha256: str | None = None
        self.split_path: Path | None = None

    def project_paths(self) -> dict[str, Path]:
        return validate_config(load_config(CONFIG_PATH), self.root)

    def write_split(self, root: Path | None = None) -> Path:
        target_root = self.root if root is None else root
        path = write_split_manifest(self.split_rows, CONFIG_PATH, target_root)
        if root is None:
            self.split_path = path
            self.data_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    def write_run_manifests(
        self,
        data_sha256: str,
        root: Path | None = None,
    ) -> tuple[dict, dict, Path, Path]:
        target_root = self.root if root is None else root
        short = _build_run_manifest(2, SHORT_RUN_ID, data_sha256)
        long = _build_run_manifest(10, LONG_RUN_ID, data_sha256)
        short_path = write_run_manifest(short, CONFIG_PATH, target_root)
        long_path = write_run_manifest(long, CONFIG_PATH, target_root)
        return short, long, short_path, long_path

    def write_main_fixture(self, *, include_optional: bool = False) -> dict:
        split_path = self.write_split()
        assert self.data_sha256 is not None
        short, long, short_path, long_path = self.write_run_manifests(self.data_sha256)
        metrics = _build_metrics_rows(self.split_rows, include_optional=include_optional)
        metrics_path = write_metrics(metrics, CONFIG_PATH, self.root)
        return {
            "split_rows": copy.deepcopy(self.split_rows),
            "split_path": split_path,
            "data_sha256": self.data_sha256,
            "short_manifest": short,
            "long_manifest": long,
            "short_path": short_path,
            "long_path": long_path,
            "metrics": metrics,
            "metrics_path": metrics_path,
        }

    def in_memory_eval_inputs(self) -> tuple[list[dict], list[dict], list[dict]]:
        self.write_split()
        assert self.data_sha256 is not None
        short = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        long = _build_run_manifest(10, LONG_RUN_ID, self.data_sha256)
        return copy.deepcopy(self.split_rows), _build_metrics_rows(self.split_rows), [short, long]

    def assert_record_error(self, field: str, function, *args, **kwargs) -> RecordError:
        with self.assertRaises(RecordError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field, str(caught.exception))
        return caught.exception

    def evaluation(
        self,
        split_rows: list[dict],
        metric_rows: list[dict],
        run_manifests: list[dict],
        **kwargs,
    ):
        assert self.data_sha256 is not None
        return validate_evaluation(
            split_rows,
            metric_rows,
            run_manifests,
            expected_split="dev",
            expected_config_sha256=CONFIG_SHA256,
            expected_data_sha256=self.data_sha256,
            **kwargs,
        )


class RoundTripAndCountTests(RecordsTestCase):
    def test_main_comparison_roundtrip_and_exact_row_counts(self) -> None:
        config_before = CONFIG_PATH.read_bytes()
        self.assertEqual(hashlib.sha256(config_before).hexdigest(), CONFIG_SHA256)
        fixture = self.write_main_fixture()

        split_read = read_split_manifest(CONFIG_PATH, self.root)
        short_read = read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)
        long_read = read_run_manifest(CONFIG_PATH, self.root, LONG_RUN_ID)
        metrics_read = read_metrics(CONFIG_PATH, self.root)

        self.assertEqual(split_read, fixture["split_rows"])
        self.assertEqual(short_read, fixture["short_manifest"])
        self.assertEqual(long_read, fixture["long_manifest"])
        self.assertEqual(metrics_read, fixture["metrics"])
        self.assertEqual(short_read["record_type"], "synthetic_fixture")
        self.assertEqual(long_read["record_type"], "synthetic_fixture")
        self.assertEqual(len(split_read), 3)
        self.assertEqual(len({row["sample_id"] for row in split_read}), 3)
        self.assertEqual(
            Counter(row["sample_id"] for row in split_read),
            {"sample-b1": 1, "sample-b2": 1, "sample-a1": 1},
        )

        b1 = next(row for row in split_read if row["sample_id"] == "sample-b1")
        b2 = next(row for row in split_read if row["sample_id"] == "sample-b2")
        a1 = next(row for row in split_read if row["sample_id"] == "sample-a1")
        self.assertEqual(b1["group_id"], b2["group_id"])
        self.assertEqual(b1["pair_id"], b2["pair_id"])
        self.assertEqual(b1["protected_tail_sha256"], b2["protected_tail_sha256"])
        self.assertNotEqual(b1["target_sha256"], b2["target_sha256"])
        self.assertNotEqual(b1["target_ids"], b2["target_ids"])
        self.assertIsNone(a1["pair_id"])
        self.assertIsNone(a1["subject_id"])
        self.assertIsNone(b2["subject_id"])

        self.assertEqual(short_read["context"], 2)
        self.assertEqual(long_read["context"], 10)
        self.assertNotEqual(short_read["run_id"], long_read["run_id"])

        paths = self.project_paths()
        self.assertEqual(fixture["split_path"], paths["derived"] / SPLIT_MANIFEST_FILENAME)
        self.assertEqual(fixture["metrics_path"], paths["runs"] / METRICS_FILENAME)
        self.assertEqual(fixture["short_path"], paths["runs"] / SHORT_RUN_ID / RUN_MANIFEST_FILENAME)
        self.assertEqual(fixture["long_path"], paths["runs"] / LONG_RUN_ID / RUN_MANIFEST_FILENAME)
        self.assertEqual(fixture["data_sha256"], hashlib.sha256(fixture["split_path"].read_bytes()).hexdigest())

        self.assertEqual(len(metrics_read), 210)
        per_sample = Counter(row["sample_id"] for row in metrics_read)
        self.assertEqual(per_sample, {"sample-b1": 70, "sample-b2": 70, "sample-a1": 70})
        perturbations = Counter(row["perturbation"] for row in metrics_read)
        self.assertEqual(perturbations, {"clean": 60, "shuffle": 150})

        summary = self.evaluation(split_read, metrics_read, [short_read, long_read])
        self.assertEqual(
            summary,
            EvaluationSummary(
                sample_count=3,
                row_count=210,
                clean_rows=60,
                shuffle_rows=150,
                optional_rows=0,
                run_count=2,
                dataset_count=1,
            ),
        )

        zero_pixel_rows = [
            row
            for row in metrics_read
            if row["perturbation"] == "shuffle" and row["pixels_changed"] == 0
        ]
        self.assertEqual(len(zero_pixel_rows), 10)
        self.assertEqual({row["horizon"] for row in zero_pixel_rows}, set(range(1, 11)))
        self.assertTrue(all(row["sample_id"] == "sample-b1" for row in zero_pixel_rows))
        self.assertTrue(all(row["repeat"] == 2 for row in zero_pixel_rows))
        self.assertTrue(all(row["permutation"] == zero_pixel_rows[0]["permutation"] for row in zero_pixel_rows))
        self.assertNotEqual(zero_pixel_rows[0]["permutation"], list(range(8)))
        self.assertEqual(zero_pixel_rows[0]["protected_tail_sha256"], b1["protected_tail_sha256"])
        self.assertEqual(zero_pixel_rows[0]["target_sha256"], b1["target_sha256"])

        self.assertEqual(short_read["config_sha256"], CONFIG_SHA256)
        self.assertEqual(CONFIG_PATH.read_bytes(), config_before)

    def test_shuffled_metrics_read_still_aligns_by_keys(self) -> None:
        fixture = self.write_main_fixture()
        shuffled = copy.deepcopy(fixture["metrics"])
        random.Random(17).shuffle(shuffled)
        self.assertNotEqual(shuffled, fixture["metrics"])

        shuffled_root = self.temp_path / "shuffled root"
        write_metrics(shuffled, CONFIG_PATH, shuffled_root)
        shuffled_read = read_metrics(CONFIG_PATH, shuffled_root)
        self.assertEqual(shuffled_read, shuffled)

        short_read = read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)
        long_read = read_run_manifest(CONFIG_PATH, self.root, LONG_RUN_ID)
        summary = self.evaluation(self.split_rows, shuffled_read, [short_read, long_read])
        self.assertEqual(summary.row_count, 210)
        self.assertEqual(summary.sample_count, 3)
        self.assertEqual(summary.clean_rows, 60)
        self.assertEqual(summary.shuffle_rows, 150)
        self.assertFalse((self.temp_path / "unexpected").exists())

    def test_optional_reverse_and_fill_do_not_alter_main_comparison(self) -> None:
        fixture = self.write_main_fixture(include_optional=True)
        metrics_read = read_metrics(CONFIG_PATH, self.root)
        self.assertEqual(len(metrics_read), 270)
        short_read = read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)
        long_read = read_run_manifest(CONFIG_PATH, self.root, LONG_RUN_ID)

        optional_summary = self.evaluation(
            self.split_rows,
            metrics_read,
            [short_read, long_read],
            include_optional=True,
        )
        self.assertEqual(
            optional_summary,
            EvaluationSummary(
                sample_count=3,
                row_count=270,
                clean_rows=60,
                shuffle_rows=150,
                optional_rows=60,
                run_count=2,
                dataset_count=1,
            ),
        )
        for row in metrics_read:
            if row["perturbation"] in ("reverse", "fill"):
                self.assertEqual(row["context"], 10)
                self.assertEqual(row["repeat"], 0)
                self.assertIsNone(row["perturbation_seed"])
                self.assertIsNone(row["permutation"])

        self.assert_record_error(
            "metrics",
            self.evaluation,
            self.split_rows,
            metrics_read,
            [short_read, long_read],
        )

        without_one_optional = [
            row
            for row in metrics_read
            if not (
                row["sample_id"] == "sample-b1"
                and row["horizon"] == 1
                and row["perturbation"] == "reverse"
            )
        ]
        self.assert_record_error(
            "metrics",
            self.evaluation,
            self.split_rows,
            without_one_optional,
            [short_read, long_read],
            include_optional=True,
        )

    def test_two_plus_one_batch_metrics_merge_shuffle_and_roundtrip(self) -> None:
        self.write_split()
        assert self.data_sha256 is not None
        self.write_run_manifests(self.data_sha256)
        batch_two = _build_metrics_rows(self.split_rows[:2])
        batch_one = _build_metrics_rows(self.split_rows[2:])
        self.assertEqual(len(batch_two), 140)
        self.assertEqual(len(batch_one), 70)
        merged = batch_two + batch_one
        self.assertEqual(len(merged), 210)

        shuffled = copy.deepcopy(merged)
        random.Random(31).shuffle(shuffled)
        self.assertNotEqual(shuffled, merged)
        write_metrics(shuffled, CONFIG_PATH, self.root)
        read_back = read_metrics(CONFIG_PATH, self.root)
        self.assertEqual(read_back, shuffled)

        short_read = read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)
        long_read = read_run_manifest(CONFIG_PATH, self.root, LONG_RUN_ID)
        summary = self.evaluation(self.split_rows, read_back, [short_read, long_read])
        self.assertEqual(
            summary,
            EvaluationSummary(
                sample_count=3,
                row_count=210,
                clean_rows=60,
                shuffle_rows=150,
                optional_rows=0,
                run_count=2,
                dataset_count=1,
            ),
        )

    def test_two_plus_one_batch_metrics_with_optional_perturbations(self) -> None:
        self.write_split()
        assert self.data_sha256 is not None
        self.write_run_manifests(self.data_sha256)
        batch_two = _build_metrics_rows(self.split_rows[:2], include_optional=True)
        batch_one = _build_metrics_rows(self.split_rows[2:], include_optional=True)
        self.assertEqual(len(batch_two), 180)
        self.assertEqual(len(batch_one), 90)
        merged = batch_two + batch_one
        self.assertEqual(len(merged), 270)

        shuffled = copy.deepcopy(merged)
        random.Random(37).shuffle(shuffled)
        self.assertNotEqual(shuffled, merged)
        write_metrics(shuffled, CONFIG_PATH, self.root)
        read_back = read_metrics(CONFIG_PATH, self.root)
        self.assertEqual(read_back, shuffled)

        short_read = read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)
        long_read = read_run_manifest(CONFIG_PATH, self.root, LONG_RUN_ID)
        summary = self.evaluation(
            self.split_rows,
            read_back,
            [short_read, long_read],
            include_optional=True,
        )
        self.assertEqual(
            summary,
            EvaluationSummary(
                sample_count=3,
                row_count=270,
                clean_rows=60,
                shuffle_rows=150,
                optional_rows=60,
                run_count=2,
                dataset_count=1,
            ),
        )
        self.assert_record_error(
            "metrics",
            self.evaluation,
            self.split_rows,
            read_back,
            [short_read, long_read],
        )


class BatchTests(RecordsTestCase):
    def test_two_plus_one_batches_are_both_validated_without_dropping(self) -> None:
        group_sizes = Counter(row["group_id"] for row in self.split_rows)
        self.assertEqual(group_sizes, {"group-b": 2, "group-a": 1})
        batch_sizes = [2, 1]
        self.assertEqual(sum(batch_sizes), len(self.split_rows))

        for time_steps in (2, 10):
            for batch in batch_sizes:
                x_shape = (batch, time_steps, 1, 2, 2)
                y_shape = (batch, 10, 1, 2, 2)
                x = BatchArray(shape=x_shape, dtype="float32", values=_filled_values(x_shape, 0.25))
                y = BatchArray(shape=y_shape, dtype="float32", values=_filled_values(y_shape, 0.75))
                self.assertIsNone(validate_batch(x, y))

    def test_batch_validation_rejects_bad_shapes_dtypes_values_and_empty_batches(self) -> None:
        x_shape = (2, 2, 1, 2, 2)
        y_shape = (2, 10, 1, 2, 2)
        x = BatchArray(x_shape, "float32", _filled_values(x_shape))
        y = BatchArray(y_shape, "float32", _filled_values(y_shape))

        bad_cases = [
            ("X.dtype", BatchArray(x_shape, "float64", x.values), y),
            ("Y.dtype", x, BatchArray(y_shape, "float16", y.values)),
            ("X.shape", BatchArray((2, 5, 1, 2, 2), "float32", _filled_values((2, 5, 1, 2, 2))), y),
            ("Y.shape", x, BatchArray((2, 9, 1, 2, 2), "float32", _filled_values((2, 9, 1, 2, 2)))),
            ("Y.shape", x, BatchArray((1, 10, 1, 2, 2), "float32", _filled_values((1, 10, 1, 2, 2)))),
            ("Y.shape", x, BatchArray((2, 10, 2, 2, 2), "float32", _filled_values((2, 10, 2, 2, 2)))),
            ("X.shape", BatchArray((0, 2, 1, 2, 2), "float32", []), y),
            ("X.shape", BatchArray((2, 2, 1, 2), "float32", _filled_values((2, 2, 1, 2))), y),
            ("X.values", BatchArray(x_shape, "float32", []), y),
            ("X.values", BatchArray(x_shape, "float32", _filled_values(x_shape, 1.5)), y),
            ("X.values", BatchArray(x_shape, "float32", _filled_values(x_shape, True)), y),
            ("X.values", BatchArray(x_shape, "float32", _filled_values(x_shape, float("nan"))), y),
            ("X.values", BatchArray(x_shape, "float32", _filled_values(x_shape, float("inf"))), y),
            ("Y.values", x, BatchArray(y_shape, "float32", _filled_values(y_shape, -0.1))),
        ]
        for field, bad_x, bad_y in bad_cases:
            with self.subTest(field=field):
                self.assert_record_error(field, validate_batch, bad_x, bad_y)


class SplitManifestTests(RecordsTestCase):
    def test_split_row_rejects_missing_empty_bad_types_and_nonfinite_values(self) -> None:
        cases = [
            ("sample_id", lambda row: row.pop("sample_id")),
            ("source_id", lambda row: row.__setitem__("source_id", "")),
            ("source_id", lambda row: row.__setitem__("source_id", "   ")),
            ("subject_id", lambda row: row.__setitem__("subject_id", 7)),
            ("pair_id", lambda row: row.__setitem__("pair_id", "")),
            ("origin", lambda row: row.__setitem__("origin", True)),
            ("origin", lambda row: row.__setitem__("origin", 8)),
            ("origin", lambda row: row.__setitem__("origin", 9.0)),
            ("frame_ids", lambda row: row.__setitem__("frame_ids", "0,1,2,3,4,5,6,7,8,9")),
            ("frame_ids", lambda row: row.__setitem__("frame_ids", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9.0])),
            ("target_ids", lambda row: row.__setitem__("target_ids", [10, 11, 12])),
            ("source_sha256", lambda row: row.__setitem__("source_sha256", "abc")),
            ("source_sha256", lambda row: row.__setitem__("source_sha256", "A" * 64)),
            ("fps", lambda row: row.__setitem__("fps", 0)),
            ("fps", lambda row: row.__setitem__("fps", -1.0)),
            ("fps", lambda row: row.__setitem__("fps", float("nan"))),
            ("fps", lambda row: row.__setitem__("fps", float("inf"))),
            ("fps", lambda row: row.__setitem__("fps", True)),
            ("preprocessing_version", lambda row: row.__setitem__("preprocessing_version", "")),
            ("generator_seed", lambda row: row.__setitem__("generator_seed", True)),
            ("generator_seed", lambda row: row.__setitem__("generator_seed", "101")),
            ("generator_version", lambda row: row.__setitem__("generator_version", "")),
            ("parameters", lambda row: row.__setitem__("parameters", {})),
            ("parameters", lambda row: row.__setitem__("parameters", [])),
            ("parameters.height", lambda row: row.__setitem__("parameters", {"height": float("nan"), "channels": 1})),
            ("protected_tail_sha256", lambda row: row.__setitem__("protected_tail_sha256", "0" * 63)),
            ("target_sha256", lambda row: row.__setitem__("target_sha256", "not-a-hash")),
        ]
        for field, mutate in cases:
            with self.subTest(field=field):
                row = copy.deepcopy(self.split_rows[0])
                mutate(row)
                self.assert_record_error(field, validate_split_manifest, [row])

        row = copy.deepcopy(self.split_rows[0])
        row["split"] = "test"
        self.assert_record_error("split", validate_split_manifest, [row])
        row["split"] = "formal"
        self.assert_record_error("split", validate_split_manifest, [row])

    def test_split_frames_reject_future_leakage_and_wrong_windows(self) -> None:
        row = copy.deepcopy(self.split_rows[0])
        row["target_ids"] = list(row["frame_ids"])
        self.assert_record_error("target_ids", validate_split_manifest, [row])

        row = copy.deepcopy(self.split_rows[0])
        row["target_ids"] = list(range(row["origin"], row["origin"] + 10))
        self.assert_record_error("target_ids", validate_split_manifest, [row])

        row = copy.deepcopy(self.split_rows[0])
        row["frame_ids"] = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10]
        self.assert_record_error("frame_ids", validate_split_manifest, [row])

        row = copy.deepcopy(self.split_rows[0])
        row["frame_ids"] = list(range(0, 9))
        self.assert_record_error("frame_ids", validate_split_manifest, [row])

        row = copy.deepcopy(self.split_rows[0])
        row["origin"] = 10
        self.assert_record_error("frame_ids", validate_split_manifest, [row])

    def test_split_rejects_duplicate_ids_and_origins(self) -> None:
        duplicate_sample = copy.deepcopy(self.split_rows[0])
        self.assert_record_error(
            "sample_id",
            validate_split_manifest,
            [self.split_rows[0], duplicate_sample],
        )

        duplicate_origin = copy.deepcopy(self.split_rows[0])
        duplicate_origin["sample_id"] = "sample-b1-copy"
        self.assert_record_error(
            "origin",
            validate_split_manifest,
            [self.split_rows[0], duplicate_origin],
        )

        old_duplicate_start = copy.deepcopy(self.split_rows[0])
        old_duplicate_start["split"] = "train"
        old_duplicate_start["sample_id"] = "sample-b1-train-duplicate-origin"
        self.assert_record_error(
            "origin",
            validate_split_manifest,
            [self.split_rows[0], old_duplicate_start],
        )

    def test_split_rejects_cross_partition_overlap(self) -> None:
        dev = self.split_rows[0]

        def train_row(name: str, *, origin: int) -> dict:
            row = copy.deepcopy(dev)
            row["split"] = "train"
            row["sample_id"] = name
            row["source_id"] = f"train-{name}-source"
            row["group_id"] = f"train-{name}-group"
            row["pair_id"] = f"train-{name}-pair"
            row["source_sha256"] = _digest(f"train-{name}-sequence")
            row["target_sha256"] = _digest(f"train-{name}-target")
            _set_origin(row, origin)
            return row

        collision = train_row("group-collision", origin=109)
        collision["group_id"] = dev["group_id"]
        self.assert_record_error("group_id", validate_split_manifest, [dev, collision])

        collision = train_row("source-collision", origin=119)
        collision["source_id"] = dev["source_id"]
        self.assert_record_error("source_id", validate_split_manifest, [dev, collision])

        collision = train_row("sha-collision", origin=129)
        collision["source_sha256"] = dev["source_sha256"]
        self.assert_record_error("source_sha256", validate_split_manifest, [dev, collision])

    def test_split_empty_manifest_is_rejected_and_file_errors_carry_line(self) -> None:
        self.assert_record_error("records", validate_split_manifest, [])

        paths = self.project_paths()
        derived = paths["derived"]
        derived.mkdir(parents=True)
        path = derived / SPLIT_MANIFEST_FILENAME
        first = json.dumps(self.split_rows[0], ensure_ascii=False)
        second = copy.deepcopy(self.split_rows[1])
        del second["target_sha256"]
        path.write_text(first + "\n" + json.dumps(second) + "\n", encoding="utf-8")
        with self.assertRaises(RecordError) as caught:
            read_split_manifest(CONFIG_PATH, self.root)
        self.assertEqual(caught.exception.source, str(path))
        self.assertEqual(caught.exception.line, 2)
        self.assertEqual(caught.exception.field, "target_sha256")


class RunManifestTests(RecordsTestCase):
    def test_run_manifest_accepts_synthetic_and_formal_record_types(self) -> None:
        manifest = _build_run_manifest(2, SHORT_RUN_ID, "b" * 64)
        validate_run_manifest(manifest)
        self.assertEqual(manifest["record_type"], "synthetic_fixture")
        formal = copy.deepcopy(manifest)
        formal["record_type"] = "formal_run"
        validate_run_manifest(formal)
        string_environment = copy.deepcopy(manifest)
        string_environment["environment"] = "windows-cpu-python3.12"
        validate_run_manifest(string_environment)

    def test_single_formal_run_record_remains_storable(self) -> None:
        self.write_split()
        assert self.data_sha256 is not None
        manifest = _build_run_manifest(
            2,
            "formal-fixture-run",
            self.data_sha256,
            record_type="formal_run",
        )
        write_run_manifest(manifest, CONFIG_PATH, self.root)
        self.assertEqual(
            read_run_manifest(CONFIG_PATH, self.root, "formal-fixture-run")["record_type"],
            "formal_run",
        )

    def test_run_manifest_rejects_missing_empty_bad_types_and_nonfinite_values(self) -> None:
        base = _build_run_manifest(2, SHORT_RUN_ID, "b" * 64)
        cases = [
            ("run_id", lambda row: row.pop("run_id")),
            ("record_type", lambda row: row.__setitem__("record_type", "")),
            ("record_type", lambda row: row.__setitem__("record_type", "experiment")),
            ("dataset", lambda row: row.__setitem__("dataset", "")),
            ("model", lambda row: row.__setitem__("model", "")),
            ("seed", lambda row: row.__setitem__("seed", True)),
            ("seed", lambda row: row.__setitem__("seed", 2025)),
            ("context", lambda row: row.__setitem__("context", 5)),
            ("prediction_length", lambda row: row.__setitem__("prediction_length", 9)),
            ("config_sha256", lambda row: row.__setitem__("config_sha256", "abc")),
            ("data_sha256", lambda row: row.__setitem__("data_sha256", "A" * 64)),
            ("git_sha", lambda row: row.__setitem__("git_sha", "deadbeef")),
            ("environment", lambda row: row.__setitem__("environment", "")),
            ("environment", lambda row: row.__setitem__("environment", {})),
            ("environment", lambda row: row.__setitem__("environment", [])),
            ("device", lambda row: row.__setitem__("device", "")),
            ("updates", lambda row: row.__setitem__("updates", True)),
            ("updates", lambda row: row.__setitem__("updates", -1)),
            ("selection_rule", lambda row: row.__setitem__("selection_rule", "")),
            ("dev_metric", lambda row: row.__setitem__("dev_metric", True)),
            ("dev_metric", lambda row: row.__setitem__("dev_metric", float("nan"))),
            ("dev_metric", lambda row: row.__setitem__("dev_metric", -0.1)),
            ("elapsed_seconds", lambda row: row.__setitem__("elapsed_seconds", "1.5")),
            ("peak_memory_bytes", lambda row: row.__setitem__("peak_memory_bytes", True)),
            ("status", lambda row: row.__setitem__("status", "pending")),
            ("failure_reason", lambda row: row.__setitem__("failure_reason", "should be null")),
        ]
        for field, mutate in cases:
            with self.subTest(field=field):
                manifest = copy.deepcopy(base)
                mutate(manifest)
                self.assert_record_error(field, validate_run_manifest, manifest)

    def test_failed_manifest_allows_missing_measurements_and_requires_reason(self) -> None:
        base = _build_run_manifest(2, SHORT_RUN_ID, "b" * 64)
        failed = copy.deepcopy(base)
        failed.update(
            {
                "status": "failed",
                "failure_reason": "synthetic failure before selection",
                "updates": None,
                "dev_metric": None,
                "elapsed_seconds": None,
                "peak_memory_bytes": None,
            }
        )
        validate_run_manifest(failed)

        missing_reason = copy.deepcopy(failed)
        missing_reason["failure_reason"] = None
        self.assert_record_error("failure_reason", validate_run_manifest, missing_reason)

        empty_reason = copy.deepcopy(failed)
        empty_reason["failure_reason"] = ""
        self.assert_record_error("failure_reason", validate_run_manifest, empty_reason)

        success_missing_metric = copy.deepcopy(base)
        success_missing_metric["dev_metric"] = None
        self.assert_record_error("dev_metric", validate_run_manifest, success_missing_metric)

        success_missing_peak = copy.deepcopy(base)
        success_missing_peak["peak_memory_bytes"] = None
        self.assert_record_error("peak_memory_bytes", validate_run_manifest, success_missing_peak)

    def test_run_manifest_write_checks_hashes_and_does_not_create_failures(self) -> None:
        no_split_root = self.temp_path / "no split root"
        manifest = _build_run_manifest(2, SHORT_RUN_ID, "b" * 64)
        self.assert_record_error(
            "data_sha256",
            write_run_manifest,
            manifest,
            CONFIG_PATH,
            no_split_root,
        )
        self.assertFalse(no_split_root.exists())

        self.write_split()
        assert self.data_sha256 is not None
        wrong_config = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        wrong_config["config_sha256"] = "0" * 64
        self.assert_record_error(
            "config_sha256",
            write_run_manifest,
            wrong_config,
            CONFIG_PATH,
            self.root,
        )
        self.assertFalse((self.root / "runs" / "pilot" / SHORT_RUN_ID).exists())

        wrong_data = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        wrong_data["data_sha256"] = "0" * 64
        self.assert_record_error(
            "data_sha256",
            write_run_manifest,
            wrong_data,
            CONFIG_PATH,
            self.root,
        )
        self.assertFalse((self.root / "runs" / "pilot" / SHORT_RUN_ID).exists())

    def test_run_id_rejects_traversal_absolute_and_reserved_names(self) -> None:
        invalid_ids = [
            "../escape",
            "/absolute",
            "C:\\absolute",
            "nested/directory",
            "nested\\directory",
            "..",
            ".",
            "bad:name",
            "bad|name",
            "bad?name",
            "bad*name",
            "bad<name",
            "trailing.",
            " leading-space",
            "metrics.csv",
            "CON",
            "",
            "x" * 256,
        ]
        for run_id in invalid_ids:
            with self.subTest(run_id=run_id):
                manifest = _build_run_manifest(2, run_id, "b" * 64)
                self.assert_record_error("run_id", validate_run_manifest, manifest)
                self.assert_record_error(
                    "run_id",
                    write_run_manifest,
                    manifest,
                    CONFIG_PATH,
                    self.root,
                )
        self.assertFalse(self.root.exists())
        self.assertFalse((self.temp_path / "escape").exists())

    def test_existing_run_directory_is_not_overwritten_or_damaged(self) -> None:
        self.write_split()
        assert self.data_sha256 is not None
        manifest = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        run_path = write_run_manifest(manifest, CONFIG_PATH, self.root)
        run_dir = run_path.parent
        extra_file = run_dir / "keep.txt"
        extra_file.write_text("keep this file\n", encoding="utf-8")
        before = _tree_snapshot(run_dir)
        original_manifest_bytes = run_path.read_bytes()

        replacement = copy.deepcopy(manifest)
        replacement["dev_metric"] = 0.75
        self.assert_record_error(
            "run_id",
            write_run_manifest,
            replacement,
            CONFIG_PATH,
            self.root,
        )

        self.assertEqual(_tree_snapshot(run_dir), before)
        self.assertEqual(run_path.read_bytes(), original_manifest_bytes)
        self.assertEqual(extra_file.read_text(encoding="utf-8"), "keep this file\n")
        self.assertEqual(read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID), manifest)

    def test_json_record_extra_fields_are_preserved(self) -> None:
        self.split_rows[0]["fixture_note"] = {"synthetic": True, "values": [1, 2]}
        self.write_split()
        split_read = read_split_manifest(CONFIG_PATH, self.root)
        self.assertEqual(split_read[0]["fixture_note"], {"synthetic": True, "values": [1, 2]})

        assert self.data_sha256 is not None
        manifest = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        manifest["fixture_note"] = ["synthetic fixture", 1, True]
        write_run_manifest(manifest, CONFIG_PATH, self.root)
        self.assertEqual(
            read_run_manifest(CONFIG_PATH, self.root, SHORT_RUN_ID)["fixture_note"],
            ["synthetic fixture", 1, True],
        )

    def test_failed_run_manifest_is_saved_but_not_paired(self) -> None:
        self.write_split()
        assert self.data_sha256 is not None
        failed = _build_run_manifest(10, "synthetic-failed", self.data_sha256)
        failed.update(
            {
                "status": "failed",
                "failure_reason": "synthetic failure",
                "updates": None,
                "dev_metric": None,
                "elapsed_seconds": None,
                "peak_memory_bytes": None,
            }
        )
        write_run_manifest(failed, CONFIG_PATH, self.root)
        read_back = read_run_manifest(CONFIG_PATH, self.root, "synthetic-failed")
        self.assertEqual(read_back, failed)
        validate_run_manifest(failed)

        short = _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256)
        long = _build_run_manifest(10, LONG_RUN_ID, self.data_sha256)
        rows = _build_metrics_rows(self.split_rows)
        with self.assertRaises(RecordError) as caught:
            self.evaluation(self.split_rows, rows, [short, long, failed])
        self.assertEqual(caught.exception.field, "status")


class MetricsTests(RecordsTestCase):
    def test_metrics_rejects_missing_empty_bad_types_bool_and_nonfinite_values(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        first = rows[0]
        cases = [
            ("mse", lambda row: row.pop("mse")),
            ("run_id", lambda row: row.__setitem__("run_id", "")),
            ("model", lambda row: row.__setitem__("model", "")),
            ("horizon", lambda row: row.__setitem__("horizon", True)),
            ("horizon", lambda row: row.__setitem__("horizon", 0)),
            ("horizon", lambda row: row.__setitem__("horizon", 11)),
            ("repeat", lambda row: row.__setitem__("repeat", True)),
            ("origin", lambda row: row.__setitem__("origin", True)),
            ("seed", lambda row: row.__setitem__("seed", True)),
            ("seed", lambda row: row.__setitem__("seed", 2025)),
            ("context", lambda row: row.__setitem__("context", 3)),
            ("perturbation", lambda row: row.__setitem__("perturbation", "other")),
            ("split", lambda row: row.__setitem__("split", "test")),
            ("mse", lambda row: row.__setitem__("mse", -0.1)),
            ("mse", lambda row: row.__setitem__("mse", float("nan"))),
            ("mae", lambda row: row.__setitem__("mae", float("inf"))),
            ("mae", lambda row: row.__setitem__("mae", True)),
            ("target_ids", lambda row: row.__setitem__("target_ids", list(row["frame_ids"])) if "frame_ids" in row else row.__setitem__("target_ids", list(range(row["origin"], row["origin"] + 10)))),
            ("target_ids", lambda row: row.__setitem__("target_ids", list(range(row["origin"] + 1, row["origin"] + 11))[:-1])),
            ("target_ids", lambda row: row.__setitem__("target_ids", [float(value) for value in row["target_ids"]])),
            ("protected_tail_sha256", lambda row: row.__setitem__("protected_tail_sha256", "short")),
            ("target_sha256", lambda row: row.__setitem__("target_sha256", "A" * 64)),
            ("pixels_changed", lambda row: row.__setitem__("pixels_changed", -1)),
        ]
        for field, mutate in cases:
            with self.subTest(field=field):
                row = copy.deepcopy(first)
                mutate(row)
                self.assert_record_error(field, validate_metrics, [row])

        self.assert_record_error("metrics", validate_metrics, [])

        # The public record validator allows train for record serialization, but
        # evaluation restricts the expected split to dev or pilot_check.
        train_row = copy.deepcopy(first)
        train_row["split"] = "train"
        validate_metrics([train_row])

    def test_metrics_perturbation_rules(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        clean = copy.deepcopy(rows[0])
        shuffle = copy.deepcopy(rows[2])
        optional_rows = _build_metrics_rows(self.split_rows, include_optional=True)
        reverse = copy.deepcopy(next(row for row in optional_rows if row["perturbation"] == "reverse"))
        fill = copy.deepcopy(next(row for row in optional_rows if row["perturbation"] == "fill"))

        cases = [
            ("repeat", clean, lambda row: row.__setitem__("repeat", 1)),
            ("perturbation_seed", clean, lambda row: row.__setitem__("perturbation_seed", 1)),
            ("permutation", clean, lambda row: row.__setitem__("permutation", _rotation(1))),
            ("pixels_changed", clean, lambda row: row.__setitem__("pixels_changed", 1)),
            ("context", shuffle, lambda row: row.__setitem__("context", 2)),
            ("repeat", shuffle, lambda row: row.__setitem__("repeat", 0)),
            ("repeat", shuffle, lambda row: row.__setitem__("repeat", 6)),
            ("perturbation_seed", shuffle, lambda row: row.__setitem__("perturbation_seed", None)),
            ("perturbation_seed", shuffle, lambda row: row.__setitem__("perturbation_seed", True)),
            ("permutation", shuffle, lambda row: row.__setitem__("permutation", list(range(8)))),
            ("permutation", shuffle, lambda row: row.__setitem__("permutation", [0, 1, 2])),
            ("permutation", shuffle, lambda row: row.__setitem__("permutation", [True] + [1, 2, 3, 4, 5, 6, 7])),
            ("context", reverse, lambda row: row.__setitem__("context", 2)),
            ("repeat", reverse, lambda row: row.__setitem__("repeat", 1)),
            ("perturbation_seed", reverse, lambda row: row.__setitem__("perturbation_seed", 1)),
            ("context", fill, lambda row: row.__setitem__("context", 2)),
            ("repeat", fill, lambda row: row.__setitem__("repeat", 1)),
            ("permutation", fill, lambda row: row.__setitem__("permutation", _rotation(2))),
        ]
        for field, source, mutate in cases:
            with self.subTest(field=field):
                row = copy.deepcopy(source)
                mutate(row)
                self.assert_record_error(field, validate_metrics, [row])

    def test_shuffle_parameter_consistency_and_distinctness(self) -> None:
        rows = _build_metrics_rows(self.split_rows)

        inconsistent = copy.deepcopy(rows)
        changed = False
        for row in inconsistent:
            if (
                row["sample_id"] == "sample-b1"
                and row["perturbation"] == "shuffle"
                and row["repeat"] == 1
                and row["horizon"] == 1
            ):
                row["permutation"] = _rotation(6)
                changed = True
                break
        self.assertTrue(changed)
        self.assert_record_error("permutation", validate_metrics, inconsistent)

        repeated = copy.deepcopy(rows)
        permutation_repeat_one = next(
            row["permutation"]
            for row in repeated
            if row["sample_id"] == "sample-b2"
            and row["perturbation"] == "shuffle"
            and row["repeat"] == 1
        )
        changed = False
        for row in repeated:
            if (
                row["sample_id"] == "sample-b2"
                and row["perturbation"] == "shuffle"
                and row["repeat"] == 2
                and row["horizon"] == 1
            ):
                row["permutation"] = list(permutation_repeat_one)
                changed = True
                break
        self.assertTrue(changed)
        self.assert_record_error("permutation", validate_metrics, repeated)

        duplicated_clean = copy.deepcopy(rows)
        duplicated_clean.append(copy.deepcopy(rows[0]))
        self.assert_record_error("metrics", validate_metrics, duplicated_clean)

    def test_zero_pixels_changed_shuffle_rows_are_kept_for_all_ten_horizons(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        self.assertEqual(len(rows), 210)
        zero_rows = [
            row
            for row in rows
            if row["sample_id"] == "sample-b1"
            and row["perturbation"] == "shuffle"
            and row["repeat"] == 2
        ]
        self.assertEqual(len(zero_rows), 10)
        self.assertEqual({row["horizon"] for row in zero_rows}, set(range(1, 11)))
        self.assertTrue(all(row["pixels_changed"] == 0 for row in zero_rows))
        self.assertTrue(all(row["permutation"] == zero_rows[0]["permutation"] for row in zero_rows))
        self.assertNotEqual(zero_rows[0]["permutation"], list(range(8)))
        validate_metrics(rows)
        validate_evaluation(
            self.split_rows,
            rows,
            [
                _build_run_manifest(2, SHORT_RUN_ID, "b" * 64),
                _build_run_manifest(10, LONG_RUN_ID, "b" * 64),
            ],
            expected_split="dev",
            expected_config_sha256=CONFIG_SHA256,
            expected_data_sha256="b" * 64,
        )

    def test_pixels_changed_must_be_constant_for_one_input_treatment(self) -> None:
        cases = (
            ("shuffle", False, 1),
            ("reverse", True, 0),
            ("fill", True, 0),
        )
        for perturbation, include_optional, repeat in cases:
            with self.subTest(perturbation=perturbation):
                rows = _build_metrics_rows(self.split_rows, include_optional=include_optional)
                original_count = len(rows)
                target_rows = [
                    row
                    for row in rows
                    if row["sample_id"] == "sample-b2"
                    and row["perturbation"] == perturbation
                    and row["repeat"] == repeat
                ]
                self.assertEqual(len(target_rows), 10)
                target_rows[0]["pixels_changed"] += 1
                self.assertEqual(len(rows), original_count)
                error = self.assert_record_error("pixels_changed", validate_metrics, rows)
                self.assertIsNotNone(error.record_key)
                self.assertIn("sample-b2", error.record_key)
                self.assertIn(perturbation, error.record_key)

    def test_pixels_changed_may_vary_by_run_id(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        alternate_run = copy.deepcopy(
            [row for row in rows if row["perturbation"] == "shuffle"]
        )
        for row in alternate_run:
            row["run_id"] = "synthetic-long-alternate"
            row["pixels_changed"] += 1000
        validate_metrics(rows + alternate_run)

    def test_validate_metrics_does_not_require_all_ten_horizons(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        validate_metrics([row for row in rows if row["horizon"] == 1])

    def test_metrics_csv_roundtrip_preserves_types_order_and_extra_columns(self) -> None:
        rows = _build_metrics_rows(self.split_rows)
        rows[0]["synthetic_note"] = {"kind": "fixture", "numbers": [1, 2, 3]}
        rows[1]["synthetic_note"] = None
        rows[2]["another_extra"] = "kept"
        write_metrics(rows, CONFIG_PATH, self.root)
        read_back = read_metrics(CONFIG_PATH, self.root)
        self.assertEqual(read_back, rows)
        self.assertEqual(read_back[2]["another_extra"], "kept")
        self.assertEqual(read_back[1]["synthetic_note"], None)
        self.assertNotIn("synthetic_note", read_back[2])

        with self.assertRaises(RecordError) as caught:
            write_metrics(rows, CONFIG_PATH, self.root)
        self.assertEqual(caught.exception.field, "path")


class EvaluationTests(RecordsTestCase):
    def test_evaluation_rejects_missing_last_batch_horizon_and_repeat(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        without_last_batch = [row for row in rows if row["sample_id"] != "sample-a1"]
        self.assert_record_error("metrics", self.evaluation, split_rows, without_last_batch, manifests)

        without_horizon = [
            row for row in rows if not (row["sample_id"] == "sample-b1" and row["horizon"] == 5)
        ]
        self.assert_record_error("metrics", self.evaluation, split_rows, without_horizon, manifests)

        without_repeat = [
            row
            for row in rows
            if not (
                row["sample_id"] == "sample-b2"
                and row["perturbation"] == "shuffle"
                and row["repeat"] == 5
            )
        ]
        self.assert_record_error("metrics", self.evaluation, split_rows, without_repeat, manifests)

        duplicated_clean = copy.deepcopy(rows)
        duplicated_clean.append(copy.deepcopy(rows[0]))
        self.assert_record_error("metrics", self.evaluation, split_rows, duplicated_clean, manifests)

        optional_row = next(
            row
            for row in _build_metrics_rows(self.split_rows, include_optional=True)
            if row["perturbation"] == "reverse"
        )
        extra_rows = copy.deepcopy(rows)
        extra_rows.append(optional_row)
        self.assert_record_error("metrics", self.evaluation, split_rows, extra_rows, manifests)

    def test_dropping_final_batch_from_both_windows_is_still_rejected(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        first_batch_rows = _build_metrics_rows(self.split_rows[:2])
        self.assertEqual(len(first_batch_rows), 140)
        self.assert_record_error(
            "metrics",
            self.evaluation,
            split_rows,
            first_batch_rows,
            manifests,
        )

    def test_evaluation_rejects_target_misalignment_and_wrong_sample_hashes(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        target_misaligned = copy.deepcopy(rows)
        changed = next(row for row in target_misaligned if row["sample_id"] == "sample-b1")
        changed["origin"] = 19
        changed["target_ids"] = list(range(20, 30))
        self.assert_record_error("origin", self.evaluation, split_rows, target_misaligned, manifests)

        protected_mismatch = copy.deepcopy(rows)
        next(row for row in protected_mismatch if row["sample_id"] == "sample-b1")[
            "protected_tail_sha256"
        ] = _digest("wrong-tail")
        self.assert_record_error("protected_tail_sha256", self.evaluation, split_rows, protected_mismatch, manifests)

        target_hash_mismatch = copy.deepcopy(rows)
        next(row for row in target_hash_mismatch if row["sample_id"] == "sample-b1")["target_sha256"] = _digest(
            "wrong-target"
        )
        self.assert_record_error("target_sha256", self.evaluation, split_rows, target_hash_mismatch, manifests)

        wrong_sample = copy.deepcopy(rows)
        next(row for row in wrong_sample if row["sample_id"] == "sample-b1")["source_id"] = "source-b2"
        self.assert_record_error("source_id", self.evaluation, split_rows, wrong_sample, manifests)

    def test_evaluation_rejects_wrong_seed_data_and_config_hashes(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        wrong_seed = copy.deepcopy(manifests)
        wrong_seed[0]["seed"] = 2025
        self.assert_record_error("seed", self.evaluation, split_rows, rows, wrong_seed)

        wrong_config = copy.deepcopy(manifests)
        wrong_config[0]["config_sha256"] = "0" * 64
        self.assert_record_error("config_sha256", self.evaluation, split_rows, rows, wrong_config)

        wrong_data = copy.deepcopy(manifests)
        wrong_data[1]["data_sha256"] = "0" * 64
        self.assert_record_error("data_sha256", self.evaluation, split_rows, rows, wrong_data)

        wrong_metric_seed = copy.deepcopy(rows)
        wrong_metric_seed[0]["seed"] = 2025
        self.assert_record_error("seed", validate_metrics, wrong_metric_seed)

        wrong_metric_target = copy.deepcopy(rows)
        wrong_metric_target[0]["target_sha256"] = _digest("wrong-target")
        self.assert_record_error("target_sha256", self.evaluation, split_rows, wrong_metric_target, manifests)

    def test_evaluation_rejects_failed_duplicate_and_missing_run_manifests(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        self.assert_record_error("context", self.evaluation, split_rows, rows, [manifests[0]])
        self.assert_record_error("context", self.evaluation, split_rows, rows, [manifests[1]])

        duplicate = [manifests[0], copy.deepcopy(manifests[0]), manifests[1]]
        self.assert_record_error("run_id", self.evaluation, split_rows, rows, duplicate)

        failed = copy.deepcopy(manifests[1])
        failed.update(
            {
                "status": "failed",
                "failure_reason": "synthetic failure",
                "updates": None,
                "dev_metric": None,
                "elapsed_seconds": None,
                "peak_memory_bytes": None,
            }
        )
        self.assert_record_error("status", self.evaluation, split_rows, rows, [manifests[0], failed])

        missing_run = copy.deepcopy(rows)
        missing_run[0]["run_id"] = "no-such-run"
        self.assert_record_error("run_id", self.evaluation, split_rows, missing_run, manifests)

        wrong_model = copy.deepcopy(rows)
        wrong_model[0]["model"] = "another-model"
        self.assert_record_error("model", self.evaluation, split_rows, wrong_model, manifests)

        wrong_context = copy.deepcopy(rows)
        wrong_context[0]["context"] = 10
        self.assert_record_error("context", self.evaluation, split_rows, wrong_context, manifests)

    def test_duplicate_long_window_rejects_reassigned_shuffle_run_ids(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        short_manifest, long_manifest = manifests
        copied_long = copy.deepcopy(long_manifest)
        copied_long["run_id"] = "synthetic-long-copy"
        copied_long["updates"] = 777
        run_manifests = [short_manifest, long_manifest, copied_long]

        all_shuffles = copy.deepcopy(rows)
        for row in all_shuffles:
            if row["perturbation"] == "shuffle":
                row["run_id"] = copied_long["run_id"]
        self.assertEqual(len(all_shuffles), 210)
        self.assert_record_error("context", self.evaluation, split_rows, all_shuffles, run_manifests)

        one_shuffle = copy.deepcopy(rows)
        changed = next(row for row in one_shuffle if row["perturbation"] == "shuffle")
        changed["run_id"] = copied_long["run_id"]
        self.assertEqual(len(one_shuffle), 210)
        self.assert_record_error("context", self.evaluation, split_rows, one_shuffle, run_manifests)

    def test_models_a_and_b_must_both_be_covered(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        assert self.data_sha256 is not None
        other_short = _build_run_manifest(
            2,
            OTHER_SHORT_RUN_ID,
            self.data_sha256,
            model=OTHER_MODEL,
        )
        other_long = _build_run_manifest(
            10,
            OTHER_LONG_RUN_ID,
            self.data_sha256,
            model=OTHER_MODEL,
        )
        all_manifests = manifests + [other_short, other_long]
        other_rows = _build_metrics_rows(
            self.split_rows,
            model=OTHER_MODEL,
            short_run_id=OTHER_SHORT_RUN_ID,
            long_run_id=OTHER_LONG_RUN_ID,
        )
        for row in other_rows:
            if row["perturbation"] != "clean":
                row["pixels_changed"] += 100
        self.assertEqual(len(rows), 210)
        self.assertEqual(len(other_rows), 210)

        self.assert_record_error("run_id", self.evaluation, split_rows, rows, all_manifests)

        combined = rows + other_rows
        shuffled = copy.deepcopy(combined)
        random.Random(23).shuffle(shuffled)
        self.assertNotEqual(shuffled, combined)
        summary = self.evaluation(split_rows, shuffled, all_manifests)
        self.assertEqual(
            summary,
            EvaluationSummary(
                sample_count=3,
                row_count=420,
                clean_rows=120,
                shuffle_rows=300,
                optional_rows=0,
                run_count=4,
                dataset_count=1,
            ),
        )

    def test_single_window_and_unreferenced_run_manifests_are_rejected(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        self.assert_record_error("context", self.evaluation, split_rows, rows, [manifests[0]])
        self.assert_record_error("context", self.evaluation, split_rows, rows, [manifests[1]])

        short_only_rows = [row for row in rows if row["context"] == 2]
        self.assert_record_error(
            "run_id",
            self.evaluation,
            split_rows,
            short_only_rows,
            manifests,
        )

        extra_short = _build_run_manifest(
            2,
            "synthetic-extra-short",
            self.data_sha256,
            model="synthetic-extra-model",
        )
        extra_long = _build_run_manifest(
            10,
            "synthetic-extra-long",
            self.data_sha256,
            model="synthetic-extra-model",
        )
        self.assert_record_error(
            "run_id",
            self.evaluation,
            split_rows,
            rows,
            manifests + [extra_short, extra_long],
        )

        extra_single = _build_run_manifest(
            10,
            "synthetic-extra-single",
            self.data_sha256,
            model="synthetic-extra-model",
        )
        self.assert_record_error(
            "context",
            self.evaluation,
            split_rows,
            rows,
            manifests + [extra_single],
        )

    def test_mixed_record_types_are_rejected_in_one_evaluation(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        mixed = copy.deepcopy(manifests)
        mixed[1]["record_type"] = "formal_run"
        self.assert_record_error("record_type", self.evaluation, split_rows, rows, mixed)

    def test_every_target_dataset_requires_a_comparison_group(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()
        extra = copy.deepcopy(split_rows[-1])
        extra["dataset"] = "synthetic_second_dataset"
        extra["sample_id"] = "sample-second-dataset"
        extra["source_id"] = "source-second-dataset"
        extra["group_id"] = "group-second-dataset"
        self.assert_record_error(
            "dataset",
            self.evaluation,
            split_rows + [extra],
            rows,
            manifests,
        )

    def test_evaluation_rejects_bad_expected_split_and_empty_inputs(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        for split in ("train", "test", "formal", ""):
            with self.subTest(split=split):
                with self.assertRaises(RecordError) as caught:
                    validate_evaluation(
                        split_rows,
                        rows,
                        manifests,
                        expected_split=split,
                        expected_config_sha256=CONFIG_SHA256,
                        expected_data_sha256=self.data_sha256,
                    )
                self.assertEqual(caught.exception.field, "expected_split")

        self.assert_record_error("records", self.evaluation, [], rows, manifests)
        self.assert_record_error("metrics", self.evaluation, split_rows, [], manifests)
        self.assert_record_error("run_manifests", self.evaluation, split_rows, rows, [])

        split_row_train = copy.deepcopy(rows[0])
        split_row_train["split"] = "train"
        self.assert_record_error(
            "split",
            self.evaluation,
            split_rows,
            [split_row_train] + copy.deepcopy(rows[1:]),
            manifests,
        )

        self.assert_record_error(
            "expected_config_sha256",
            validate_evaluation,
            split_rows,
            rows,
            manifests,
            expected_split="dev",
            expected_config_sha256="bad",
            expected_data_sha256=self.data_sha256,
        )

    def test_pilot_check_split_is_also_a_valid_evaluation_split(self) -> None:
        self.split_rows = _build_split_rows(split="pilot_check")
        self.write_split()
        assert self.data_sha256 is not None
        manifests = [
            _build_run_manifest(2, SHORT_RUN_ID, self.data_sha256),
            _build_run_manifest(10, LONG_RUN_ID, self.data_sha256),
        ]
        rows = _build_metrics_rows(self.split_rows)
        summary = validate_evaluation(
            self.split_rows,
            rows,
            manifests,
            expected_split="pilot_check",
            expected_config_sha256=CONFIG_SHA256,
            expected_data_sha256=self.data_sha256,
        )
        self.assertEqual(summary.row_count, 210)
        self.assertEqual(summary.clean_rows, 60)
        self.assertEqual(summary.shuffle_rows, 150)

    def test_evaluation_rejects_manifest_row_metadata_mismatch(self) -> None:
        split_rows, rows, manifests = self.in_memory_eval_inputs()

        wrong_dataset = copy.deepcopy(rows)
        wrong_dataset[0]["dataset"] = "another_dataset"
        self.assert_record_error("dataset", self.evaluation, split_rows, wrong_dataset, manifests)

        wrong_source = copy.deepcopy(rows)
        wrong_source[0]["source_id"] = "source-b2"
        self.assert_record_error("source_id", self.evaluation, split_rows, wrong_source, manifests)

        wrong_sample = copy.deepcopy(rows)
        wrong_sample[0]["sample_id"] = "unknown-sample"
        self.assert_record_error("sample_id", self.evaluation, split_rows, wrong_sample, manifests)

if __name__ == "__main__":
    unittest.main()
