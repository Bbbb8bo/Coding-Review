"""Engineering tests for B3 public-data access and local Moving MNIST samples."""

from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from temporal_review import mnist_io
from temporal_review import moving_mnist as b3
from temporal_review.mnist_io import (
    MnistIOError,
    adapt_author_test_fixture,
    load_idx_images,
    load_idx_labels,
    load_mnist_train,
)
from temporal_review.moving_mnist import (
    DATASET,
    FRAME_IDS,
    GENERATOR_VERSION,
    ORIGIN,
    PREPROCESSING_VERSION,
    TARGET_IDS,
    MovingMNISTError,
    build_source_pools,
    combo_split_owner,
    derive_candidate_seed,
    derive_sample_seed,
    generate_sample,
    iter_samples,
    raw_manifest,
    read_author_test_sequences,
    source_example_selection,
    split_row_for_sample,
    trajectory_split_owner,
    validate_isolation,
    verify_evidence_with_pools,
    write_evidence,
)
from temporal_review.records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot.toml"


def _fixture_image(label: int, index: int) -> bytes:
    data = bytearray(784)
    data[0] = label
    data[1] = index & 0xFF
    data[2] = (index >> 8) & 0xFF
    data[3] = (label * 17 + index * 29) & 0xFF
    for position in range(4, 784):
        data[position] = (
            label * 13 + index * 7 + position * 3 + (position // 28) * 11
        ) & 0xFF
    return bytes(data)


def _fixture_data() -> tuple[list[bytes], list[int]]:
    images: list[bytes] = []
    labels: list[int] = []
    for label in range(10):
        for index in range(100):
            images.append(_fixture_image(label, label * 100 + index))
            labels.append(label)
    # Same actual image at a second source index; it must remain in one split.
    images.append(images[5])
    labels.append(labels[5])
    return images, labels


def _write_idx_gz(
    path: Path,
    *,
    magic: int,
    count: int,
    payload: bytes,
    rows: int | None = None,
    columns: int | None = None,
) -> None:
    if rows is None and columns is None:
        header = struct.pack(">II", magic, count)
    else:
        header = struct.pack(">IIII", magic, count, rows, columns)
    with gzip.open(path, "wb") as handle:
        handle.write(header + payload)


def _valid_fixture_paths(root: Path) -> tuple[Path, Path, Path]:
    images, labels = _fixture_data()
    directory = root / "mnist"
    directory.mkdir(parents=True, exist_ok=True)
    image_path = directory / "train-images-idx3-ubyte.gz"
    label_path = directory / "train-labels-idx1-ubyte.gz"
    _write_idx_gz(
        image_path,
        magic=2051,
        count=len(images),
        rows=28,
        columns=28,
        payload=b"".join(images),
    )
    _write_idx_gz(
        label_path,
        magic=2049,
        count=len(labels),
        payload=bytes(labels),
    )
    return image_path, label_path, root / "mnist_test_seq.npy"


def _rewrite_split_rows(root: Path, rows: list[dict]) -> None:
    path = root / "data" / "derived" / "split.jsonl"
    text = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
        for row in rows
    )
    path.write_text(text, encoding="utf-8", newline="\n")


class _FakeResponse:
    def __init__(
        self,
        payload: bytes,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self.headers = dict(headers or {})
        self._payload = payload
        self._offset = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            block = self._payload[self._offset :]
        else:
            block = self._payload[self._offset : self._offset + size]
        self._offset += len(block)
        return block

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_args) -> bool:
        return False


class B3TestCase(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory(prefix="b3-moving-fixture-")
        cls.root = Path(cls._temporary.name)
        cls.addClassCleanup(cls._temporary.cleanup)
        cls.raw = cls.root / "raw"
        image_path, label_path, cls.author_test_path = _valid_fixture_paths(cls.raw)
        # A deliberately undecodable fake author test file; train/dev must ignore it.
        cls.author_test_path.write_bytes(b"not a real Moving MNIST test file")
        cls.images = load_idx_images(image_path, expected_count=1001)
        cls.labels = load_idx_labels(label_path, expected_count=1001)
        cls.pools = build_source_pools(
            [cls.images.image(index) for index in range(cls.images.count)],
            [cls.labels.label(index) for index in range(cls.labels.count)],
            image_file_sha256=mnist_io.sha256_file(image_path),
            label_file_sha256=mnist_io.sha256_file(label_path),
            image_file_md5=mnist_io.md5_file(image_path),
            label_file_md5=mnist_io.md5_file(label_path),
        )
        cls.train_samples = list(iter_samples(cls.pools, "train", count=8))
        cls.dev_samples = list(iter_samples(cls.pools, "dev", count=8))
        cls.train_rows = [split_row_for_sample(sample) for sample in cls.train_samples]
        cls.dev_rows = [split_row_for_sample(sample) for sample in cls.dev_samples]

    def assertMovingMNISTError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(MovingMNISTError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def assertRecordError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(RecordError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception


class SourcePoolTests(B3TestCase):
    def test_small_idx_fixture_duplicate_and_disjoint_source_pools(self) -> None:
        self.assertEqual(self.images.count, 1001)
        self.assertEqual(self.labels.count, 1001)
        self.assertEqual(self.pools.raw_image_count, 1001)
        self.assertEqual(self.pools.unique_image_count, 1000)
        self.assertEqual(self.pools.duplicate_index_count, 1)
        duplicate = next(image for image in self.pools.train + self.pools.dev if len(image.indices) > 1)
        self.assertEqual(duplicate.indices, (5, 1000))
        self.assertEqual(duplicate.canonical_index, 5)
        self.assertEqual(duplicate.split, self.pools.lookup(duplicate.split, 5, duplicate.digest).split)
        self.assertEqual(
            b3.source_split_for_digest(duplicate.digest),
            duplicate.split,
        )
        train_digests = {image.digest for image in self.pools.train}
        dev_digests = {image.digest for image in self.pools.dev}
        self.assertFalse(train_digests & dev_digests)
        for split in ("train", "dev"):
            for label in range(10):
                self.assertTrue(self.pools.by_split_label[split][label])
        summary = self.pools.summary()
        self.assertFalse(summary["author_test_file_used"])
        self.assertEqual(summary["raw_image_count"], 1001)
        self.assertEqual(summary["duplicate_index_count"], 1)

    def test_source_pool_duplicate_owner_is_deterministic(self) -> None:
        images, labels = _fixture_data()
        second = _fixture_data()
        pools_two = build_source_pools(
            second[0],
            second[1],
            image_file_sha256="a" * 64,
            label_file_sha256="b" * 64,
            image_file_md5="c" * 32,
            label_file_md5="d" * 32,
        )
        self.assertEqual(
            [(image.digest, image.split) for image in self.pools.train],
            [(image.digest, image.split) for image in pools_two.train],
        )
        self.assertEqual(
            [(image.digest, image.split) for image in self.pools.dev],
            [(image.digest, image.split) for image in pools_two.dev],
        )
        self.assertEqual(len({image.digest for image in pools_two.train + pools_two.dev}), 1000)


class GenerationTests(B3TestCase):
    def test_stable_sample_order_batching_and_prefix(self) -> None:
        direct = [generate_sample(self.pools, "train", index) for index in range(4)]
        iterated = list(iter_samples(self.pools, "train", count=4))
        for left, right in zip(direct, iterated):
            self.assertEqual(left.frames, right.frames)
            self.assertEqual(left.parameters, right.parameters)
            self.assertEqual(left.pixel_hashes(), right.pixel_hashes())
        reverse = [
            split_row_for_sample(generate_sample(self.pools, "train", index))
            for index in (3, 2, 1, 0)
        ]
        self.assertEqual(
            reverse,
            [split_row_for_sample(sample) for sample in reversed(direct)],
        )
        first_two = list(iter_samples(self.pools, "train", count=2))
        third = [generate_sample(self.pools, "train", 2)]
        self.assertEqual(
            [split_row_for_sample(sample) for sample in first_two + third],
            [split_row_for_sample(sample) for sample in direct[:3]],
        )
        prefix = list(iter_samples(self.pools, "train", count=2))
        self.assertEqual(
            [split_row_for_sample(sample) for sample in prefix],
            [split_row_for_sample(sample) for sample in direct[:2]],
        )
        self.assertEqual(
            derive_sample_seed("train", 0),
            generate_sample(self.pools, "train", 0).generator_seed,
        )
        self.assertEqual(
            derive_candidate_seed("train", 0, direct[0].candidate_index),
            direct[0].candidate_seed,
        )
        with self.assertRaises(MovingMNISTError) as caught:
            list(iter_samples(self.pools, "train", count=-1))
        self.assertEqual(caught.exception.field, "count")

    def test_sample_isolation_and_scene_protocol(self) -> None:
        report = validate_isolation(self.train_rows, self.dev_rows)
        self.assertEqual(report["source_digest_intersection"], 0)
        self.assertEqual(report["digit_combo_intersection"], 0)
        self.assertEqual(report["trajectory_intersection"], 0)
        for sample in self.train_samples + self.dev_samples:
            self.assertEqual(sample.shape, (20, 1, 64, 64))
            self.assertEqual(sample.dtype, "float32")
            self.assertEqual(sample.frames.typecode, "f")
            self.assertTrue(all(0.0 <= value <= 1.0 for value in sample.frames))
            self.assertEqual(sample.origin, ORIGIN)
            self.assertEqual(sample.frame_ids, FRAME_IDS)
            self.assertEqual(sample.target_ids, TARGET_IDS)
            self.assertEqual(sample.dataset, DATASET)
            self.assertEqual(sample.parameters["protocol"], b3.PROTOCOL)
            self.assertFalse(sample.parameters["author_test_used"])
            self.assertEqual(sample.parameters["source_pool"]["split"], sample.split)
            self.assertEqual(sample.parameters["digit_combo_owner"], combo_split_owner(sample.digit_labels))
            self.assertEqual(
                sample.parameters["trajectory_owner"],
                trajectory_split_owner(sample.trajectory_key),
            )
            self.assertEqual(
                sample.parameters["generator_version"],
                GENERATOR_VERSION,
            )
            self.assertEqual(
                sample.parameters["preprocessing_version"],
                PREPROCESSING_VERSION,
            )
            sources = sample.parameters["source_images"]
            self.assertEqual(len(sources), 2)
            self.assertNotEqual(sources[0]["digest_sha256"], sources[1]["digest_sha256"])
            for reference in sources:
                self.assertEqual(reference["split"], sample.split)
                self.assertEqual(len(reference["digest_sha256"]), 64)
            for detail in sample.parameters["trajectory"]:
                self.assertEqual(len(detail["rounded_anchor_positions"]), 20)
                for x, y in detail["rounded_anchor_positions"]:
                    self.assertTrue(0 <= x <= 36)
                    self.assertTrue(0 <= y <= 36)
            self.assertEqual(len(sample.long_history), 10 * 4096)
            self.assertEqual(len(sample.short_history), 2 * 4096)
            self.assertEqual(len(sample.target), 10 * 4096)
            self.assertEqual(sample.short_history, sample.long_history[-2 * 4096 :])
            self.assertEqual(sample.long_history + sample.target, sample.frames)

    def test_cross_split_source_combo_and_trajectory_mutations_are_rejected(self) -> None:
        train_source = self.train_rows[0]["parameters"]["source_images"][0]
        bad_sources = copy.deepcopy(self.dev_rows)
        bad_sources[0]["parameters"]["source_images"][0] = copy.deepcopy(train_source)
        self.assertMovingMNISTError(
            "source_pool",
            validate_isolation,
            self.train_rows,
            bad_sources,
        )
        train_combo = self.train_rows[0]["parameters"]["digit_combo_key"]
        bad_combos = copy.deepcopy(self.dev_rows)
        bad_combos[0]["parameters"]["digit_combo_key"] = copy.deepcopy(train_combo)
        self.assertMovingMNISTError(
            "digit_combo",
            validate_isolation,
            self.train_rows,
            bad_combos,
        )
        train_trajectory = self.train_rows[0]["parameters"]["trajectory_key"]
        bad_trajectories = copy.deepcopy(self.dev_rows)
        bad_trajectories[0]["parameters"]["trajectory_key"] = copy.deepcopy(train_trajectory)
        self.assertMovingMNISTError(
            "trajectory",
            validate_isolation,
            self.train_rows,
            bad_trajectories,
        )

    def test_sample_a4_contract_hashes_and_parameters(self) -> None:
        sample = self.train_samples[0]
        row = split_row_for_sample(sample)
        validate_split_manifest([row])
        self.assertEqual(row["dataset"], DATASET)
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["group_id"], sample.group_id)
        self.assertEqual(row["sample_id"], sample.sample_id)
        self.assertEqual(row["source_id"], sample.source_id)
        self.assertEqual(row["origin"], ORIGIN)
        self.assertEqual(row["frame_ids"], list(FRAME_IDS))
        self.assertEqual(row["target_ids"], list(TARGET_IDS))
        self.assertEqual(row["fps"], 1.0)
        self.assertEqual(row["preprocessing_version"], PREPROCESSING_VERSION)
        self.assertEqual(row["generator_version"], GENERATOR_VERSION)
        self.assertEqual(row["generator_seed"], sample.generator_seed)
        self.assertEqual(row["source_sha256"], sample.pixel_hashes().source_sha256)
        self.assertEqual(row["protected_tail_sha256"], sample.pixel_hashes().protected_tail_sha256)
        self.assertEqual(row["target_sha256"], sample.pixel_hashes().target_sha256)
        self.assertEqual(row["parameters"], sample.parameters)
        self.assertEqual(
            len(sample.pixel_hashes().source_sha256),
            64,
        )
        rebuilt = b3._render_from_parameters(row["parameters"], self.pools)
        self.assertEqual(rebuilt, sample.frames)
        self.assertEqual(sample.long_history + sample.target, sample.frames)
        self.assertEqual(sample.short_history, sample.long_history[-2 * 4096 :])
        self.assertEqual(sample.target_ids[0], sample.frame_ids[-1] + 1)


class EvidenceTests(B3TestCase):
    def _write_fixture_evidence(self, name: str) -> tuple[Path, dict]:
        output = self.root / f"evidence-{name}"
        report = write_evidence(
            self.pools,
            self.train_samples,
            self.dev_samples,
            output_dir=output,
            config_path=CONFIG_PATH,
            raw_root=self.raw,
        )
        return output, report

    def test_write_read_direct_rebuild_suffix_and_new_output(self) -> None:
        output, report = self._write_fixture_evidence("roundtrip")
        self.assertEqual(report["train_samples"], 8)
        self.assertEqual(report["dev_samples"], 8)
        self.assertEqual(report["author_test_used_in_train_dev"], False)
        self.assertGreaterEqual(report["train_source_examples"], 8)
        self.assertGreaterEqual(report["dev_source_examples"], 8)
        self.assertTrue((output / "data" / "derived" / "split.jsonl").is_file())
        self.assertTrue((output / "sequences" / "train_sequences.npy").is_file())
        self.assertTrue((output / "sequences" / "dev_sequences.npy").is_file())
        self.assertTrue((output / "source_examples.csv").is_file())
        self.assertTrue((output / "raw_manifest.json").is_file())
        self.assertTrue((output / "source_pool_summary.json").is_file())
        self.assertTrue((output / "isolation_report.json").is_file())
        self.assertTrue((output / "generation_report.json").is_file())
        self.assertGreaterEqual(len(list((output / "source_examples" / "train").glob("*.png"))), 8)
        self.assertGreaterEqual(len(list((output / "source_examples" / "dev").glob("*.png"))), 8)
        rows = read_split_manifest(CONFIG_PATH, output)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len([row for row in rows if row["split"] == "train"]), 8)
        self.assertEqual(len([row for row in rows if row["split"] == "dev"]), 8)
        self.assertEqual({row["origin"] for row in rows}, {ORIGIN})
        self.assertEqual({row["preprocessing_version"] for row in rows}, {PREPROCESSING_VERSION})
        for row in rows:
            self.assertEqual(row["frame_ids"], list(FRAME_IDS))
            self.assertEqual(row["target_ids"], list(TARGET_IDS))
            self.assertEqual(row["target_ids"][0], row["frame_ids"][-1] + 1)
        verification = verify_evidence_with_pools(
            self.pools,
            output_dir=output,
            config_path=CONFIG_PATH,
        )
        self.assertTrue(verification["success"])
        self.assertEqual(verification["rows"], 16)
        self.assertFalse(verification["author_test_used"])
        self.assertFalse(any(row["split"] == "pilot_check" for row in rows))
        with self.assertRaises(MovingMNISTError) as caught:
            write_evidence(
                self.pools,
                self.train_samples,
                self.dev_samples,
                output_dir=output,
                config_path=CONFIG_PATH,
                raw_root=self.raw,
            )
        self.assertEqual(caught.exception.field, "output")
        manifest = raw_manifest(self.raw)
        artifacts = {item["key"]: item for item in manifest["artifacts"]}
        self.assertEqual(artifacts["mnist_train_images"]["role"], "mnist_train_source_images")
        self.assertEqual(artifacts["mnist_train_images"]["source_page"], b3.MNIST_SOURCE_PAGE)
        self.assertEqual(artifacts["mnist_train_images"]["url"], b3.MNIST_MIRROR + "train-images-idx3-ubyte.gz")
        self.assertEqual(artifacts["mnist_train_images"]["license"], b3.LICENSE_UNVERIFIED)
        self.assertEqual(artifacts["moving_mnist_author_test"]["status"], "length_mismatch")
        self.assertFalse(artifacts["moving_mnist_author_test"]["sealed"])
        self.assertFalse(artifacts["moving_mnist_author_test"]["decode_allowed_before_e4"])
        self.assertFalse(manifest["local_protocol"] == artifacts["moving_mnist_author_test"]["role"])

    def test_target_rewrite_and_out_of_range_sequence_pixels_are_detected(self) -> None:
        output, _ = self._write_fixture_evidence("target-rewrite")
        sequence_path = output / "sequences" / "dev_sequences.npy"
        values, shape = mnist_io.read_npy_float32(sequence_path)
        self.assertEqual(shape, (8, 20, 1, 64, 64))
        target_index = 10 * 4096
        original = values[target_index]
        values[target_index] = 1.0 if original != 1.0 else 0.0
        sequence_path.unlink()
        mnist_io.write_npy_float32(
            sequence_path,
            values,
            shape=shape,
        )
        with self.assertRaises(MovingMNISTError) as caught:
            verify_evidence_with_pools(
                self.pools,
                output_dir=output,
                config_path=CONFIG_PATH,
            )
        self.assertIn(caught.exception.field, {"reconstruction", "hash"})

        output_bad, _ = self._write_fixture_evidence("out-of-range")
        sequence_path = output_bad / "sequences" / "dev_sequences.npy"
        values, shape = mnist_io.read_npy_float32(sequence_path)
        values[10 * 4096] = 2.0
        sequence_path.unlink()
        mnist_io.write_npy_float32(sequence_path, values, shape=shape)
        self.assertMovingMNISTError(
            "pixels",
            verify_evidence_with_pools,
            self.pools,
            output_dir=output_bad,
            config_path=CONFIG_PATH,
        )

    def test_frame_target_and_pixel_misalignment_rejected(self) -> None:
        row = split_row_for_sample(self.train_samples[0])
        bad_target = copy.deepcopy(row)
        bad_target["target_ids"] = list(range(11, 21))
        self.assertRecordError(
            "target_ids",
            validate_split_manifest,
            [bad_target],
        )
        bad_frames = copy.deepcopy(row)
        bad_frames["frame_ids"] = list(range(1, 11))
        self.assertRecordError(
            "frame_ids",
            validate_split_manifest,
            [bad_frames],
        )
        sample = self.train_samples[0]
        self.assertEqual(sample.short_history, sample.frames[8 * 4096 : 10 * 4096])
        self.assertEqual(sample.target, sample.frames[10 * 4096 :])
        self.assertNotEqual(sample.target_ids, sample.frame_ids)


class VerificationV2Tests(B3TestCase):
    def _base(self, name: str) -> Path:
        output = self.root / f"v2-base-{name}"
        write_evidence(
            self.pools,
            self.train_samples,
            self.dev_samples,
            output_dir=output,
            config_path=CONFIG_PATH,
            raw_root=self.raw,
        )
        return output

    def _copy(self, base: Path, name: str) -> Path:
        destination = self.root / f"v2-copy-{name}"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(base, destination)
        return destination

    def _verify_rejected(self, output: Path, field: str | None = None):
        with self.assertRaises((MovingMNISTError, RecordError)) as caught:
            verify_evidence_with_pools(
                self.pools,
                output_dir=output,
                config_path=CONFIG_PATH,
            )
        if field is not None:
            self.assertEqual(caught.exception.field, field)
        return caught.exception

    def test_unmodified_and_row_reordered_evidence_pass(self) -> None:
        base = self._base("order")
        result = verify_evidence_with_pools(
            self.pools,
            output_dir=base,
            config_path=CONFIG_PATH,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["verification_version"], "B3-v2")
        reordered = self._copy(base, "reordered")
        rows = read_split_manifest(CONFIG_PATH, reordered)
        rows.reverse()
        _rewrite_split_rows(reordered, rows)
        result = verify_evidence_with_pools(
            self.pools,
            output_dir=reordered,
            config_path=CONFIG_PATH,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["rows"], 16)

    def test_nine_field_and_outer_split_mutations_are_rejected(self) -> None:
        base = self._base("nine")

        def generator_seed(rows):
            rows[0]["generator_seed"] += 1

        def digit_label(rows):
            rows[0]["parameters"]["digit_labels"][0] = (
                rows[0]["parameters"]["digit_labels"][0] + 1
            ) % 10

        def trajectory_key(rows):
            rows[0]["parameters"]["trajectory_key"][0][0][0] += 1

        def generator_version(rows):
            rows[0]["generator_version"] = "B3-v1-mutated"

        def velocity(rows):
            rows[0]["parameters"]["trajectory"][0][
                "velocity_quarter_units_per_frame"
            ][0] += 1

        def source_split(rows):
            row = rows[0]["parameters"]["source_images"][0]
            row["split"] = "dev" if row["split"] == "train" else "train"

        def parameters_origin(rows):
            rows[0]["parameters"]["origin"] += 1

        def trajectory_owner(rows):
            owner = rows[0]["parameters"]["trajectory_owner"]
            rows[0]["parameters"]["trajectory_owner"] = (
                "dev" if owner == "train" else "train"
            )

        cases = (
            ("generator_seed", generator_seed, "generator_seed"),
            ("digit_label", digit_label, "parameters.digit_labels[0]"),
            ("trajectory_key", trajectory_key, "parameters.trajectory_key[0][0][0]"),
            ("generator_version", generator_version, "generator_version"),
            (
                "velocity",
                velocity,
                "parameters.trajectory[0].velocity_quarter_units_per_frame[0]",
            ),
            ("source_split", source_split, "parameters.source_images[0].split"),
            ("parameters_origin", parameters_origin, "parameters.origin"),
            (
                "trajectory_owner",
                trajectory_owner,
                "parameters.trajectory_owner",
            ),
        )
        for name, mutate, expected_field in cases:
            with self.subTest(case=name):
                destination = self._copy(base, f"nine-{name}")
                rows = read_split_manifest(CONFIG_PATH, destination)
                mutate(rows)
                _rewrite_split_rows(destination, rows)
                self._verify_rejected(destination, expected_field)

        # Ninth v1-accepted error: swap every outer split label and both
        # sequence files while leaving all other fields unchanged.
        with self.subTest(case="swap_outer_and_sequences"):
            destination = self._copy(base, "nine-swap")
            rows = read_split_manifest(CONFIG_PATH, destination)
            for row in rows:
                row["split"] = "dev" if row["split"] == "train" else "train"
            _rewrite_split_rows(destination, rows)
            train_path = destination / "sequences" / "train_sequences.npy"
            dev_path = destination / "sequences" / "dev_sequences.npy"
            train_bytes = train_path.read_bytes()
            dev_bytes = dev_path.read_bytes()
            train_path.write_bytes(dev_bytes)
            dev_path.write_bytes(train_bytes)
            self._verify_rejected(destination)

    def test_index_uniqueness_completeness_and_strict_integer_are_enforced(self) -> None:
        base = self._base("indices")
        cases = (
            ("duplicate", "duplicate"),
            ("gap", "gap"),
            ("bool", "bool"),
            ("missing", "missing"),
            ("string", "string"),
        )
        for name, kind in cases:
            with self.subTest(case=name):
                destination = self._copy(base, f"index-{name}")
                rows = read_split_manifest(CONFIG_PATH, destination)
                if kind == "duplicate":
                    rows[0]["parameters"]["sample_index"] = rows[1][
                        "parameters"
                    ]["sample_index"]
                elif kind == "gap":
                    rows[0]["parameters"]["sample_index"] = 8
                elif kind == "bool":
                    rows[0]["parameters"]["sample_index"] = True
                elif kind == "missing":
                    del rows[0]["parameters"]["sample_index"]
                else:
                    rows[0]["parameters"]["sample_index"] = "0"
                _rewrite_split_rows(destination, rows)
                self._verify_rejected(destination, "parameters.sample_index")

    def test_additional_defined_fields_and_pixel_ownership_are_rejected(self) -> None:
        base = self._base("additional")
        other_digest = self.dev_rows[0]["parameters"]["source_images"][0][
            "digest_sha256"
        ]

        def inner_split(rows):
            row = rows[0]
            row["parameters"]["split"] = (
                "dev" if row["parameters"]["split"] == "train" else "train"
            )

        def source_pool_split(rows):
            row = rows[0]["parameters"]["source_pool"]
            row["split"] = "dev" if row["split"] == "train" else "train"

        def inner_generator_version(rows):
            rows[0]["parameters"]["generator_version"] = "B3-v1-mutated"

        def inner_generator_seed(rows):
            rows[0]["parameters"]["generator_seed"] += 1

        def preprocessing_version(rows):
            rows[0]["parameters"]["preprocessing_version"] = "mutated"

        def digest_ownership(rows):
            rows[0]["parameters"]["source_images"][0]["digest_sha256"] = other_digest

        def source_index(rows):
            rows[0]["parameters"]["source_images"][0]["canonical_index"] += 1

        def combo_owner(rows):
            owner = rows[0]["parameters"]["digit_combo_owner"]
            rows[0]["parameters"]["digit_combo_owner"] = (
                "dev" if owner == "train" else "train"
            )

        def candidate_seed(rows):
            rows[0]["parameters"]["candidate_seed"] += 1

        def sample_seed(rows):
            rows[0]["parameters"]["sample_seed"] += 1

        def trajectory_start(rows):
            rows[0]["parameters"]["trajectory"][0][
                "start_origin_quarter_units"
            ][0] += 1

        cases = (
            ("inner_split", inner_split, "parameters.split"),
            ("source_pool_split", source_pool_split, "parameters.source_pool.split"),
            (
                "inner_generator_version",
                inner_generator_version,
                "parameters.generator_version",
            ),
            (
                "inner_generator_seed",
                inner_generator_seed,
                "parameters.generator_seed",
            ),
            (
                "preprocessing_version",
                preprocessing_version,
                "parameters.preprocessing_version",
            ),
            (
                "digest_ownership",
                digest_ownership,
                "parameters.source_images[0].digest_sha256",
            ),
            (
                "source_index",
                source_index,
                "parameters.source_images[0].canonical_index",
            ),
            ("combo_owner", combo_owner, "parameters.digit_combo_owner"),
            ("candidate_seed", candidate_seed, "parameters.candidate_seed"),
            ("sample_seed", sample_seed, "parameters.sample_seed"),
            (
                "trajectory_start",
                trajectory_start,
                "parameters.trajectory[0].start_origin_quarter_units[0]",
            ),
        )
        for name, mutate, expected_field in cases:
            with self.subTest(case=name):
                destination = self._copy(base, f"additional-{name}")
                rows = read_split_manifest(CONFIG_PATH, destination)
                mutate(rows)
                _rewrite_split_rows(destination, rows)
                self._verify_rejected(destination, expected_field)


class FailurePathTests(B3TestCase):
    def test_corrupt_idx_files_and_official_md5_conflict(self) -> None:
        with tempfile.TemporaryDirectory(prefix="b3-corrupt-") as temporary:
            root = Path(temporary)
            images = _fixture_data()[0]
            labels = bytearray(_fixture_data()[1])
            good_payload = b"".join(images[:2])
            image_path = root / "images.gz"
            _write_idx_gz(
                image_path,
                magic=2051,
                count=2,
                rows=28,
                columns=28,
                payload=good_payload,
            )
            images_obj = load_idx_images(image_path, expected_count=2)
            self.assertEqual(images_obj.count, 2)

            wrong_magic = root / "wrong-magic.gz"
            _write_idx_gz(
                wrong_magic,
                magic=2050,
                count=2,
                rows=28,
                columns=28,
                payload=good_payload,
            )
            with self.assertRaises(MnistIOError) as caught:
                load_idx_images(wrong_magic, expected_count=2)
            self.assertEqual(caught.exception.field, "idx_header")

            wrong_dims = root / "wrong-dims.gz"
            _write_idx_gz(
                wrong_dims,
                magic=2051,
                count=2,
                rows=27,
                columns=28,
                payload=good_payload,
            )
            with self.assertRaises(MnistIOError) as caught:
                load_idx_images(wrong_dims, expected_count=2)
            self.assertEqual(caught.exception.field, "idx_header")

            wrong_count = root / "wrong-count.gz"
            _write_idx_gz(
                wrong_count,
                magic=2051,
                count=3,
                rows=28,
                columns=28,
                payload=good_payload,
            )
            with self.assertRaises(MnistIOError) as caught:
                load_idx_images(wrong_count, expected_count=3)
            self.assertEqual(caught.exception.field, "idx_payload")

            label_path = root / "labels.gz"
            _write_idx_gz(
                label_path,
                magic=2049,
                count=2,
                payload=bytes(labels[:2]),
            )
            labels_obj = load_idx_labels(label_path, expected_count=2)
            self.assertEqual(labels_obj.count, 2)
            with self.assertRaises(MnistIOError) as caught:
                load_idx_labels(label_path, expected_count=3)
            self.assertEqual(caught.exception.field, "idx_header")
            bad_label_path = root / "bad-label.gz"
            _write_idx_gz(
                bad_label_path,
                magic=2049,
                count=2,
                payload=bytes([0, 10]),
            )
            with self.assertRaises(MnistIOError) as caught:
                load_idx_labels(bad_label_path, expected_count=2)
            self.assertEqual(caught.exception.field, "label")
            corrupt = root / "corrupt.gz"
            corrupt.write_bytes(b"not a gzip IDX file")
            with self.assertRaises(MnistIOError):
                load_idx_images(corrupt, expected_count=2)
            with self.assertRaises(MnistIOError):
                load_mnist_train(image_path, label_path, expected_count=3)

        # The fixture raw root is not the official MD5; the raw loader must reject
        # it without modifying the existing files.
        before = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (self.raw / "mnist").glob("*")
        }
        with self.assertRaises(MovingMNISTError) as caught:
            b3.load_source_pools(self.raw)
        self.assertEqual(caught.exception.field, "md5")
        after = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (self.raw / "mnist").glob("*")
        }
        self.assertEqual(before, after)

    def test_default_no_network_and_sealed_author_access(self) -> None:
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("network must not be used"),
        ):
            sample = generate_sample(self.pools, "train", 0)
            self.assertEqual(sample.frames, self.train_samples[0].frames)
            with self.assertRaises(MovingMNISTError) as caught:
                read_author_test_sequences()
            self.assertEqual(caught.exception.field, "sealed")
            manifest = raw_manifest(self.raw)
            author = next(
                item
                for item in manifest["artifacts"]
                if item["key"] == "moving_mnist_author_test"
            )
            self.assertEqual(author["status"], "length_mismatch")
            self.assertFalse(author["sealed"])
            self.assertEqual(author["bytes"], len(b"not a real Moving MNIST test file"))
            self.assertFalse(author["decode_allowed_before_e4"])
        with self.assertRaises(MovingMNISTError) as caught:
            read_author_test_sequences()
        self.assertEqual(caught.exception.field, "sealed")

    def test_author_test_axis_fixture_adapter_and_bounds(self) -> None:
        frame_first: list[list[list[list[int]]]] = []
        for frame_index in range(20):
            samples = []
            for sample_index in range(2):
                image = [
                    [
                        (frame_index + sample_index + row + column) % 256
                        for column in range(64)
                    ]
                    for row in range(64)
                ]
                samples.append(image)
            frame_first.append(samples)
        sequences = adapt_author_test_fixture(frame_first)
        self.assertEqual(len(sequences), 2)
        self.assertEqual(len(sequences[0]), 20 * 64 * 64)
        self.assertEqual(sequences[0][0], 0.0)
        self.assertAlmostEqual(sequences[0][1], 1.0 / 255.0)
        with self.assertRaises(MnistIOError):
            adapt_author_test_fixture(frame_first[:19])

    def test_download_existing_reuse_and_conflict_never_overwrite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="b3-download-") as temporary:
            path = Path(temporary) / "existing.bin"
            path.write_bytes(b"existing payload")
            digest = hashlib.md5(b"existing payload").hexdigest()
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=AssertionError("existing file must be reused"),
            ):
                result = mnist_io.download_url(
                    "https://example.invalid/data",
                    path,
                    expected_md5=digest,
                )
            self.assertTrue(result["reused"])
            self.assertEqual(path.read_bytes(), b"existing payload")
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/data",
                    path,
                    expected_md5="0" * 32,
                )
            self.assertEqual(caught.exception.field, "md5")
            self.assertEqual(path.read_bytes(), b"existing payload")

    def test_trajectory_and_pixel_bounds_reject_out_of_canvas(self) -> None:
        self.assertMovingMNISTError(
            "bounds",
            b3._trajectory_from_candidate,
            x0_units=0,
            y0_units=0,
            vx_units=6,
            vy_units=0,
        )
        self.assertMovingMNISTError(
            "bounds",
            b3._trajectory_from_candidate,
            x0_units=20,
            y0_units=20,
            vx_units=0,
            vy_units=6,
        )
        with tempfile.TemporaryDirectory(prefix="b3-author-bounds-") as temporary:
            image_path = Path(temporary) / "image.png"
            with self.assertRaises(MnistIOError):
                mnist_io.write_png_gray(
                    image_path,
                    b"\x00",
                    width=2,
                    height=2,
                )


class SealV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory(prefix="b3-seal-")
        self.addCleanup(self._temporary.cleanup)
        self.root = Path(self._temporary.name)
        self.author_path = self.root / "mnist_test_seq.npy"
        self.manifest_path = self.root / "raw_manifest.json"

    def _author(self, manifest: dict) -> dict:
        return next(
            item
            for item in manifest["artifacts"]
            if item["key"] == "moving_mnist_author_test"
        )

    def _patch_mnist_downloads(self):
        real_download = b3.mnist_io.download_url

        def fake_download(url, destination, **_kwargs):
            if "/mnist/" in url:
                return {
                    "path": str(destination),
                    "reused": True,
                    "bytes": 0,
                    "md5": None,
                    "sha256": None,
                }
            return real_download(url, destination, **_kwargs)

        return mock.patch(
            "temporal_review.mnist_io.download_url",
            side_effect=fake_download,
        )

    def test_manifest_tracks_placeholder_completion_rewrite_and_conflict(self) -> None:
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        author = self._author(manifest)
        self.assertEqual(author["status"], "not_acquired")
        self.assertIsNone(author["sha256"])
        self.assertFalse(author["sealed"])
        self.assertEqual(manifest["history"], [])

        self.author_path.write_bytes(b"")
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        author = self._author(manifest)
        self.assertEqual(author["status"], "empty")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["bytes"], 0)

        self.author_path.write_bytes(b"a")
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        author = self._author(manifest)
        self.assertEqual(author["status"], "length_mismatch")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["bytes"], 1)
        first_hash = author["sha256"]
        self.assertEqual(first_hash, hashlib.sha256(b"a").hexdigest())
        self.assertGreaterEqual(len(manifest["history"]), 1)

        self.author_path.write_bytes(b"b")
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        author = self._author(manifest)
        self.assertEqual(author["status"], "length_mismatch")
        self.assertNotEqual(author["sha256"], first_hash)
        self.assertEqual(author["sha256"], hashlib.sha256(b"b").hexdigest())

        self.author_path.write_bytes(b"abcd")
        manifest = b3.refresh_raw_manifest(
            self.root,
            author_expected_bytes=4,
            verified_author_sha256=hashlib.sha256(b"abcd").hexdigest(),
        )
        author = self._author(manifest)
        self.assertEqual(author["status"], "sealed_author_test_not_decoded")
        self.assertTrue(author["sealed"])
        self.assertEqual(author["bytes"], 4)
        self.assertEqual(author["sha256"], hashlib.sha256(b"abcd").hexdigest())
        self.assertEqual(author["sha256_origin"], "locally_computed_first_digest")
        self.assertFalse(author["sha256_externally_verified"])
        self.assertGreaterEqual(len(manifest["history"]), 4)
        before = self.manifest_path.read_bytes()

        # Same length, different content: never replace a sealed baseline.
        self.author_path.write_bytes(b"wxyz")
        with self.assertRaises(MovingMNISTError) as caught:
            b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        self.assertEqual(caught.exception.field, "sealed_conflict")
        self.assertEqual(self.manifest_path.read_bytes(), before)
        self.assertEqual(self.author_path.read_bytes(), b"wxyz")

    def test_v1_one_byte_false_seal_is_not_trusted_as_baseline(self) -> None:
        self.author_path.write_bytes(b"a")
        sha = hashlib.sha256(b"a").hexdigest()
        v1_manifest = {
            "schema": "B3-v1-raw-manifest",
            "generated_utc": "2026-01-01T00:00:00+00:00",
            "artifacts": [
                {
                    "key": "moving_mnist_author_test",
                    "status": "sealed_author_test_not_decoded",
                    "bytes": 1,
                    "sha256": sha,
                }
            ],
        }
        self.manifest_path.write_text(
            json.dumps(v1_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        author = self._author(manifest)
        self.assertNotEqual(author["status"], "sealed_author_test_not_decoded")
        self.assertEqual(author["status"], "length_mismatch")
        self.assertEqual(author["sha256"], sha)
        self.assertFalse(author["sealed"])
        self.assertEqual(manifest["schema"], b3.RAW_MANIFEST_SCHEMA)
        self.assertEqual(len(manifest["history"]), 1)
        self.assertEqual(
            manifest["history"][0]["schema"],
            "B3-v1-raw-manifest",
        )

    def test_download_complete_truncated_partial_and_reuse(self) -> None:
        payload = b"0123456789"
        digest = hashlib.sha256(payload).hexdigest()
        complete = self.root / "complete.bin"
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                payload,
                status=200,
                headers={"Content-Length": str(len(payload))},
            ),
        ):
            result = mnist_io.download_url(
                "https://example.invalid/complete",
                complete,
                expected_bytes=len(payload),
                expected_sha256=digest,
            )
        self.assertEqual(complete.read_bytes(), payload)
        self.assertFalse(result["reused"])
        self.assertTrue(result["complete_length_verified"])
        self.assertFalse(complete.with_name(complete.name + ".part").exists())

        truncated = self.root / "truncated.bin"
        truncated_part = truncated.with_name(truncated.name + ".part")
        truncated_part.write_bytes(b"OLD")
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                payload[:5],
                status=200,
                headers={"Content-Length": str(len(payload))},
            ),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/truncated",
                    truncated,
                    expected_bytes=len(payload),
                    expected_sha256=digest,
                )
        self.assertEqual(caught.exception.field, "download")
        self.assertFalse(truncated.exists())
        self.assertEqual(truncated_part.read_bytes(), b"OLD")

        partial = self.root / "partial.bin"
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                payload[:5],
                status=206,
                headers={
                    "Content-Range": "bytes 0-4/10",
                    "Content-Length": "5",
                },
            ),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/partial",
                    partial,
                    expected_bytes=10,
                )
        self.assertFalse(partial.exists())

        reused = self.root / "reused.bin"
        reused.write_bytes(payload)
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("complete file must be reused"),
        ):
            result = mnist_io.download_url(
                "https://example.invalid/reused",
                reused,
                expected_bytes=len(payload),
                expected_sha256=digest,
            )
        self.assertTrue(result["reused"])
        self.assertEqual(reused.read_bytes(), payload)

        placeholder = self.root / "placeholder.bin"
        placeholder.write_bytes(b"x")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("unknown final file must not be overwritten"),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/placeholder",
                    placeholder,
                    expected_bytes=10,
                )
        self.assertEqual(caught.exception.field, "unverified")
        self.assertEqual(placeholder.read_bytes(), b"x")
        trusted_placeholder = self.root / "trusted-placeholder.bin"
        trusted_placeholder.write_bytes(b"x")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("trusted placeholder must not be overwritten"),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/trusted-placeholder",
                    trusted_placeholder,
                    expected_bytes=10,
                    expected_sha256=digest,
                )
        self.assertEqual(caught.exception.field, "bytes")
        self.assertEqual(trusted_placeholder.read_bytes(), b"x")

    def test_invalid_resume_and_valid_resume(self) -> None:
        payload = b"0123456789"
        digest = hashlib.sha256(payload).hexdigest()
        invalid = self.root / "invalid-resume.bin"
        part = invalid.with_name(invalid.name + ".part")
        part.write_bytes(payload[:4])
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                payload[2:],
                status=206,
                headers={
                    "Content-Range": "bytes 2-9/10",
                    "Content-Length": "8",
                },
            ),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/invalid",
                    invalid,
                    expected_bytes=10,
                    expected_sha256=digest,
                )
        self.assertEqual(caught.exception.field, "resume")
        self.assertFalse(invalid.exists())
        self.assertEqual(part.read_bytes(), payload[:4])

        oversized = self.root / "oversized.bin"
        oversized_part = oversized.with_name(oversized.name + ".part")
        oversized_part.write_bytes(payload + b"x")
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("oversized partial must not be resumed"),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/oversized",
                    oversized,
                    expected_bytes=10,
                    expected_sha256=digest,
                )
        self.assertEqual(caught.exception.field, "resume")
        self.assertFalse(oversized.exists())

        conflict = self.root / "total-conflict.bin"
        conflict_part = conflict.with_name(conflict.name + ".part")
        conflict_part.write_bytes(payload[:4])
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                b"45678",
                status=206,
                headers={
                    "Content-Range": "bytes 4-8/9",
                    "Content-Length": "5",
                },
            ),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/conflict",
                    conflict,
                    expected_bytes=10,
                    expected_sha256=digest,
                )
        self.assertEqual(caught.exception.field, "remote_bytes")
        self.assertFalse(conflict.exists())

        valid = self.root / "valid-resume.bin"
        valid_part = valid.with_name(valid.name + ".part")
        valid_part.write_bytes(payload[:4])
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                payload[4:],
                status=206,
                headers={
                    "Content-Range": "bytes 4-9/10",
                    "Content-Length": "6",
                },
            ),
        ):
            result = mnist_io.download_url(
                "https://example.invalid/resume",
                valid,
                expected_bytes=10,
                expected_sha256=digest,
            )
        self.assertEqual(valid.read_bytes(), payload)
        self.assertFalse(valid_part.exists())
        self.assertEqual(result["resumed_from"], 4)
        self.assertEqual(result["response_status"], 206)

    def test_fetch_measures_changed_author_and_completes_without_old_manifest(self) -> None:
        self.author_path.write_bytes(b"a")
        baseline = b3.refresh_raw_manifest(self.root, author_expected_bytes=4)
        self.assertEqual(self._author(baseline)["sha256"], hashlib.sha256(b"a").hexdigest())
        self.author_path.write_bytes(b"b")
        with self._patch_mnist_downloads():
            manifest = b3.fetch_mnist(
                self.root,
                include_author_test=False,
                author_expected_bytes=4,
            )
        author = self._author(manifest)
        self.assertEqual(author["status"], "length_mismatch")
        self.assertEqual(author["sha256"], hashlib.sha256(b"b").hexdigest())
        self.assertEqual(manifest["schema"], b3.RAW_MANIFEST_SCHEMA)
        self.assertGreaterEqual(len(manifest["history"]), 1)

        self.author_path.unlink()
        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                b"abcd",
                status=200,
                headers={"Content-Length": "4"},
            ),
        ):
            manifest = b3.fetch_mnist(
                self.root,
                include_author_test=True,
                author_expected_bytes=4,
            )
        author = self._author(manifest)
        self.assertEqual(author["status"], "sealed_author_test_not_decoded")
        self.assertTrue(author["sealed"])
        self.assertEqual(author["sha256"], hashlib.sha256(b"abcd").hexdigest())
        self.assertEqual(author["seal_method"], "verified_complete_transfer")

        before = self.manifest_path.read_bytes()
        self.author_path.write_bytes(b"wxyz")
        with self._patch_mnist_downloads():
            with self.assertRaises(MovingMNISTError) as caught:
                b3.fetch_mnist(
                    self.root,
                    include_author_test=False,
                    author_expected_bytes=4,
                )
        self.assertEqual(caught.exception.field, "sealed_conflict")
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_fetch_refuses_one_byte_author_and_records_failure(self) -> None:
        self.author_path.write_bytes(b"x")
        with self._patch_mnist_downloads():
            with self.assertRaises(MovingMNISTError) as caught:
                b3.fetch_mnist(
                    self.root,
                    include_author_test=True,
                    author_expected_bytes=4,
                )
        self.assertEqual(caught.exception.field, "download")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        author = self._author(manifest)
        self.assertEqual(author["status"], "length_mismatch")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["bytes"], 1)
        self.assertIn("download_error", author)
        self.assertTrue((self.root / "fetch_errors.log").is_file())

    def test_first_seal_old_part_206_fails_then_200_retry_seals_correct(self) -> None:
        part = self.author_path.with_name(self.author_path.name + ".part")
        part.write_bytes(b"WXYZ")
        requests = []

        def respond_206(request, timeout=None):
            requests.append(request)
            return _FakeResponse(
                b"efgh",
                status=206,
                headers={"Content-Range": "bytes 4-7/8"},
            )

        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            side_effect=respond_206,
        ):
            with self.assertRaises(MovingMNISTError) as caught:
                b3.fetch_mnist(
                    self.root,
                    include_author_test=True,
                    author_expected_bytes=8,
                )
        self.assertEqual(caught.exception.field, "download")
        self.assertFalse(self.author_path.exists())
        self.assertEqual(part.read_bytes(), b"WXYZ")
        for request in requests:
            self.assertFalse(
                any(key.lower() == "range" for key in request.headers),
                "first no-digest download must not send a Range request",
            )
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        author = self._author(manifest)
        self.assertEqual(author["status"], "not_acquired")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["partial"]["bytes"], 4)

        def respond_200(request, timeout=None):
            requests.append(request)
            return _FakeResponse(
                b"abcdefgh",
                status=200,
                headers={"Content-Length": "8"},
            )

        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            side_effect=respond_200,
        ):
            manifest = b3.fetch_mnist(
                self.root,
                include_author_test=True,
                author_expected_bytes=8,
            )
        author = self._author(manifest)
        self.assertEqual(author["status"], "sealed_author_test_not_decoded")
        self.assertTrue(author["sealed"])
        self.assertEqual(author["sha256"], hashlib.sha256(b"abcdefgh").hexdigest())
        self.assertEqual(author["seal_method"], "verified_complete_transfer")
        self.assertEqual(self.author_path.read_bytes(), b"abcdefgh")
        self.assertFalse(part.exists())
        for request in requests:
            self.assertFalse(
                any(key.lower() == "range" for key in request.headers)
            )

    def test_first_seal_full_unknown_part_is_not_promoted_without_remote(self) -> None:
        part = self.author_path.with_name(self.author_path.name + ".part")
        part.write_bytes(b"WXYZ1234")
        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            side_effect=OSError("offline"),
        ) as mocked:
            with self.assertRaises(MovingMNISTError):
                b3.fetch_mnist(
                    self.root,
                    include_author_test=True,
                    author_expected_bytes=8,
                )
        self.assertTrue(mocked.called)
        self.assertFalse(self.author_path.exists())
        self.assertEqual(part.read_bytes(), b"WXYZ1234")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        author = self._author(manifest)
        self.assertFalse(author["sealed"])
        self.assertEqual(author["status"], "not_acquired")

        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                b"abcdefgh",
                status=200,
                headers={"Content-Length": "8"},
            ),
        ):
            manifest = b3.fetch_mnist(
                self.root,
                include_author_test=True,
                author_expected_bytes=8,
            )
        self.assertEqual(
            self._author(manifest)["status"],
            "sealed_author_test_not_decoded",
        )
        self.assertEqual(self.author_path.read_bytes(), b"abcdefgh")
        self.assertFalse(part.exists())

    def test_first_seal_no_digest_206_body_length_mismatch_is_rejected(self) -> None:
        part = self.author_path.with_name(self.author_path.name + ".part")
        part.write_bytes(b"abcd")
        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                b"efgh",
                status=206,
                headers={"Content-Range": "bytes 4-5/8"},
            ),
        ):
            with self.assertRaises(MovingMNISTError):
                b3.fetch_mnist(
                    self.root,
                    include_author_test=True,
                    author_expected_bytes=8,
                )
        self.assertFalse(self.author_path.exists())
        self.assertEqual(part.read_bytes(), b"abcd")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(self._author(manifest)["sealed"])

    def test_trusted_digest_206_body_must_match_span_without_content_length(self) -> None:
        destination = self.root / "trusted-body.bin"
        part = destination.with_name(destination.name + ".part")
        part.write_bytes(b"abcd")
        with mock.patch(
            "urllib.request.urlopen",
            return_value=_FakeResponse(
                b"efgh",
                status=206,
                headers={"Content-Range": "bytes 4-5/8"},
            ),
        ):
            with self.assertRaises(MnistIOError) as caught:
                mnist_io.download_url(
                    "https://example.invalid/trusted-body",
                    destination,
                    expected_sha256=hashlib.sha256(b"abcdefgh").hexdigest(),
                    expected_bytes=8,
                )
        self.assertEqual(caught.exception.field, "download")
        self.assertFalse(destination.exists())
        self.assertEqual(part.read_bytes(), b"abcd")

    def test_no_digest_existing_complete_final_is_not_sealed_or_overwritten(self) -> None:
        self.author_path.write_bytes(b"abcdefgh")
        manifest = b3.refresh_raw_manifest(self.root, author_expected_bytes=8)
        author = self._author(manifest)
        self.assertEqual(author["status"], "complete_unverified")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["sha256_origin"], "locally_computed_unverified")
        self.assertIsNone(author["seal_method"])
        before = self.manifest_path.read_bytes()
        with self._patch_mnist_downloads(), mock.patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("unknown final must not be downloaded or overwritten"),
        ):
            with self.assertRaises(MovingMNISTError) as caught:
                b3.fetch_mnist(
                    self.root,
                    include_author_test=True,
                    author_expected_bytes=8,
                )
        self.assertEqual(caught.exception.field, "download")
        self.assertEqual(self.author_path.read_bytes(), b"abcdefgh")
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        author = self._author(manifest)
        self.assertEqual(author["status"], "complete_unverified")
        self.assertFalse(author["sealed"])
        self.assertEqual(author["sha256_origin"], "locally_computed_unverified")
        self.assertIsNone(author["seal_method"])
        self.assertNotEqual(self.manifest_path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
