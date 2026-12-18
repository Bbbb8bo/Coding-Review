#!/usr/bin/env python3
"""B6 offline split and coverage audit for Moving MNIST and KTH engineering evidence.

The audit is deliberately independent of the checked-in split reports.  It
recomputes the expected sample sets from the specified sample-index range,
the reconstructed MNIST source pools, or the official KTH segment table, then
checks the recorded rows against the original arrays and raw inputs.  The two
accepted upstream verify commands are run as explicit subprocesses and their
exit codes/outputs are retained; their numeric summaries are not used as audit
inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

EXPECTED_SPLIT_SHA256 = {
    "moving_mnist": "8e83f3135d8b8cf95fcba15a0b961b38e8bb05226ef1804334cae136c10c4977",
    "kth": "a2227ff4088afe9c35248c5b4a5f98b0d49bd76ea2663960d9b61a74f6923b46",
}
OFFICIAL_SUBJECTS = {
    "train": ("11", "12", "13", "14", "15", "16", "17", "18"),
    "dev": ("19", "20", "21", "23", "24", "25", "01", "04"),
    "test": ("22", "02", "03", "05", "06", "07", "08", "09", "10"),
}
OFFICIAL_PEOPLE = tuple(sorted(set(OFFICIAL_SUBJECTS["train"] + OFFICIAL_SUBJECTS["dev"] + OFFICIAL_SUBJECTS["test"])))
OFFICIAL_PERSON_TO_SPLIT = {
    person: split for split, people in OFFICIAL_SUBJECTS.items() for person in people
}
KTH_ACTIONS = ("walking", "jogging", "running", "boxing", "handwaving", "handclapping")
KTH_SCENARIOS = ("d1", "d2", "d3", "d4")
KTH_SELECTED_KEYS = (
    "person11_boxing_d1",
    "person12_boxing_d1",
    "person19_boxing_d1",
    "person20_boxing_d1",
)
KTH_SELECTED_PEOPLE = ("11", "12", "19", "20")
B3_DATASET = "moving_mnist_local_protocol"
B3_PROTOCOL = "B3-v1-local-mnist-train-protocol"
B3_GENERATOR_VERSION = "B3-v1"
B3_PREPROCESSING_VERSION = "B3-v1-moving-mnist-local-float32"
B3_SOURCE_POOL_PROTOCOL = "B3-v1-source-pool"
KTH_DATASET = "kth_actions_derived_v1"
KTH_PROTOCOL = "KTH-engineering-v1"
KTH_PREPROCESSING_VERSION = "KTH-v1-gray-area-64x48-pad8"
KTH_ORIGIN_OFFSET = 9
WINDOW_FRAMES = 20
FRAME_PIXELS = 64 * 64
EXPECTED_MNIST_RAW_COUNT = 60000
EXPECTED_MNIST_TRAIN_POOL = 47775
EXPECTED_MNIST_DEV_POOL = 12225
EXPECTED_MOVING_SAMPLES = 8
EXPECTED_MOVING_FRAMES = EXPECTED_MOVING_SAMPLES * WINDOW_FRAMES
EXPECTED_KTH_TRAIN_WINDOWS = 42
EXPECTED_KTH_DEV_WINDOWS = 33
EXPECTED_KTH_WINDOWS = EXPECTED_KTH_TRAIN_WINDOWS + EXPECTED_KTH_DEV_WINDOWS
EXPECTED_KTH_SEGMENTS = 16
EXPECTED_KTH_FRAMES = EXPECTED_KTH_WINDOWS * WINDOW_FRAMES
AUTHOR_TEST_EXPECTED_BYTES = 819200096


class AuditFailure(Exception):
    """Structured audit failure with explicit expected/actual values."""

    def __init__(
        self,
        dataset: str,
        check: str,
        field: str,
        expected: Any,
        actual: Any,
        message: str,
        *,
        file: str | os.PathLike[str] | None = None,
        line: int | None = None,
        reason: str | None = None,
        exception_type: str | None = None,
    ) -> None:
        self.dataset = dataset
        self.check = check
        self.field = field
        self.expected = expected
        self.actual = actual
        self.message = message
        self.file = str(file) if file is not None else None
        self.line = line
        self.reason = reason if reason is not None else message
        self.exception_type = exception_type or type(self).__name__
        super().__init__(
            f"{dataset}: {check} field {field}: {message} "
            f"(expected={expected!r}, actual={actual!r})"
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "check": self.check,
            "field": self.field,
            "expected": self.expected,
            "actual": self.actual,
            "message": self.message,
            "file": self.file,
            "line": self.line,
            "reason": self.reason,
            "exception_type": self.exception_type,
        }


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def md5_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_size(path: str | os.PathLike[str]) -> int:
    return Path(path).stat().st_size


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_float32(values: Iterable[float] | array) -> str:
    if isinstance(values, array) and values.typecode == "f":
        work = values
    else:
        work = array("f", values)
    if sys.byteorder == "little":
        return hashlib.sha256(work.tobytes()).hexdigest()
    copied = array("f", work)
    copied.byteswap()
    return hashlib.sha256(copied.tobytes()).hexdigest()


def pixel_hashes(values: array) -> dict[str, str]:
    if len(values) != WINDOW_FRAMES * FRAME_PIXELS:
        raise AuditFailure(
            "common",
            "array",
            "frames",
            f"{WINDOW_FRAMES * FRAME_PIXELS} values",
            len(values),
            "sample array must contain 20 x 1 x 64 x 64 float32 values",
        )
    return {
        "source_sha256": sha256_float32(values),
        "protected_tail_sha256": sha256_float32(
            values[(10 - 2) * FRAME_PIXELS : 10 * FRAME_PIXELS]
        ),
        "target_sha256": sha256_float32(values[10 * FRAME_PIXELS :]),
    }


def read_json(
    path: str | os.PathLike[str],
    *,
    dataset: str = "input",
    field: str = "json",
) -> Any:
    actual_path = Path(path)
    try:
        text = actual_path.read_text(encoding="utf-8")
    except OSError as error:
        raise AuditFailure(
            dataset,
            "read",
            field,
            "readable UTF-8 JSON file",
            f"{type(error).__name__}: {error}",
            f"could not read {field}",
            file=actual_path,
            reason=f"{type(error).__name__}: {error.strerror or error}",
            exception_type=type(error).__name__,
        ) from None
    except UnicodeDecodeError as error:
        raise AuditFailure(
            dataset,
            "read",
            field,
            "UTF-8 JSON",
            f"{type(error).__name__}: {error}",
            f"{field} is not valid UTF-8",
            file=actual_path,
            reason=f"UnicodeDecodeError: {error}",
            exception_type=type(error).__name__,
        ) from None
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise AuditFailure(
            dataset,
            "read",
            field,
            "valid JSON",
            f"line {error.lineno}, column {error.colno}",
            f"malformed JSON in {field}: {error.msg}",
            file=actual_path,
            line=error.lineno,
            reason=f"JSONDecodeError: {error.msg}",
            exception_type=type(error).__name__,
        ) from None


def read_jsonl(
    path: str | os.PathLike[str],
    *,
    dataset: str = "input",
    field: str = "jsonl",
) -> tuple[list[dict[str, Any]], str, int]:
    actual_path = Path(path)
    try:
        raw = actual_path.read_bytes()
    except OSError as error:
        raise AuditFailure(
            dataset,
            "read",
            field,
            "readable UTF-8 JSONL file",
            f"{type(error).__name__}: {error}",
            f"could not read {field}",
            file=actual_path,
            reason=f"{type(error).__name__}: {error.strerror or error}",
            exception_type=type(error).__name__,
        ) from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise AuditFailure(
            dataset,
            "read",
            field,
            "UTF-8 JSONL",
            f"{type(error).__name__}: {error}",
            f"{field} is not valid UTF-8",
            file=actual_path,
            reason=f"UnicodeDecodeError: {error}",
            exception_type=type(error).__name__,
        ) from None
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise AuditFailure(
                dataset,
                "read",
                field,
                "valid JSONL",
                f"line {line_number}, column {error.colno}",
                f"malformed JSONL in {field}: {error.msg}",
                file=actual_path,
                line=line_number,
                reason=f"JSONDecodeError: {error.msg}",
                exception_type=type(error).__name__,
            ) from None
    return rows, hashlib.sha256(raw).hexdigest(), len(raw)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _strict_mismatch(expected: Any, actual: Any, path: str = "") -> tuple[str, Any, Any] | None:
    label = path or "<row>"
    if type(expected) is not type(actual):
        return label, type(expected).__name__, type(actual).__name__
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            return (
                label,
                sorted(set(expected) - set(actual)),
                sorted(set(actual) - set(expected)),
            )
        for key in sorted(expected, key=repr):
            child = f"{path}.{key}" if path else str(key)
            mismatch = _strict_mismatch(expected[key], actual[key], child)
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return label, len(expected), len(actual)
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatch = _strict_mismatch(left, right, f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
        return None
    if expected != actual:
        return label, expected, actual
    return None


def validate_unique_sample_ids(rows: Sequence[Mapping[str, Any]], dataset: str) -> None:
    seen: set[str] = set()
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise AuditFailure(
                dataset,
                "duplicate_id",
                "sample_id",
                "non-empty string",
                sample_id,
                "every row needs a unique non-empty sample_id",
            )
        if sample_id in seen:
            raise AuditFailure(
                dataset,
                "duplicate_id",
                "sample_id",
                "unique across rows",
                sample_id,
                "duplicate sample_id",
            )
        seen.add(sample_id)


def audit_expected_keys(
    rows: Sequence[Mapping[str, Any]],
    expected_keys: Iterable[Any],
    key_fn: Callable[[Mapping[str, Any]], Any],
    *,
    dataset: str,
    field: str = "expected_set",
) -> None:
    expected = set(expected_keys)
    actual_keys = [key_fn(row) for row in rows]
    if len(actual_keys) != len(set(actual_keys)):
        duplicate = next(key for key in actual_keys if actual_keys.count(key) > 1)
        raise AuditFailure(
            dataset,
            "expected_set",
            field,
            "unique expected keys",
            duplicate,
            "duplicate semantic/expected-set key",
        )
    actual = set(actual_keys)
    missing = sorted(expected - actual, key=repr)
    extra = sorted(actual - expected, key=repr)
    if missing or extra:
        raise AuditFailure(
            dataset,
            "expected_set",
            field,
            {"missing": missing[:8], "extra": extra[:8]},
            {"missing_count": len(missing), "extra_count": len(extra)},
            "observed sample set differs from the independently derived expected set",
        )


def validate_unique_ids_and_order(rows: Sequence[Mapping[str, Any]], dataset: str) -> None:
    validate_unique_sample_ids(rows, dataset)
    for row in rows:
        if row.get("split") not in ("train", "dev"):
            raise AuditFailure(
                dataset,
                "splits",
                "split",
                ["train", "dev"],
                row.get("split"),
                "only train and dev rows are allowed",
            )
        if not isinstance(row.get("dataset"), str) or not row["dataset"]:
            raise AuditFailure(
                dataset,
                "row",
                "dataset",
                "non-empty string",
                row.get("dataset"),
                "dataset field is required",
            )


def validate_window_row(
    row: Mapping[str, Any],
    frames: array,
    *,
    dataset: str,
    expected_dataset: str,
    expected_fps: float,
    expected_preprocessing: str,
    expected_subject_null: bool,
    expected_split: str,
    expected_splits: Sequence[str] = ("train", "dev"),
    check_kth_padding: bool = False,
) -> None:
    """Validate one A4 row and its actual 20-frame float32 sequence."""

    if row.get("dataset") != expected_dataset:
        raise AuditFailure(
            dataset,
            "row",
            "dataset",
            expected_dataset,
            row.get("dataset"),
            "dataset mismatch",
        )
    split = row.get("split")
    if split not in expected_splits:
        raise AuditFailure(
            dataset,
            "splits",
            "split",
            list(expected_splits),
            split,
            "split is not in the audited engineering splits",
        )
    if expected_split and split != expected_split:
        raise AuditFailure(
            dataset,
            "split",
            "split",
            expected_split,
            split,
            "outer split differs from the expected split",
        )
    for field in ("source_id", "group_id", "sample_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise AuditFailure(
                dataset,
                "row",
                field,
                "non-empty string",
                row.get(field),
                "required identifier is missing",
            )
    subject_null = row.get("subject_id") is None
    if subject_null != expected_subject_null:
        raise AuditFailure(
            dataset,
            "row",
            "subject_id",
            "null" if expected_subject_null else "person-level string",
            row.get("subject_id"),
            "subject_id shape does not match the dataset",
        )
    if row.get("pair_id") is not None:
        raise AuditFailure(
            dataset,
            "row",
            "pair_id",
            None,
            row.get("pair_id"),
            "this evidence type does not pair rows by pair_id",
        )
    if row.get("origin") != row.get("parameters", {}).get("origin"):
        raise AuditFailure(
            dataset,
            "window",
            "origin",
            row.get("parameters", {}).get("origin"),
            row.get("origin"),
            "outer and parameter origins differ",
        )
    origin = row.get("origin")
    if type(origin) is not int or origin < 9:
        raise AuditFailure(
            dataset,
            "window",
            "origin",
            "integer >= 9",
            origin,
            "origin must be a strict integer >= 9",
        )
    frame_ids = row.get("frame_ids")
    target_ids = row.get("target_ids")
    if not isinstance(frame_ids, list) or not all(type(v) is int for v in frame_ids):
        raise AuditFailure(
            dataset,
            "window",
            "frame_ids",
            "list of 10 strict integers",
            frame_ids,
            "frame_ids must be a list of strict integers",
        )
    if not isinstance(target_ids, list) or not all(type(v) is int for v in target_ids):
        raise AuditFailure(
            dataset,
            "window",
            "target_ids",
            "list of 10 strict integers",
            target_ids,
            "target_ids must be a list of strict integers",
        )
    expected_frame_ids = list(range(origin - 9, origin + 1))
    expected_target_ids = list(range(origin + 1, origin + 11))
    if frame_ids != expected_frame_ids:
        raise AuditFailure(
            dataset,
            "window",
            "frame_ids",
            expected_frame_ids,
            frame_ids,
            "history window must be the 10 frames ending at origin",
        )
    if target_ids != expected_target_ids:
        raise AuditFailure(
            dataset,
            "window",
            "target_ids",
            expected_target_ids,
            target_ids,
            "target window must be the 10 frames after origin",
        )
    parameters = row.get("parameters")
    if not isinstance(parameters, Mapping):
        raise AuditFailure(
            dataset,
            "row",
            "parameters",
            "object",
            type(parameters).__name__,
            "parameters must be an object",
        )
    if dataset == "moving_mnist":
        if parameters.get("split") != split:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.split",
                split,
                parameters.get("split"),
                "inner and outer splits differ",
            )
        if parameters.get("frame_ids") != frame_ids:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.frame_ids",
                frame_ids,
                parameters.get("frame_ids"),
                "parameter frame ids differ from the row",
            )
        if parameters.get("target_ids") != target_ids:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.target_ids",
                target_ids,
                parameters.get("target_ids"),
                "parameter target ids differ from the row",
            )
    elif dataset == "kth":
        if parameters.get("preprocessing_version") != expected_preprocessing:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.preprocessing_version",
                expected_preprocessing,
                parameters.get("preprocessing_version"),
                "inner preprocessing version mismatch",
            )
        if parameters.get("source_width") != 160 or parameters.get("source_height") != 120:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.source_size",
                (160, 120),
                (parameters.get("source_width"), parameters.get("source_height")),
                "KTH source dimensions must be 160x120",
            )
    if row.get("fps") != expected_fps or parameters.get("fps") != expected_fps:
        raise AuditFailure(
            dataset,
            "row",
            "fps",
            expected_fps,
            row.get("fps"),
            "fps differs from the frozen dataset rate",
        )
    if row.get("preprocessing_version") != expected_preprocessing:
        raise AuditFailure(
            dataset,
            "row",
            "preprocessing_version",
            expected_preprocessing,
            row.get("preprocessing_version"),
            "preprocessing version mismatch",
        )
    if frame_ids[-2:] != expected_frame_ids[-2:]:
        raise AuditFailure(
            dataset,
            "window",
            "short_history",
            expected_frame_ids[-2:],
            frame_ids[-2:],
            "short-history suffix alignment failed",
        )
    if frame_ids[-1] + 1 != target_ids[0]:
        raise AuditFailure(
            dataset,
            "window",
            "target_start",
            frame_ids[-1] + 1,
            target_ids[0],
            "target does not immediately follow history",
        )
    if not isinstance(frames, array) or frames.typecode != "f":
        raise AuditFailure(
            dataset,
            "array",
            "frames",
            "array('f')",
            type(frames).__name__,
            "sample sequence must be float32",
        )
    if len(frames) != WINDOW_FRAMES * FRAME_PIXELS:
        raise AuditFailure(
            dataset,
            "array",
            "frames",
            WINDOW_FRAMES * FRAME_PIXELS,
            len(frames),
            "sample array length is wrong",
        )
    for index, value in enumerate(frames):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise AuditFailure(
                dataset,
                "array",
                f"frames[{index}]",
                "finite in [0, 1]",
                value,
                "sample pixel is non-finite or outside [0, 1]",
            )
    hashes = pixel_hashes(frames)
    for field in ("source_sha256", "protected_tail_sha256", "target_sha256"):
        if row.get(field) != hashes[field]:
            raise AuditFailure(
                dataset,
                "hash",
                field,
                hashes[field],
                row.get(field),
                f"{field} does not match the recorded float32 TCHW bytes",
            )
    if check_kth_padding:
        # KTH frames are 64x64 with 8 zero rows above and 8 below the 64x48 area image.
        for frame_index in range(WINDOW_FRAMES):
            frame = frames[frame_index * FRAME_PIXELS : (frame_index + 1) * FRAME_PIXELS]
            if any(frame[: 8 * 64]) or any(frame[56 * 64 :]):
                raise AuditFailure(
                    dataset,
                    "preprocessing",
                    f"frames[{frame_index}].padding",
                    "zero rows 0..7 and 56..63",
                    "non-zero padding",
                    "KTH top/bottom zero padding is not intact",
                )
    if dataset == "moving_mnist":
        if parameters.get("author_test_used") is not False:
            raise AuditFailure(
                dataset,
                "test_access",
                "parameters.author_test_used",
                False,
                parameters.get("author_test_used"),
                "Moving MNIST local rows must not use the author test file",
            )
    if dataset == "kth":
        if parameters.get("test_subject_sealed") is not False:
            raise AuditFailure(
                dataset,
                "test_access",
                "parameters.test_subject_sealed",
                False,
                parameters.get("test_subject_sealed"),
                "KTH rows must not be sealed-test rows",
            )


def moving_semantic_sets(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, set[Any]]]:
    """Extract identity/overlap keys without relying on sample/group/source IDs."""

    result: dict[str, dict[str, set[Any]]] = {}
    for split in ("train", "dev"):
        selected = [row for row in rows if row.get("split") == split]
        source_indices: set[int] = set()
        source_digests: set[str] = set()
        source_labels: set[int] = set()
        label_pairs: set[tuple[int, int]] = set()
        single_trajectories: set[tuple[tuple[int, int], ...]] = set()
        pair_trajectories: set[tuple[tuple[tuple[int, int], ...], ...]] = set()
        full_pixels: set[str] = set()
        for row in selected:
            parameters = row.get("parameters", {})
            images = parameters.get("source_images", [])
            if not isinstance(images, Sequence) or len(images) != 2:
                raise AuditFailure(
                    "moving_mnist",
                    "semantic",
                    "parameters.source_images",
                    "two source images",
                    images,
                    "row does not expose two source-image references",
                )
            for image in images:
                if not isinstance(image, Mapping):
                    raise AuditFailure(
                        "moving_mnist",
                        "semantic",
                        "parameters.source_images",
                        "source-image mappings",
                        image,
                        "source image entry is malformed",
                    )
                digest = image.get("digest_sha256")
                if not isinstance(digest, str):
                    raise AuditFailure(
                        "moving_mnist",
                        "semantic",
                        "source_images.digest_sha256",
                        "sha256 string",
                        digest,
                        "source image digest missing",
                    )
                source_digests.add(digest)
                for index in image.get("indices", []):
                    if type(index) is not int:
                        raise AuditFailure(
                            "moving_mnist",
                            "semantic",
                            "source_images.indices",
                            "integer indices",
                            index,
                            "source image index is malformed",
                        )
                    source_indices.add(index)
                label = image.get("label")
                if type(label) is not int or not 0 <= label <= 9:
                    raise AuditFailure(
                        "moving_mnist",
                        "semantic",
                        "source_images.label",
                        "digit in 0..9",
                        label,
                        "source image label is malformed",
                    )
                source_labels.add(label)
            labels = parameters.get("digit_labels")
            if isinstance(labels, list) and len(labels) == 2 and all(type(v) is int for v in labels):
                label_pairs.add(tuple(sorted(labels)))  # type: ignore[arg-type]
            else:
                raise AuditFailure(
                    "moving_mnist",
                    "semantic",
                    "parameters.digit_labels",
                    "two digit labels",
                    labels,
                    "digit labels are malformed",
                )
            trajectories = parameters.get("trajectory", [])
            if not isinstance(trajectories, Sequence) or len(trajectories) != 2:
                raise AuditFailure(
                    "moving_mnist",
                    "semantic",
                    "parameters.trajectory",
                    "two trajectory entries",
                    trajectories,
                    "row does not expose two trajectories",
                )
            local_trajectories: list[tuple[tuple[int, int], ...]] = []
            for item in trajectories:
                if not isinstance(item, Mapping):
                    raise AuditFailure(
                        "moving_mnist",
                        "semantic",
                        "parameters.trajectory",
                        "trajectory mappings",
                        item,
                        "trajectory entry is malformed",
                    )
                points = item.get("rounded_anchor_positions")
                if not isinstance(points, Sequence) or len(points) != 20:
                    raise AuditFailure(
                        "moving_mnist",
                        "semantic",
                        "trajectory.rounded_anchor_positions",
                        "20 rounded 2D points",
                        points,
                        "single-digit trajectory is malformed",
                    )
                parsed: list[tuple[int, int]] = []
                for point in points:
                    if (
                        not isinstance(point, Sequence)
                        or len(point) != 2
                        or type(point[0]) is not int
                        or type(point[1]) is not int
                    ):
                        raise AuditFailure(
                            "moving_mnist",
                            "semantic",
                            "trajectory.rounded_anchor_positions",
                            "20 integer (x,y) points",
                            point,
                            "single-digit trajectory point is malformed",
                        )
                    parsed.append((point[0], point[1]))
                trajectory = tuple(parsed)
                single_trajectories.add(trajectory)
                local_trajectories.append(trajectory)
            pair_trajectories.add(tuple(sorted(local_trajectories)))
            full_pixel = row.get("source_sha256")
            if not isinstance(full_pixel, str):
                raise AuditFailure(
                    "moving_mnist",
                    "semantic",
                    "source_sha256",
                    "sha256 string",
                    full_pixel,
                    "full-window digest missing",
                )
            full_pixels.add(full_pixel)
        result[split] = {
            "source_image_indices": source_indices,
            "source_image_digests": source_digests,
            "source_image_labels": source_labels,
            "digit_label_pairs": label_pairs,
            "single_trajectories": single_trajectories,
            "pair_trajectories": pair_trajectories,
            "full_pixel_sha256": full_pixels,
        }
    return result


def intersection_rows_from_sets(
    *,
    dataset: str,
    left: Mapping[str, set[Any]],
    right: Mapping[str, set[Any]],
    specs: Sequence[tuple[str, str, str, str]],
) -> list[dict[str, Any]]:
    """Build intersection rows with diagnostics and conflict examples."""

    rows: list[dict[str, Any]] = []
    for key, status, required, note in specs:
        left_set = left.get(key, set())
        right_set = right.get(key, set())
        common = left_set & right_set
        conflict = ""
        if common:
            example = sorted(common, key=repr)[0]
            conflict = f"example={example!r}"
        rows.append(
            {
                "dataset": dataset,
                "key": key,
                "left_split": "train",
                "right_split": "dev",
                "left_count": len(left_set),
                "right_count": len(right_set),
                "intersection_count": len(common),
                "status": status,
                "required": required,
                "conflict_example": conflict,
                "conflict": None,
                "note": note,
            }
        )
    return rows


def _intersection_conflict(
    value: Any,
    left_entries: Sequence[Mapping[str, Any]],
    right_entries: Sequence[Mapping[str, Any]],
    *,
    left_split: str = "train",
    right_split: str = "dev",
) -> dict[str, Any]:
    def normalized(entries: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
        return {
            "samples": sorted(
                {
                    str(entry["sample_id"])
                    for entry in entries
                    if entry.get("sample_id") is not None
                }
            ),
            "sources": sorted(
                {
                    str(entry["source"])
                    for entry in entries
                    if entry.get("source") is not None
                }
            ),
        }

    left = normalized(left_entries)
    right = normalized(right_entries)
    return {
        "value": _json_safe(value),
        "left_split": left_split,
        "right_split": right_split,
        "left_samples": left["samples"],
        "right_samples": right["samples"],
        "left_sources": left["sources"],
        "right_sources": right["sources"],
    }


def _conflict_example_text(conflict: Mapping[str, Any] | None) -> str:
    if not conflict:
        return ""
    return json.dumps(_json_safe(conflict), ensure_ascii=False, separators=(",", ":"))


def collect_required_intersection_failures(
    rows: Sequence[Mapping[str, Any]],
    dataset: str,
) -> list[AuditFailure]:
    """Collect (not raise) required-cross-split failures for report retention."""

    failures: list[AuditFailure] = []
    for item in rows:
        if (
            item.get("required")
            and isinstance(item.get("intersection_count"), int)
            and item["intersection_count"] != 0
        ):
            failures.append(
                AuditFailure(
                    dataset,
                    "required_intersection",
                    str(item["key"]),
                    0,
                    item["intersection_count"],
                    "protocol-required train/dev intersection is non-empty; "
                    f"conflict={item.get('conflict_example', '')}",
                    exception_type="RequiredIntersectionError",
                )
            )
    return failures


def raise_if_required_intersections_nonzero(
    rows: Sequence[Mapping[str, Any]],
    dataset: str,
) -> None:
    """Compatibility helper retained for the original B6-v1 tests."""

    for item in rows:
        if (
            item.get("required")
            and isinstance(item.get("intersection_count"), int)
            and item["intersection_count"] != 0
        ):
            raise AuditFailure(
                dataset,
                "required_intersection",
                str(item["key"]),
                0,
                item["intersection_count"],
                "protocol-required train/dev intersection is non-empty; "
                f"conflict={item.get('conflict_example', '')}",
            )


def _moving_conflict_maps(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[Any, list[dict[str, Any]]]]:
    """Map Moving semantic values to their sample IDs/source indices by split."""

    result: dict[str, dict[Any, list[dict[str, Any]]]] = {"train": {}, "dev": {}}
    for row in rows:
        split = row.get("split")
        if split not in result:
            continue
        sample_id = row.get("sample_id")
        parameters = row.get("parameters", {})
        def add(key: str, value: Any, source: str | None = None) -> None:
            entry = {"sample_id": sample_id, "source": source}
            result[split].setdefault(key, {}).setdefault(value, []).append(entry)

        for image in parameters.get("source_images", []):
            digest = image.get("digest_sha256")
            indices = image.get("indices", [])
            source_text = f"indices={indices!r}"
            add("used_source_image_digests", digest, source_text)
            for index in indices:
                add("used_source_image_indices", index, f"digest={digest}")
            add(
                "single_digit_label_categories",
                image.get("label"),
                f"digest={digest}",
            )
        labels = parameters.get("digit_labels")
        if isinstance(labels, list) and len(labels) == 2:
            add("digit_label_pairs", tuple(sorted(labels)))
        for track, trajectory in enumerate(parameters.get("trajectory", [])):
            points = trajectory.get("rounded_anchor_positions")
            if isinstance(points, list):
                add(
                    "single_digit_2d_trajectories",
                    tuple(tuple(point) for point in points),
                    f"track={track}",
                )
        pair_trajectories = parameters.get("trajectory_key")
        if isinstance(pair_trajectories, list):
            canonical = tuple(
                sorted(
                    tuple(tuple(point) for point in trajectory)
                    for trajectory in pair_trajectories
                )
            )
            add("unordered_two_trajectory_combinations", canonical)
        add("full_20_frame_pixel_sha256", row.get("source_sha256"))
    return result


def _kth_conflict_maps(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[Any, list[dict[str, Any]]]]:
    result: dict[str, dict[Any, list[dict[str, Any]]]] = {"train": {}, "dev": {}}
    for row in rows:
        split = row.get("split")
        if split not in result:
            continue
        sample_id = row.get("sample_id")
        parameters = row.get("parameters", {})

        def add(key: str, value: Any, source: Any = None) -> None:
            result[split].setdefault(key, {}).setdefault(value, []).append(
                {"sample_id": sample_id, "source": source}
            )

        add("person", row.get("subject_id"), row.get("source_id"))
        add(
            "source_video_sha256",
            parameters.get("source_file_sha256"),
            parameters.get("source_file"),
        )
        add(
            "full_segment_pixel_sha256",
            parameters.get("segment_sha256"),
            f"{parameters.get('source_key')}:segment{parameters.get('segment_index')}",
        )
        add(
            "full_window_pixel_sha256",
            row.get("source_sha256"),
            (
                f"{parameters.get('source_key')}:segment{parameters.get('segment_index')}:"
                f"start{parameters.get('window_start_0based')}"
            ),
        )
    return result


def not_checked_intersection_row(
    dataset: str,
    key: str,
    *,
    left_split: str = "train",
    right_split: str = "test",
    note: str = "test content not read; no content-intersection claim",
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "key": key,
        "left_split": left_split,
        "right_split": right_split,
        "left_count": "NOT_CHECKED",
        "right_count": "NOT_CHECKED",
        "intersection_count": "NOT_CHECKED",
        "status": "NOT_CHECKED",
        "required": False,
        "conflict_example": "",
        "conflict": None,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Independent KTH table/partition checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KthSegmentAudit:
    start_1: int
    end_1: int
    start_0: int
    end_0_exclusive: int


@dataclass(frozen=True)
class KthFileAudit:
    source_key: str
    person: str
    action: str
    scenario: str
    segments: tuple[KthSegmentAudit, ...]
    missing_media: bool

    @property
    def filename(self) -> str:
        return self.source_key + "_uncomp.avi"


@dataclass(frozen=True)
class KthTableAudit:
    files: Mapping[str, KthFileAudit]
    header_splits: Mapping[str, tuple[str, ...]]
    row_count: int
    segment_count: int
    issues: tuple[dict[str, Any], ...]


_TABLE_ROW_RE = re.compile(
    r"^(person(?P<person>\d{2})_(?P<action>[a-z]+)_d(?P<scenario>[1-4]))\s+"
    r"(?:frames\s+(?P<segments>.+)|\*missing\*)\s*$"
)


def parse_kth_table_text(
    text: str,
    *,
    require_complete: bool = True,
) -> KthTableAudit:
    header: dict[str, tuple[str, ...]] = {}
    files: dict[str, KthFileAudit] = {}
    issues: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("Training:", "Validation:", "Test:")):
            for prefix, name in (
                ("Training:", "train"),
                ("Validation:", "dev"),
                ("Test:", "test"),
            ):
                if stripped.startswith(prefix):
                    tail = stripped[len(prefix) :].replace("person", "")
                    header[name] = tuple(re.findall(r"\b(\d{2})\b", tail))
            continue
        match = _TABLE_ROW_RE.match(line)
        if match is None:
            if stripped.startswith("person"):
                raise AuditFailure(
                    "kth",
                    "table",
                    "row",
                    "personNN_action_dN frames ...",
                    line,
                    f"malformed segment row at line {line_number}",
                    line=line_number,
                )
            continue
        person = match.group("person")
        action = match.group("action")
        scenario = "d" + match.group("scenario")
        key = f"person{person}_{action}_{scenario}"
        if action not in KTH_ACTIONS or scenario not in KTH_SCENARIOS:
            raise AuditFailure(
                "kth",
                "table",
                "action/scenario",
                "one of the six actions and four scenarios",
                (action, scenario),
                "unknown KTH action/scenario",
                line=line_number,
            )
        if key in files:
            raise AuditFailure(
                "kth",
                "table",
                "source_key",
                "unique row per person/action/scenario",
                key,
                "duplicate segment-table row",
                line=line_number,
            )
        raw_segments = match.group("segments")
        missing_media = raw_segments is None
        segments: list[KthSegmentAudit] = []
        if raw_segments is not None:
            for segment_index, raw_segment in enumerate(raw_segments.split(",")):
                parsed = re.match(r"^(\d+)-(\d+)$", raw_segment.strip())
                if parsed is None:
                    raise AuditFailure(
                        "kth",
                        "table",
                        "segment",
                        "start-end",
                        raw_segment,
                        f"invalid segment in {key}",
                        line=line_number,
                    )
                start_1 = int(parsed.group(1))
                end_1 = int(parsed.group(2))
                if start_1 < 1:
                    raise AuditFailure(
                        "kth",
                        "table",
                        "segment.start",
                        ">= 1",
                        start_1,
                        f"segment start in {key} must be 1-based",
                        line=line_number,
                    )
                segment = KthSegmentAudit(
                    start_1=start_1,
                    end_1=end_1,
                    start_0=start_1 - 1,
                    end_0_exclusive=end_1,
                )
                segments.append(segment)
                if start_1 > end_1:
                    issues.append(
                        {
                            "kind": "reversed",
                            "source_key": key,
                            "segment_index": segment_index,
                        }
                    )
                if end_1 - start_1 + 1 < WINDOW_FRAMES:
                    issues.append(
                        {
                            "kind": "short",
                            "source_key": key,
                            "segment_index": segment_index,
                            "frames": end_1 - start_1 + 1,
                        }
                    )
        if missing_media:
            issues.append({"kind": "missing_media", "source_key": key})
        for index in range(1, len(segments)):
            previous = segments[index - 1]
            current = segments[index]
            if current.start_1 <= previous.end_1:
                issues.append(
                    {
                        "kind": "overlap",
                        "source_key": key,
                        "previous_segment_index": index - 1,
                        "segment_index": index,
                    }
                )
            elif current.start_1 > previous.end_1 + 1:
                issues.append(
                    {
                        "kind": "gap",
                        "source_key": key,
                        "previous_end_1": previous.end_1,
                        "next_start_1": current.start_1,
                    }
                )
        files[key] = KthFileAudit(
            source_key=key,
            person=person,
            action=action,
            scenario=scenario,
            segments=tuple(segments),
            missing_media=missing_media,
        )
    if require_complete:
        expected_keys = {
            (person, action, scenario)
            for person in (f"{index:02d}" for index in range(1, 26))
            for action in KTH_ACTIONS
            for scenario in KTH_SCENARIOS
        }
        actual_keys = {
            (file.person, file.action, file.scenario) for file in files.values()
        }
        if len(files) != 600 or actual_keys != expected_keys:
            raise AuditFailure(
                "kth",
                "table",
                "rows",
                "600 official person/action/scenario rows",
                len(files),
                "segment table is missing or has extra official rows",
            )
        if sum(len(file.segments) for file in files.values()) != 2391:
            raise AuditFailure(
                "kth",
                "table",
                "segments",
                2391,
                sum(len(file.segments) for file in files.values()),
                "official segment count differs from 2391",
            )
        if set(header) != set(OFFICIAL_SUBJECTS):
            raise AuditFailure(
                "kth",
                "table",
                "header_splits",
                list(OFFICIAL_SUBJECTS),
                sorted(header),
                "table header must contain train/dev/test",
            )
        for split, expected in OFFICIAL_SUBJECTS.items():
            if tuple(header.get(split, ())) != expected:
                raise AuditFailure(
                    "kth",
                    "table",
                    f"header_splits.{split}",
                    expected,
                    tuple(header.get(split, ())),
                    "official subject header differs from the trusted 8/8/9 partition",
                )
    return KthTableAudit(
        files=files,
        header_splits=header,
        row_count=len(files),
        segment_count=sum(len(file.segments) for file in files.values()),
        issues=tuple(issues),
    )


def load_kth_table(path: str | os.PathLike[str], *, require_complete: bool = True) -> KthTableAudit:
    actual_path = Path(path)
    try:
        text = actual_path.read_text(encoding="utf-8")
    except OSError as error:
        raise AuditFailure(
            "kth",
            "read",
            "table",
            "readable UTF-8 segment table",
            f"{type(error).__name__}: {error}",
            "could not read the official segment table",
            file=actual_path,
            reason=f"{type(error).__name__}: {error.strerror or error}",
            exception_type=type(error).__name__,
        ) from None
    except UnicodeDecodeError as error:
        raise AuditFailure(
            "kth",
            "read",
            "table",
            "UTF-8 segment table",
            f"{type(error).__name__}: {error}",
            "segment table is not valid UTF-8",
            file=actual_path,
            reason=f"UnicodeDecodeError: {error}",
            exception_type=type(error).__name__,
        ) from None
    try:
        return parse_kth_table_text(text, require_complete=require_complete)
    except AuditFailure as error:
        if error.file is None:
            error.file = str(actual_path)
        raise


def validate_kth_subject_config(
    config_path: str | os.PathLike[str],
    table: KthTableAudit,
) -> dict[str, Any]:
    payload = read_json(
        config_path,
        dataset="kth",
        field="subjects",
    )
    if not isinstance(payload, Mapping) or payload.get("schema") != "kth-subjects-v1":
        raise AuditFailure(
            "kth",
            "subjects",
            "schema",
            "kth-subjects-v1",
            payload.get("schema") if isinstance(payload, Mapping) else type(payload).__name__,
            "subject configuration schema mismatch",
        )
    splits = payload.get("splits")
    if not isinstance(splits, Mapping):
        raise AuditFailure(
            "kth",
            "subjects",
            "splits",
            "object",
            type(splits).__name__,
            "subject configuration has no splits object",
        )
    all_people: list[str] = []
    normalized: dict[str, tuple[str, ...]] = {}
    for split, expected in OFFICIAL_SUBJECTS.items():
        people = splits.get(split)
        if not isinstance(people, list) or any(
            not isinstance(person, str) or len(person) != 2 or not person.isdigit()
            for person in people
        ):
            raise AuditFailure(
                "kth",
                "subjects",
                f"splits.{split}",
                "two-digit person ids",
                people,
                "subject list is malformed",
            )
        if tuple(people) != expected:
            raise AuditFailure(
                "kth",
                "subjects",
                f"splits.{split}",
                expected,
                tuple(people),
                "subject configuration differs from the trusted official partition",
            )
        normalized[split] = tuple(people)
        all_people.extend(people)
    if len(all_people) != 25 or len(set(all_people)) != 25:
        raise AuditFailure(
            "kth",
            "subjects",
            "people",
            "25 people each exactly once",
            {"total": len(all_people), "unique": len(set(all_people))},
            "subject ownership is incomplete or duplicated",
        )
    if set(normalized["train"]) & set(normalized["dev"]) or set(normalized["train"]) & set(normalized["test"]) or set(normalized["dev"]) & set(normalized["test"]):
        raise AuditFailure(
            "kth",
            "subjects",
            "overlap",
            "pairwise disjoint train/dev/test",
            {
                "train_dev": sorted(set(normalized["train"]) & set(normalized["dev"])),
                "train_test": sorted(set(normalized["train"]) & set(normalized["test"])),
                "dev_test": sorted(set(normalized["dev"]) & set(normalized["test"])),
            },
            "official subject lists overlap",
        )
    if set(table.header_splits) != set(normalized):
        raise AuditFailure(
            "kth",
            "table",
            "header_splits",
            sorted(normalized),
            sorted(table.header_splits),
            "table and configuration split names differ",
        )
    for split in OFFICIAL_SUBJECTS:
        if tuple(table.header_splits.get(split, ())) != normalized[split]:
            raise AuditFailure(
                "kth",
                "table",
                f"header_splits.{split}",
                normalized[split],
                tuple(table.header_splits.get(split, ())),
                "table header and subject configuration differ in both directions",
            )
    return payload


def table_issue_counts(table: KthTableAudit) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for issue in table.issues:
        counts[str(issue["kind"])] += 1
    return dict(sorted(counts.items()))


def table_split_counts(table: KthTableAudit) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for split, people in OFFICIAL_SUBJECTS.items():
        people_set = set(people)
        rows = [file for file in table.files.values() if file.person in people_set]
        result[split] = {
            "people": len(set(people)),
            "rows_all_actions": len(rows),
            "segments_all_actions": sum(len(file.segments) for file in rows),
            "files_boxing": sum(1 for file in rows if file.action == "boxing"),
            "files_missing_media": sum(1 for file in rows if file.missing_media),
        }
    return result


def selected_table_keys(table: KthTableAudit) -> list[str]:
    return [key for key in KTH_SELECTED_KEYS if key in table.files]


def window_starts_for_segment(
    segment: KthSegmentAudit,
    *,
    decoded_frame_count: int | None = None,
) -> tuple[tuple[int, ...], str | None, int]:
    if segment.start_1 > segment.end_1:
        return tuple(), "reversed_segment", 0
    if decoded_frame_count is not None and segment.end_0_exclusive > decoded_frame_count:
        return tuple(), "out_of_range_segment", 0
    length = segment.end_0_exclusive - segment.start_0
    if length < WINDOW_FRAMES:
        return tuple(), "segment_shorter_than_20", length
    starts = tuple(
        range(
            segment.start_0,
            segment.end_0_exclusive - WINDOW_FRAMES + 1,
            20,
        )
    )
    return starts, None, length - WINDOW_FRAMES * len(starts)


def selected_source_windows(
    table: KthTableAudit,
    *,
    decoded_frame_counts: Mapping[str, int] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for key in KTH_SELECTED_KEYS:
        if key not in table.files:
            raise AuditFailure(
                "kth",
                "selection",
                "source_key",
                "selected KTH source in the official table",
                key,
                "selected source is absent from the official table",
            )
        file = table.files[key]
        windows: list[dict[str, Any]] = []
        for segment_index, segment in enumerate(file.segments):
            frame_count = (decoded_frame_counts or {}).get(key)
            starts, reason, leftover = window_starts_for_segment(
                segment,
                decoded_frame_count=frame_count,
            )
            for start in starts:
                windows.append(
                    {
                        "source_key": key,
                        "person": file.person,
                        "action": file.action,
                        "scenario": file.scenario,
                        "segment_index": segment_index,
                        "segment_start_1": segment.start_1,
                        "segment_end_1": segment.end_1,
                        "window_start_0": start,
                        "window_end_0_exclusive": start + WINDOW_FRAMES,
                        "origin": start + KTH_ORIGIN_OFFSET,
                        "frame_ids": tuple(range(start, start + 10)),
                        "target_ids": tuple(range(start + 10, start + 20)),
                        "leftover": leftover,
                        "reason": reason,
                    }
                )
        result[key] = windows
    return result


def validate_kth_selection(
    selection: Mapping[str, Any],
    table: KthTableAudit,
) -> None:
    """Validate explicit KTH engineering selection before any source read/decode."""

    if selection.get("source_kind") != "real_kth":
        raise AuditFailure(
            "kth",
            "selection",
            "source_kind",
            "real_kth",
            selection.get("source_kind"),
            "selection is not the real KTH engineering selection",
        )
    actions = selection.get("actions")
    if not isinstance(actions, list) or any(not isinstance(item, str) for item in actions):
        raise AuditFailure(
            "kth",
            "selection",
            "actions",
            "list of action strings",
            actions,
            "selection actions are malformed",
        )
    if actions != ["boxing"]:
        raise AuditFailure(
            "kth",
            "selection",
            "actions",
            ["boxing"],
            actions,
            "selection must be limited to the boxing action",
        )
    source_keys = selection.get("source_keys")
    if not isinstance(source_keys, list) or any(not isinstance(item, str) for item in source_keys):
        raise AuditFailure(
            "kth",
            "selection",
            "source_keys",
            "list of source-key strings",
            source_keys,
            "explicit source_keys are malformed",
        )
    if not source_keys:
        raise AuditFailure(
            "kth",
            "selection",
            "source_keys",
            "non-empty explicit source selection",
            source_keys,
            "empty source selection",
        )
    if len(source_keys) != len(set(source_keys)):
        raise AuditFailure(
            "kth",
            "selection",
            "source_keys",
            "unique source keys",
            source_keys,
            "duplicate source key in explicit selection",
        )
    for key in source_keys:
        file = table.files.get(key)
        if file is None:
            raise AuditFailure(
                "kth",
                "selection",
                "source_keys",
                "official table key",
                key,
                "selected source is not in the official table",
            )
        if file.person not in OFFICIAL_PERSON_TO_SPLIT:
            raise AuditFailure(
                "kth",
                "selection",
                "person",
                "official person id",
                file.person,
                "selected source has an unknown person",
            )
        if OFFICIAL_PERSON_TO_SPLIT[file.person] not in ("train", "dev"):
            raise AuditFailure(
                "kth",
                "selection",
                "person",
                "train/dev person",
                file.person,
                "sealed-test person was requested; refusing before any video open/decode",
            )
        if file.person not in KTH_SELECTED_PEOPLE:
            raise AuditFailure(
                "kth",
                "selection",
                "person",
                list(KTH_SELECTED_PEOPLE),
                file.person,
                "selected person is outside the engineering four",
            )
        if (file.action, file.scenario) != ("boxing", "d1"):
            raise AuditFailure(
                "kth",
                "selection",
                "action/scenario",
                ("boxing", "d1"),
                (file.action, file.scenario),
                "selected source is not boxing d1",
            )
    if set(source_keys) != set(KTH_SELECTED_KEYS) or len(source_keys) != len(KTH_SELECTED_KEYS):
        raise AuditFailure(
            "kth",
            "selection",
            "source_keys",
            sorted(KTH_SELECTED_KEYS),
            sorted(source_keys),
            "selection must contain exactly the four engineering sources",
        )


def moving_source_split_for_digest(digest: str) -> str:
    material = f"{B3_SOURCE_POOL_PROTOCOL}|source-pool|{digest}".encode("utf-8")
    bucket = hashlib.sha256(material).digest()[0] % 5
    return "dev" if bucket == 0 else "train"


@dataclass
class CodeModules:
    code_root: Path
    moving_mnist: Any
    mnist_io: Any


def load_code_modules(code_root: str | os.PathLike[str]) -> CodeModules:
    root = Path(code_root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from temporal_review import mnist_io, moving_mnist  # type: ignore

    return CodeModules(code_root=root, moving_mnist=moving_mnist, mnist_io=mnist_io)


def read_sequences(modules: CodeModules, path: Path) -> tuple[array, tuple[int, ...]]:
    values, shape = modules.mnist_io.read_npy_float32(path)
    return values, tuple(int(value) for value in shape)


@dataclass
class VerifyResult:
    label: str
    command_display: str
    exit_code: int | None
    stdout: str
    stderr: str
    passed: bool
    simulated: bool = False
    launch_error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "command": self.command_display,
            "execution": "simulated" if self.simulated else "real",
            "simulated": self.simulated,
            "exit_code": self.exit_code,
            "launch_error": self.launch_error,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "passed": self.passed,
        }


def run_verify(
    command: Sequence[str],
    *,
    label: str,
    command_display: str,
    cwd: Path,
) -> VerifyResult:
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as error:
        return VerifyResult(
            label=label,
            command_display=command_display,
            exit_code=None,
            stdout="",
            stderr="",
            passed=False,
            launch_error=f"{type(error).__name__}: {error}",
        )
    return VerifyResult(
        label=label,
        command_display=command_display,
        exit_code=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        passed=completed.returncode == 0,
    )


def expected_selected_sample_keys(
    table: KthTableAudit,
    *,
    decoded_frame_counts: Mapping[str, int] | None = None,
) -> set[tuple[str, str, int, int]]:
    keys: set[tuple[str, str, int, int]] = set()
    for source_key, windows in selected_source_windows(
        table,
        decoded_frame_counts=decoded_frame_counts,
    ).items():
        split = OFFICIAL_PERSON_TO_SPLIT[table.files[source_key].person]
        for window in windows:
            keys.add((split, source_key, window["segment_index"], window["window_start_0"]))
    return keys


def sample_expected_order(
    table: KthTableAudit,
    selection: Mapping[str, Any],
    *,
    decoded_frame_counts: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Compute the B4-v2 deterministic KTH sequence order without using rows."""

    selected = set(selection.get("source_keys", []))
    files = [file for key, file in table.files.items() if key in selected]
    files.sort(
        key=lambda file: (
            0 if OFFICIAL_PERSON_TO_SPLIT[file.person] == "train" else 1,
            file.person,
            KTH_ACTIONS.index(file.action),
            file.scenario,
            file.source_key,
        )
    )
    order: list[dict[str, Any]] = []
    for file in files:
        windows = selected_source_windows(
            table,
            decoded_frame_counts=decoded_frame_counts,
        )[file.source_key]
        for window in windows:
            order.append(window)
    return order


# ---------------------------------------------------------------------------
# Generic expected-row checks and raw-input helpers
# ---------------------------------------------------------------------------


def validate_expected_full_rows(
    expected_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    *,
    dataset: str,
) -> None:
    expected_by_id = {row["sample_id"]: row for row in expected_rows}
    actual_by_id = {row["sample_id"]: row for row in actual_rows}
    if len(expected_by_id) != len(expected_rows) or len(actual_by_id) != len(actual_rows):
        raise AuditFailure(
            dataset,
            "expected_rows",
            "sample_id",
            "unique expected and actual sample ids",
            {"expected": len(expected_rows), "actual": len(actual_rows)},
            "duplicate sample id",
        )
    missing = sorted(set(expected_by_id) - set(actual_by_id))
    extra = sorted(set(actual_by_id) - set(expected_by_id))
    if missing or extra:
        raise AuditFailure(
            dataset,
            "expected_rows",
            "sample_id",
            {"missing": missing[:8], "extra": extra[:8]},
            {"missing_count": len(missing), "extra_count": len(extra)},
            "recorded sample set differs from independently generated expected rows",
        )
    for sample_id in sorted(expected_by_id):
        expected = expected_by_id[sample_id]
        actual = actual_by_id[sample_id]
        mismatch = _strict_mismatch(expected, actual, sample_id)
        if mismatch is not None:
            field, expected_value, actual_value = mismatch
            raise AuditFailure(
                dataset,
                "expected_row",
                field,
                _json_safe(expected_value),
                _json_safe(actual_value),
                "recorded row differs from the frozen expected row",
            )


def _artifact(manifest: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Sequence):
        return None
    for artifact in artifacts:
        if isinstance(artifact, Mapping) and artifact.get("key") == key:
            return artifact
    return None


def input_record(
    *,
    dataset: str,
    label: str,
    path: str | os.PathLike[str],
    note: str = "",
    read_sha: bool = True,
) -> dict[str, Any]:
    actual = Path(path)
    exists = actual.is_file()
    size = actual.stat().st_size if exists else None
    return {
        "dataset": dataset,
        "input": label,
        "exists": exists,
        "bytes": size,
        "sha256": sha256_file(actual) if exists and read_sha else ("NOT_READ" if exists else ""),
        "note": note,
    }


def reconstruct_mnist_source_pools(
    modules: CodeModules,
    raw_root: Path,
) -> dict[str, Any]:
    image_path = raw_root / "mnist" / "train-images-idx3-ubyte.gz"
    label_path = raw_root / "mnist" / "train-labels-idx1-ubyte.gz"
    images, labels = modules.mnist_io.load_mnist_train(image_path, label_path)
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index in range(images.count):
        digest = hashlib.sha256(images.image(index)).hexdigest()
        grouped[digest].append((index, labels.label(index)))
    indices: dict[str, set[int]] = {"train": set(), "dev": set()}
    digests: dict[str, set[str]] = {"train": set(), "dev": set()}
    labels_by_split: dict[str, set[int]] = {"train": set(), "dev": set()}
    index_rows: list[dict[str, Any]] = []
    for digest, members in grouped.items():
        split = moving_source_split_for_digest(digest)
        digests[split].add(digest)
        indices[split].update(index for index, _ in members)
        labels_by_split[split].update(label for _, label in members)
        for index, label in members:
            index_rows.append(
                {
                    "index": index,
                    "digest": digest,
                    "label": label,
                    "split": split,
                }
            )
    index_rows.sort(key=lambda item: item["index"])
    return {
        "raw_images": images.count,
        "unique_images": len(grouped),
        "duplicate_index_count": sum(len(members) - 1 for members in grouped.values()),
        "indices": indices,
        "digests": digests,
        "labels": labels_by_split,
        "index_rows": index_rows,
        "image_file_sha256": sha256_file(image_path),
        "label_file_sha256": sha256_file(label_path),
        "image_file_md5": md5_file(image_path),
        "label_file_md5": md5_file(label_path),
        "image_bytes": image_path.stat().st_size,
        "label_bytes": label_path.stat().st_size,
    }


def _stat_regular_file(path: Path, *, dataset: str, field: str) -> tuple[bool, int | None]:
    """Stat only; never read a sealed file's bytes."""

    try:
        if not path.is_file():
            return False, None
        return True, path.stat().st_size
    except OSError as error:
        raise AuditFailure(
            dataset,
            "stat",
            field,
            "available file metadata",
            f"{type(error).__name__}: {error}",
            "could not stat a metadata-only author path",
            file=path,
            reason=f"{type(error).__name__}: {error.strerror or error}",
            exception_type=type(error).__name__,
        ) from None


def derive_author_test_state(
    raw: Path,
    author_artifact: Mapping[str, Any],
    raw_manifest: Mapping[str, Any] | None = None,
    *,
    dataset: str = "moving_mnist",
) -> dict[str, Any]:
    """Derive current author-test state from stat plus the historical manifest.

    Content is never read or verified.  A file appearing, even at an expected
    length, cannot establish a sealed dataset; historical/current conflicts are
    explicit and are kept separate from the old manifest text.
    """

    final_path = raw / "mnist_test_seq.npy"
    part_path = raw / "mnist_test_seq.npy.part"
    final_present, final_bytes = _stat_regular_file(
        final_path,
        dataset=dataset,
        field="raw/mnist_test_seq.npy",
    )
    part_present, part_bytes = _stat_regular_file(
        part_path,
        dataset=dataset,
        field="raw/mnist_test_seq.npy.part",
    )
    partial_manifest = (
        author_artifact.get("partial")
        if isinstance(author_artifact.get("partial"), Mapping)
        else {}
    )
    history_partial_bytes = partial_manifest.get("bytes")
    manifest = {
        "role": author_artifact.get("role"),
        "status": author_artifact.get("status"),
        "expected_bytes": author_artifact.get("expected_bytes"),
        "full_sha256": author_artifact.get("sha256"),
        "license": author_artifact.get("license"),
        "partial": dict(partial_manifest),
        "partial_bytes": history_partial_bytes,
        "author_policy": (raw_manifest or {}).get("author_test_policy"),
        "fetch_error": None,
    }
    if isinstance(raw_manifest, Mapping):
        downloads = raw_manifest.get("download_errors")
        if isinstance(downloads, Mapping):
            manifest["fetch_error"] = downloads.get("moving_mnist_author_test")
    current = {
        "final_path_present": final_present,
        "final_bytes": final_bytes,
        "partial_path_present": part_present,
        "partial_bytes": part_bytes,
    }
    conflicts: list[dict[str, Any]] = []
    if final_present:
        conflicts.append(
            {
                "code": "unverified_final_present",
                "expected": "final author file absent according to trusted manifest",
                "actual": {"present": True, "bytes": final_bytes},
                "message": (
                    "unverified final author file appeared; its content is outside B6 "
                    "permissions and cannot establish sealing"
                ),
            }
        )
        expected_full = author_artifact.get("expected_bytes")
        if type(expected_full) is int and final_bytes != expected_full:
            conflicts.append(
                {
                    "code": "final_size_differs_from_manifest_expected",
                    "expected": expected_full,
                    "actual": final_bytes,
                    "message": "unverified final file length differs from manifest expected bytes",
                }
            )
    if history_partial_bytes is not None:
        if not part_present:
            conflicts.append(
                {
                    "code": "partial_missing_vs_manifest",
                    "expected": {"present": True, "bytes": history_partial_bytes},
                    "actual": {"present": False, "bytes": None},
                    "message": "historical partial record remains but the current .part is absent",
                }
            )
        elif part_bytes != history_partial_bytes:
            conflicts.append(
                {
                    "code": "partial_size_mismatch_vs_manifest",
                    "expected": history_partial_bytes,
                    "actual": part_bytes,
                    "message": "current .part length differs from the historical manifest",
                }
            )
    elif part_present:
        conflicts.append(
            {
                "code": "partial_present_without_manifest_record",
                "expected": "no historical partial record",
                "actual": {"present": True, "bytes": part_bytes},
                "message": "current .part exists but the manifest has no partial length",
            }
        )
    if final_present and part_present:
        conflicts.append(
            {
                "code": "final_and_partial_both_present",
                "expected": "one state at most for a sealed acquisition",
                "actual": {
                    "final_bytes": final_bytes,
                    "partial_bytes": part_bytes,
                },
                "message": "both the final author path and .part are currently present; neither is sealed by B6",
            }
        )
    if final_present:
        state = "unverified_final_present"
        sealed_state = "UNVERIFIED_FINAL_PRESENT"
    elif history_partial_bytes is not None and not part_present:
        state = "partial_missing_conflict"
        sealed_state = "PARTIAL_MISSING_CONFLICT"
    elif history_partial_bytes is not None and part_present and part_bytes != history_partial_bytes:
        state = "partial_size_conflict"
        sealed_state = "PARTIAL_SIZE_CONFLICT"
    elif part_present and history_partial_bytes is not None:
        state = "partial_only_manifest_match"
        sealed_state = "PARTIAL_ONLY"
    elif part_present:
        state = "partial_present_unrecorded"
        sealed_state = "PARTIAL_UNRECORDED"
    else:
        state = "absent"
        sealed_state = "NOT_ACQUIRED"
    return {
        "role": author_artifact.get("role"),
        "status": author_artifact.get("status"),
        "expected_bytes": author_artifact.get("expected_bytes"),
        "full_sha256": author_artifact.get("sha256"),
        "license": author_artifact.get("license"),
        # legacy field names retained for upstream table consumers
        "final_path_present": final_present,
        "final_size": final_bytes,
        "partial_path_present": part_present,
        "partial_bytes": part_bytes,
        "partial_manifest_bytes": history_partial_bytes,
        "partial_content_read": False,
        "fetch_error": manifest.get("fetch_error"),
        "author_policy": manifest.get("author_policy"),
        "historical_manifest": manifest,
        "current": current,
        "conflicts": conflicts,
        "conflict": bool(conflicts),
        "state": state,
        "sealed_state": sealed_state,
        "author_test_complete": False,
        "sealed_established": False,
        "content_verified": False,
        "current_final_verified": False,
        "current_partial_matches_manifest": (
            part_present and history_partial_bytes is not None and part_bytes == history_partial_bytes
        ),
    }


def audit_moving_mnist(
    *,
    modules: CodeModules,
    raw_base: Path,
    evidence_dir: Path,
    verify: VerifyResult | None,
) -> dict[str, Any]:
    dataset = "moving_mnist"
    raw = raw_base / "moving_mnist"
    evidence = evidence_dir
    split_rows, split_sha, split_bytes = read_jsonl(
        evidence / "data" / "derived" / "split.jsonl",
        dataset=dataset,
        field="split",
    )
    validate_unique_ids_and_order(split_rows, dataset)
    validate_unique_sample_ids(split_rows, dataset)
    expected_split_sha = EXPECTED_SPLIT_SHA256[dataset]
    split_sha_matches = split_sha == expected_split_sha
    manifest = read_json(
        raw / "raw_manifest.json",
        dataset=dataset,
        field="raw_manifest",
    )
    image_path = raw / "mnist" / "train-images-idx3-ubyte.gz"
    label_path = raw / "mnist" / "train-labels-idx1-ubyte.gz"
    if not image_path.is_file() or not label_path.is_file():
        raise AuditFailure(
            dataset,
            "raw",
            "mnist",
            "both MNIST train IDX files",
            {"images": image_path.is_file(), "labels": label_path.is_file()},
            "required MNIST train source files are absent",
        )
    image_artifact = _artifact(manifest, "mnist_train_images")
    label_artifact = _artifact(manifest, "mnist_train_labels")
    author_artifact = _artifact(manifest, "moving_mnist_author_test")
    if image_artifact is None or label_artifact is None or author_artifact is None:
        raise AuditFailure(
            dataset,
            "manifest",
            "artifacts",
            "images, labels, and author-test records",
            {"images": image_artifact is not None, "labels": label_artifact is not None, "author": author_artifact is not None},
            "raw acquisition manifest is incomplete",
        )
    image_sha = sha256_file(image_path)
    label_sha = sha256_file(label_path)
    image_md5 = md5_file(image_path)
    label_md5 = md5_file(label_path)
    for name, artifact, size, sha256, md5 in (
        ("mnist_train_images", image_artifact, image_path.stat().st_size, image_sha, image_md5),
        ("mnist_train_labels", label_artifact, label_path.stat().st_size, label_sha, label_md5),
    ):
        if artifact.get("bytes") != size or artifact.get("sha256") != sha256 or artifact.get("md5") != md5:
            raise AuditFailure(
                dataset,
                "raw_manifest",
                name,
                {"bytes": artifact.get("bytes"), "sha256": artifact.get("sha256"), "md5": artifact.get("md5")},
                {"bytes": size, "sha256": sha256, "md5": md5},
                "raw MNIST file differs from its acquisition manifest",
            )
    independent = reconstruct_mnist_source_pools(modules, raw)
    try:
        b3_pools = modules.moving_mnist.load_source_pools(raw)
    except Exception as error:
        raise AuditFailure(
            dataset,
            "source_pool",
            "b3_load",
            "B3 source pools load",
            f"{type(error).__name__}: {error}",
            "accepted B3 source-pool adapter failed",
        ) from None
    b3_train_indices = {index for image in b3_pools.train for index in image.indices}
    b3_dev_indices = {index for image in b3_pools.dev for index in image.indices}
    b3_train_digests = {image.digest for image in b3_pools.train}
    b3_dev_digests = {image.digest for image in b3_pools.dev}
    if (
        len(b3_train_indices) != len(independent["indices"]["train"])
        or len(b3_dev_indices) != len(independent["indices"]["dev"])
        or b3_train_digests != independent["digests"]["train"]
        or b3_dev_digests != independent["digests"]["dev"]
        or len(b3_pools.train) != len(independent["digests"]["train"])
        or len(b3_pools.dev) != len(independent["digests"]["dev"])
        or len(b3_pools.train) != EXPECTED_MNIST_TRAIN_POOL
        or len(b3_pools.dev) != EXPECTED_MNIST_DEV_POOL
    ):
        raise AuditFailure(
            dataset,
            "source_pool",
            "ownership",
            {
                "unique_total": EXPECTED_MNIST_RAW_COUNT,
                "train": EXPECTED_MNIST_TRAIN_POOL,
                "dev": EXPECTED_MNIST_DEV_POOL,
            },
            {
                "unique_total": independent["unique_images"],
                "train": len(independent["digests"]["train"]),
                "dev": len(independent["digests"]["dev"]),
                "b3_train": len(b3_pools.train),
                "b3_dev": len(b3_pools.dev),
            },
            "independently rebuilt source pools disagree with the frozen rule or reference",
        )
    expected_rows: list[dict[str, Any]] = []
    expected_samples: dict[str, list[Any]] = {"train": [], "dev": []}
    for split in ("train", "dev"):
        for sample_index in range(EXPECTED_MOVING_SAMPLES):
            sample = modules.moving_mnist.generate_sample(b3_pools, split, sample_index)
            expected_samples[split].append(sample)
            expected_rows.append(modules.moving_mnist.split_row_for_sample(sample))
    expected_rows.sort(key=lambda row: (0 if row["split"] == "train" else 1, row["parameters"]["sample_index"]))
    actual_rows_by_split = {
        split: [row for row in split_rows if row["split"] == split] for split in ("train", "dev")
    }
    for split in ("train", "dev"):
        audit_expected_keys(
            actual_rows_by_split[split],
            [(split, index) for index in range(EXPECTED_MOVING_SAMPLES)],
            lambda row: (row["split"], row["parameters"]["sample_index"]),
            dataset=dataset,
        )
    validate_expected_full_rows(expected_rows, split_rows, dataset=dataset)
    for split in ("train", "dev"):
        values, shape = read_sequences(modules, evidence / "sequences" / f"{split}_sequences.npy")
        expected_shape = (EXPECTED_MOVING_SAMPLES, 20, 1, 64, 64)
        if shape != expected_shape:
            raise AuditFailure(
                dataset,
                "array",
                f"sequences.{split}",
                expected_shape,
                shape,
                "sequence array shape differs from 8 x 20 x 1 x 64 x 64",
            )
        by_index = {
            row["parameters"]["sample_index"]: row for row in actual_rows_by_split[split]
        }
        for index, sample in enumerate(expected_samples[split]):
            row = by_index.get(index)
            if row is None:
                raise AuditFailure(
                    dataset,
                    "array",
                    f"sequences.{split}[{index}]",
                    "row for sample index",
                    index,
                    "no row maps to the sequence position",
                )
            start = index * 20 * FRAME_PIXELS
            frames = values[start : start + 20 * FRAME_PIXELS]
            validate_window_row(
                row,
                frames,
                dataset=dataset,
                expected_dataset=B3_DATASET,
                expected_fps=1.0,
                expected_preprocessing=B3_PREPROCESSING_VERSION,
                expected_subject_null=True,
                expected_split=split,
            )
            if frames != sample.frames:
                raise AuditFailure(
                    dataset,
                    "reconstruction",
                    f"sequences.{split}[{index}]",
                    "frames equal to the frozen generated sample",
                    "different pixels",
                    "stored sequence pixels do not rebuild from the expected sample",
                )
    semantic = moving_semantic_sets(split_rows)
    # Replace used full-pixel sets with hashes recomputed from the arrays.
    for split in ("train", "dev"):
        values, _shape = read_sequences(modules, evidence / "sequences" / f"{split}_sequences.npy")
        expected_count = EXPECTED_MOVING_SAMPLES
        recomputed: set[str] = set()
        for index in range(expected_count):
            start = index * 20 * FRAME_PIXELS
            recomputed.add(sha256_float32(values[start : start + 20 * FRAME_PIXELS]))
        semantic[split]["full_pixel_sha256"] = recomputed
    full_indices = {split: independent["indices"][split] for split in ("train", "dev")}
    full_digests = {split: independent["digests"][split] for split in ("train", "dev")}
    left_sets = {
        "source_image_indices": full_indices["train"],
        "source_image_digests": full_digests["train"],
        "used_source_image_indices": semantic["train"]["source_image_indices"],
        "used_source_image_digests": semantic["train"]["source_image_digests"],
        "digit_label_pairs": semantic["train"]["digit_label_pairs"],
        "single_digit_label_categories": semantic["train"]["source_image_labels"],
        "single_digit_2d_trajectories": semantic["train"]["single_trajectories"],
        "unordered_two_trajectory_combinations": semantic["train"]["pair_trajectories"],
        "full_20_frame_pixel_sha256": semantic["train"]["full_pixel_sha256"],
    }
    right_sets = {
        "source_image_indices": full_indices["dev"],
        "source_image_digests": full_digests["dev"],
        "used_source_image_indices": semantic["dev"]["source_image_indices"],
        "used_source_image_digests": semantic["dev"]["source_image_digests"],
        "digit_label_pairs": semantic["dev"]["digit_label_pairs"],
        "single_digit_label_categories": semantic["dev"]["source_image_labels"],
        "single_digit_2d_trajectories": semantic["dev"]["single_trajectories"],
        "unordered_two_trajectory_combinations": semantic["dev"]["pair_trajectories"],
        "full_20_frame_pixel_sha256": semantic["dev"]["full_pixel_sha256"],
    }
    specifications = (
        ("source_image_indices", "full_source_pool_index", "REQUIRED_ZERO", True, "full 60,000-image source-pool index sets"),
        ("source_image_digests", "full_source_pool_digest", "REQUIRED_ZERO", True, "full source-pool pixel-digest sets"),
        ("used_source_image_indices", "used_source_image_index", "REQUIRED_ZERO", True, "indices actually referenced by the 16 rows"),
        ("used_source_image_digests", "used_source_image_digest", "REQUIRED_ZERO", True, "digests actually referenced by the 16 rows"),
        ("digit_label_pairs", "unordered_digit_label_pair", "REQUIRED_ZERO", True, "B3 combo ownership key"),
        ("single_digit_label_categories", "single_digit_label_category", "DIAGNOSTIC_ALLOWED", False, "single label classes may repeat; this is not a leak"),
        ("single_digit_2d_trajectories", "single_digit_2d_trajectory", "DIAGNOSTIC", False, "single track diagnostic; B3 ownership key is the unordered pair"),
        ("unordered_two_trajectory_combinations", "unordered_two_trajectory", "REQUIRED_ZERO", True, "B3 trajectory ownership key"),
        ("full_20_frame_pixel_sha256", "full_20_frame_pixel", "REQUIRED_ZERO", True, "complete 20-frame rendered pixel hash"),
    )
    conflict_maps = _moving_conflict_maps(split_rows)
    intersections = []
    for left_key, output_key, status, required, note in specifications:
        common = left_sets[left_key] & right_sets[left_key]
        conflict = None
        if common:
            example_value = sorted(common, key=repr)[0]
            conflict = _intersection_conflict(
                example_value,
                conflict_maps["train"].get(left_key, {}).get(example_value, []),
                conflict_maps["dev"].get(left_key, {}).get(example_value, []),
            )
        intersections.append(
            {
                "dataset": dataset,
                "key": output_key,
                "left_split": "train",
                "right_split": "dev",
                "left_count": len(left_sets[left_key]),
                "right_count": len(right_sets[left_key]),
                "intersection_count": len(common),
                "status": status,
                "required": required,
                "conflict_example": _conflict_example_text(conflict),
                "conflict": conflict,
                "note": note,
            }
        )
    intersections.append(
        not_checked_intersection_row(
            dataset,
            "author_standard_test_content",
            left_split="train",
            right_split="test",
            note="author test file/partial content was not read; no standard-test intersection claim",
        )
    )
    required_intersection_failures = collect_required_intersection_failures(
        intersections,
        dataset,
    )
    author_record = derive_author_test_state(
        raw,
        author_artifact,
        manifest,
        dataset=dataset,
    )
    author_final_exists = author_record["current"]["final_path_present"]
    author_part_size = author_record["current"]["partial_bytes"]
    author_history_partial = author_record["partial_manifest_bytes"]
    author_conflict_codes = [item["code"] for item in author_record["conflicts"]]
    author_conflict_note = ",".join(author_conflict_codes) if author_conflict_codes else "none"
    current_source_refs = {
        split: sum(
            len(row.get("parameters", {}).get("source_images", []))
            for row in actual_rows_by_split[split]
        )
        for split in ("train", "dev")
    }
    expected_refs = EXPECTED_MOVING_SAMPLES * 2
    split_audit_rows = [
        {"dataset": dataset, "split": "train", "level": "samples", "expected": 8, "actual": len(actual_rows_by_split["train"]), "unit": "sample", "difference": len(actual_rows_by_split["train"]) - 8, "status": "PASS" if len(actual_rows_by_split["train"]) == 8 else "FAIL", "note": "specified sample_index 0..7"},
        {"dataset": dataset, "split": "dev", "level": "samples", "expected": 8, "actual": len(actual_rows_by_split["dev"]), "unit": "sample", "difference": len(actual_rows_by_split["dev"]) - 8, "status": "PASS" if len(actual_rows_by_split["dev"]) == 8 else "FAIL", "note": "specified sample_index 0..7"},
        {"dataset": dataset, "split": "train", "level": "windows", "expected": 8, "actual": len(actual_rows_by_split["train"]), "unit": "window", "difference": len(actual_rows_by_split["train"]) - 8, "status": "PASS" if len(actual_rows_by_split["train"]) == 8 else "FAIL", "note": "one A4 row/window per sample"},
        {"dataset": dataset, "split": "dev", "level": "windows", "expected": 8, "actual": len(actual_rows_by_split["dev"]), "unit": "window", "difference": len(actual_rows_by_split["dev"]) - 8, "status": "PASS" if len(actual_rows_by_split["dev"]) == 8 else "FAIL", "note": "one A4 row/window per sample"},
        {"dataset": dataset, "split": "train", "level": "window_frames", "expected": EXPECTED_MOVING_FRAMES, "actual": len(actual_rows_by_split["train"]) * 20, "unit": "frame", "difference": len(actual_rows_by_split["train"]) * 20 - EXPECTED_MOVING_FRAMES, "status": "PASS", "note": "8 x 20"},
        {"dataset": dataset, "split": "dev", "level": "window_frames", "expected": EXPECTED_MOVING_FRAMES, "actual": len(actual_rows_by_split["dev"]) * 20, "unit": "frame", "difference": len(actual_rows_by_split["dev"]) * 20 - EXPECTED_MOVING_FRAMES, "status": "PASS", "note": "8 x 20"},
        {"dataset": dataset, "split": "train", "level": "independent_trajectory_groups", "expected": 8, "actual": len(semantic["train"]["pair_trajectories"]), "unit": "group", "difference": len(semantic["train"]["pair_trajectories"]) - 8, "status": "PASS" if len(semantic["train"]["pair_trajectories"]) == 8 else "INFO", "note": "unordered trajectory pair groups actually used"},
        {"dataset": dataset, "split": "dev", "level": "independent_trajectory_groups", "expected": 8, "actual": len(semantic["dev"]["pair_trajectories"]), "unit": "group", "difference": len(semantic["dev"]["pair_trajectories"]) - 8, "status": "PASS" if len(semantic["dev"]["pair_trajectories"]) == 8 else "INFO", "note": "unordered trajectory pair groups actually used"},
        {"dataset": dataset, "split": "train", "level": "source_image_references", "expected": expected_refs, "actual": current_source_refs["train"], "unit": "reference", "difference": current_source_refs["train"] - expected_refs, "status": "PASS" if current_source_refs["train"] == expected_refs else "FAIL", "note": "2 source references per row; unique count reported in coverage"},
        {"dataset": dataset, "split": "dev", "level": "source_image_references", "expected": expected_refs, "actual": current_source_refs["dev"], "unit": "reference", "difference": current_source_refs["dev"] - expected_refs, "status": "PASS" if current_source_refs["dev"] == expected_refs else "FAIL", "note": "2 source references per row; unique count reported in coverage"},
        {"dataset": dataset, "split": "train", "level": "source_pool_unique_images", "expected": EXPECTED_MNIST_TRAIN_POOL, "actual": len(independent["digests"]["train"]), "unit": "image", "difference": len(independent["digests"]["train"]) - EXPECTED_MNIST_TRAIN_POOL, "status": "PASS" if len(independent["digests"]["train"]) == EXPECTED_MNIST_TRAIN_POOL else "FAIL", "note": "independently rebuilt from raw MNIST train pixel digests"},
        {"dataset": dataset, "split": "dev", "level": "source_pool_unique_images", "expected": EXPECTED_MNIST_DEV_POOL, "actual": len(independent["digests"]["dev"]), "unit": "image", "difference": len(independent["digests"]["dev"]) - EXPECTED_MNIST_DEV_POOL, "status": "PASS" if len(independent["digests"]["dev"]) == EXPECTED_MNIST_DEV_POOL else "FAIL", "note": "independently rebuilt from raw MNIST train pixel digests"},
        {"dataset": dataset, "split": "train", "level": "source_pool_indices", "expected": EXPECTED_MNIST_TRAIN_POOL, "actual": len(independent["indices"]["train"]), "unit": "index", "difference": len(independent["indices"]["train"]) - EXPECTED_MNIST_TRAIN_POOL, "status": "PASS" if len(independent["indices"]["train"]) == EXPECTED_MNIST_TRAIN_POOL else "FAIL", "note": "no duplicate pixel groups in this raw MNIST train source"},
        {"dataset": dataset, "split": "dev", "level": "source_pool_indices", "expected": EXPECTED_MNIST_DEV_POOL, "actual": len(independent["indices"]["dev"]), "unit": "index", "difference": len(independent["indices"]["dev"]) - EXPECTED_MNIST_DEV_POOL, "status": "PASS" if len(independent["indices"]["dev"]) == EXPECTED_MNIST_DEV_POOL else "FAIL", "note": "no duplicate pixel groups in this raw MNIST train source"},
        {
            "dataset": dataset,
            "split": "test",
            "level": "author_test_file",
            "expected": 1,
            "actual": 0,
            "unit": "file",
            "difference": -1,
            "status": author_record["sealed_state"],
            "note": (
                f"current state={author_record['state']}; content_verified=False; "
                f"sealed_established=False; conflicts={author_conflict_note}; "
                "author test file content is not read"
            ),
        },
        {
            "dataset": dataset,
            "split": "test",
            "level": "author_test_final_presence",
            "expected": 0,
            "actual": 1 if author_record["current"]["final_path_present"] else 0,
            "unit": "file",
            "difference": 1 if author_record["current"]["final_path_present"] else 0,
            "status": "CONFLICT" if author_record["current"]["final_path_present"] else "MATCH",
            "note": "historical manifest reports no complete author file; current presence is metadata only",
        },
        {
            "dataset": dataset,
            "split": "test",
            "level": "author_test_partial_presence",
            "expected": 1 if author_history_partial is not None else 0,
            "actual": 1 if author_record["current"]["partial_path_present"] else 0,
            "unit": "file",
            "difference": (1 if author_record["current"]["partial_path_present"] else 0)
            - (1 if author_history_partial is not None else 0),
            "status": "CONFLICT"
            if author_history_partial is not None and not author_record["current"]["partial_path_present"]
            else "MATCH",
            "note": "current .part presence versus historical manifest indicator",
        },
        {
            "dataset": dataset,
            "split": "test",
            "level": "author_test_partial_bytes",
            "expected": author_history_partial if author_history_partial is not None else "",
            "actual": author_part_size if author_part_size is not None else "",
            "unit": "byte",
            "difference": (
                author_part_size - author_history_partial
                if isinstance(author_part_size, int) and isinstance(author_history_partial, int)
                else ""
            ),
            "status": (
                "CONFLICT"
                if author_history_partial is not None
                and (
                    author_part_size is None
                    or author_part_size != author_history_partial
                )
                else "MATCH"
            ),
            "note": "current file size versus historical manifest partial bytes; content not read",
        },
    ]
    source_pool_expected_met = (
        independent["raw_images"] == EXPECTED_MNIST_RAW_COUNT
        and len(independent["digests"]["train"]) == EXPECTED_MNIST_TRAIN_POOL
        and len(independent["digests"]["dev"]) == EXPECTED_MNIST_DEV_POOL
    )
    coverage = {
        "raw_images": independent["raw_images"],
        "unique_images": independent["unique_images"],
        "train_pool": len(independent["digests"]["train"]),
        "dev_pool": len(independent["digests"]["dev"]),
        "expected_train_pool": EXPECTED_MNIST_TRAIN_POOL,
        "expected_dev_pool": EXPECTED_MNIST_DEV_POOL,
        "source_pool_complete": source_pool_expected_met,
        "used_unique_source_images": {
            "train": len(semantic["train"]["source_image_digests"]),
            "dev": len(semantic["dev"]["source_image_digests"]),
        },
        "used_source_image_references": sum(current_source_refs.values()),
        "used_source_pool_fraction": {
            "train": f"{len(semantic['train']['source_image_digests'])}/{EXPECTED_MNIST_TRAIN_POOL}",
            "dev": f"{len(semantic['dev']['source_image_digests'])}/{EXPECTED_MNIST_DEV_POOL}",
        },
        "author_standard_test": author_record,
    }
    author_test_note = (
        "B6 only stats author paths and reads the acquisition-manifest records; it does not read "
        "author/.part content. "
        f"current final_present={author_final_exists}, current partial_bytes={author_part_size}, "
        f"historical partial_bytes={author_history_partial}, state={author_record['state']}, "
        f"conflicts={author_conflict_note}, content_verified=False, sealed_established=False."
    )
    test_access = {
        "author_test_file_content_read": False,
        "author_test_partial_content_read": False,
        "author_test_final_present": author_final_exists,
        "author_test_final_bytes": author_record["current"]["final_bytes"],
        "author_test_partial_bytes": author_part_size,
        "author_test_historical_partial_bytes": author_history_partial,
        "author_test_state": author_record["state"],
        "author_test_sealed_state": author_record["sealed_state"],
        "author_test_conflicts": author_record["conflicts"],
        "author_test_content_verified": False,
        "author_test_sealed_established": False,
        "train_dev_rows_author_test_used": False,
        "note": author_test_note,
    }
    remaining_gaps = [
        {
            "dataset": dataset,
            "gap": "author Moving MNIST standard test file",
            "evidence": (
                f"manifest status={author_record['status']}; current final_present={author_final_exists}; "
                f"current partial_bytes={author_part_size}; historical partial_bytes={author_history_partial}; "
                f"state={author_record['state']}; conflicts={author_conflict_note}; "
                f"expected_bytes={author_record['expected_bytes']}; full_sha256={author_record['full_sha256']}; "
                "content_verified=False; sealed_established=False"
            ),
            "impact": (
                "No standard Moving MNIST test/split intersection claim is possible; "
                "test content is NOT_CHECKED and no sealing is inferred from mere file presence/size."
            ),
        },
        {
            "dataset": dataset,
            "gap": "source-pool coverage versus used samples",
            "evidence": f"full source pool {len(independent['digests']['train'])} train + {len(independent['digests']['dev'])} dev images; engineering rows use {len(semantic['train']['source_image_digests'])} + {len(semantic['dev']['source_image_digests'])} images",
            "impact": "The current evidence validates only the specified 8+8 sample-index scope, not a full-dataset model or formal D2/D3 split.",
        },
        {
            "dataset": dataset,
            "gap": "MNIST license record",
            "evidence": str(image_artifact.get("license")),
            "impact": "License text was not retrieved in the earlier acquisition; permission is not verified by this audit.",
        },
        {
            "dataset": dataset,
            "gap": "formal D2/D3 data freeze",
            "evidence": "Engineering evidence, 8+8 samples, 320 frames",
            "impact": "B6 engineering-sample pass does not freeze a later D2/D3 train/dev list; re-audit after expansion.",
        },
    ]
    sample_audit = {
        "expected_rows": 16,
        "actual_rows": len(split_rows),
        "train_rows": len(actual_rows_by_split["train"]),
        "dev_rows": len(actual_rows_by_split["dev"]),
        "train_windows": len(actual_rows_by_split["train"]),
        "dev_windows": len(actual_rows_by_split["dev"]),
        "train_window_frames": len(actual_rows_by_split["train"]) * 20,
        "dev_window_frames": len(actual_rows_by_split["dev"]) * 20,
        "expected_sample_indices": {"train": list(range(8)), "dev": list(range(8))},
        "arrays_shape_checked": True,
        "float32_tchw_hashes_checked": True,
        "full_expected_rows_match": True,
        "source_pool_rule": "SHA-256(B3-v1-source-pool|source-pool|<image_digest>)[0] % 5 == 0 -> dev else train",
        "source_pool_reference_match": source_pool_expected_met,
    }
    return {
        "dataset": dataset,
        "split_sha256": split_sha,
        "split_sha256_expected": expected_split_sha,
        "split_sha256_matches": split_sha_matches,
        "split_sha256_warning": (
            ""
            if split_sha_matches
            else "split.jsonl raw bytes differ from the first-day digest; semantic set/row/array audit continues"
        ),
        "verify": verify.as_dict() if verify is not None else None,
        "inputs": [
            input_record(dataset=dataset, label="evidence/data/derived/split.jsonl", path=evidence / "data" / "derived" / "split.jsonl"),
            input_record(dataset=dataset, label="evidence/sequences/train_sequences.npy", path=evidence / "sequences" / "train_sequences.npy"),
            input_record(dataset=dataset, label="evidence/sequences/dev_sequences.npy", path=evidence / "sequences" / "dev_sequences.npy"),
            input_record(dataset=dataset, label="raw/raw_manifest.json", path=raw / "raw_manifest.json"),
            input_record(dataset=dataset, label="raw/mnist/train-images-idx3-ubyte.gz", path=image_path),
            input_record(dataset=dataset, label="raw/mnist/train-labels-idx1-ubyte.gz", path=label_path),
            input_record(dataset=dataset, label="raw/mnist_test_seq.npy", path=raw / "mnist_test_seq.npy", note="size only; author content not read", read_sha=False),
            input_record(dataset=dataset, label="raw/mnist_test_seq.npy.part", path=raw / "mnist_test_seq.npy.part", note="size only; content not read", read_sha=False),
        ],
        "sample_audit": sample_audit,
        "coverage": coverage,
        "test_access": test_access,
        "remaining_gaps": remaining_gaps,
        "intersections": intersections,
        "required_intersection_failures": [
            failure.as_dict() for failure in required_intersection_failures
        ],
        "split_audit_rows": split_audit_rows,
        "author_record": author_record,
        "source_pool_summary": {
            "raw_images": independent["raw_images"],
            "unique_images": independent["unique_images"],
            "duplicate_index_count": independent["duplicate_index_count"],
            "train_pool_indices": len(independent["indices"]["train"]),
            "train_pool_digests": len(independent["digests"]["train"]),
            "dev_pool_indices": len(independent["indices"]["dev"]),
            "dev_pool_digests": len(independent["digests"]["dev"]),
            "image_file_sha256": image_sha,
            "image_file_md5": image_md5,
            "label_file_sha256": label_sha,
            "label_file_md5": label_md5,
        },
        "source_pool_full_sets": {
            "train_indices": sorted(independent["indices"]["train"]),
            "dev_indices": sorted(independent["indices"]["dev"]),
            "train_digests": sorted(independent["digests"]["train"]),
            "dev_digests": sorted(independent["digests"]["dev"]),
        },
        "source_pool_index_rows": independent["index_rows"],
        "used_source_rows": [
            {
                "row": row,
                "trajectory": row["parameters"].get("trajectory"),
                "trajectory_key": row["parameters"].get("trajectory_key"),
            }
            for row in split_rows
        ],
    }


# ---------------------------------------------------------------------------
# KTH independent source/selection/sample audit
# ---------------------------------------------------------------------------


_KTH_MEMBER_RE = re.compile(
    r"(?:^|/)?person(?P<person>\d{2})_(?P<action>[a-z]+)_d(?P<scenario>[1-4])_uncomp\.avi$"
)


def _member_key(name: str) -> str:
    match = _KTH_MEMBER_RE.search(name.replace("\\", "/"))
    if match is None:
        raise AuditFailure(
            "kth",
            "acquisition",
            "member_name",
            "personNN_action_dN_uncomp.avi",
            name,
            "acquisition member name is not a KTH AVI name",
        )
    return f"person{match.group('person')}_{match.group('action')}_d{match.group('scenario')}"


def derive_action_archive_inventory(
    archive_dir: Path,
    action_artifacts: Sequence[Mapping[str, Any]],
    *,
    dataset: str = "kth",
) -> dict[str, Any]:
    """Classify KTH action packages from directory stats plus trusted records.

    A directory entry is not acquisition: it counts only when a trusted action
    archive record exists and the current file length matches that record.
    Archive content is never re-read here, so content_verified remains false.
    """

    records: dict[str, Mapping[str, Any]] = {}
    for artifact in action_artifacts:
        if not isinstance(artifact, Mapping):
            continue
        action = artifact.get("action")
        if action in KTH_ACTIONS:
            if action in records:
                raise AuditFailure(
                    dataset,
                    "archive_inventory",
                    f"action_archive.{action}",
                    "one record per action",
                    "duplicate",
                    "acquisition has duplicate action archive records",
                )
            records[str(action)] = artifact
    try:
        entries = sorted(archive_dir.glob("*.zip")) if archive_dir.is_dir() else []
    except OSError as error:
        raise AuditFailure(
            dataset,
            "archive_inventory",
            "archives",
            "readable archives directory metadata",
            f"{type(error).__name__}: {error}",
            "could not list the action archive directory",
            file=archive_dir,
            reason=f"{type(error).__name__}: {error.strerror or error}",
            exception_type=type(error).__name__,
        ) from None
    expected_names = [f"{action}.zip" for action in KTH_ACTIONS]
    present_names = [path.name for path in entries]
    unexpected_names = sorted(name for name in present_names if name not in expected_names)
    inventory: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    for action in KTH_ACTIONS:
        name = f"{action}.zip"
        path = archive_dir / name
        directory_present = path.is_file()
        directory_bytes: int | None = None
        if directory_present:
            try:
                directory_bytes = path.stat().st_size
            except OSError as error:
                raise AuditFailure(
                    dataset,
                    "archive_inventory",
                    f"archives.{name}",
                    "readable file metadata",
                    f"{type(error).__name__}: {error}",
                    "could not stat an action archive",
                    file=path,
                    reason=f"{type(error).__name__}: {error.strerror or error}",
                    exception_type=type(error).__name__,
                ) from None
        record = records.get(action)
        record_present = record is not None
        record_bytes = record.get("bytes") if record is not None else None
        record_sha = record.get("sha256") if record is not None else None
        record_valid = (
            record_present
            and type(record_bytes) is int
            and record_bytes > 0
            and isinstance(record_sha, str)
            and len(record_sha) == 64
        )
        size_matches = (
            record_valid
            and directory_present
            and directory_bytes == record_bytes
        )
        acquired = bool(record_valid and directory_present and size_matches)
        if acquired:
            state = "acquired_record_size_match_content_unverified"
        elif not record_present and directory_present:
            state = "unrecorded_archive_file_not_acquired"
            anomalies.append(
                {
                    "code": "unrecorded_archive_file",
                    "action": action,
                    "file": f"archives/{name}",
                    "current_bytes": directory_bytes,
                    "message": (
                        "a named ZIP exists without a trusted acquisition record; "
                        "it is not counted as acquired"
                    ),
                }
            )
        elif record_present and not directory_present:
            state = "recorded_archive_missing"
            anomalies.append(
                {
                    "code": "recorded_archive_missing",
                    "action": action,
                    "file": f"archives/{name}",
                    "expected_bytes": record_bytes,
                    "message": "a trusted action archive record has no current file",
                }
            )
        elif record_present and directory_present and not size_matches:
            state = "recorded_archive_size_mismatch"
            anomalies.append(
                {
                    "code": "recorded_archive_size_mismatch",
                    "action": action,
                    "file": f"archives/{name}",
                    "expected_bytes": record_bytes,
                    "current_bytes": directory_bytes,
                    "message": "current archive length differs from its acquisition record",
                }
            )
        elif record_present and not record_valid:
            state = "acquisition_record_malformed"
            anomalies.append(
                {
                    "code": "acquisition_record_malformed",
                    "action": action,
                    "file": f"archives/{name}",
                    "message": "action archive record lacks a positive length and SHA-256",
                }
            )
        else:
            state = "not_acquired"
        if not directory_present and not record_present and not acquired:
            state = "not_acquired"
        inventory.append(
            {
                "action": action,
                "archive": name,
                "directory_present": directory_present,
                "directory_bytes": directory_bytes,
                "acquisition_record_present": record_present,
                "record_bytes": record_bytes,
                "record_sha256": record_sha,
                "record_valid": record_valid,
                "size_matches_record": bool(size_matches),
                "acquired": acquired,
                "content_verified": False,
                "state": state,
            }
        )
    for name in unexpected_names:
        anomalies.append(
            {
                "code": "unexpected_archive_file",
                "file": f"archives/{name}",
                "message": "ZIP name is not one of the six official action packages",
            }
        )
    acquired_count = sum(1 for item in inventory if item["acquired"])
    directory_present_count = sum(1 for item in inventory if item["directory_present"])
    record_count = sum(1 for item in inventory if item["acquisition_record_present"])
    return {
        "expected": len(KTH_ACTIONS),
        "expected_actions": list(KTH_ACTIONS),
        "expected_names": expected_names,
        "directory_present_expected_count": directory_present_count,
        "directory_present_names": present_names,
        "unexpected_present_names": unexpected_names,
        "acquisition_record_count": record_count,
        "acquired_count": acquired_count,
        "missing_count": len(KTH_ACTIONS) - acquired_count,
        "content_verified_count": 0,
        "content_verified": False,
        "acquired_complete": acquired_count == len(KTH_ACTIONS),
        "complete": False,
        "fraction": f"{acquired_count}/{len(KTH_ACTIONS)}",
        "archives": inventory,
        "anomalies": anomalies,
        "definition": (
            "acquired means a trusted acquisition record exists and the current file "
            "length matches it; archive content is NOT_READ/NOT_CHECKED"
        ),
    }


def validate_kth_acquisition(
    *,
    raw_base: Path,
    table: KthTableAudit,
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    raw = raw_base / "kth"
    acquisition_path = raw / "kth_acquisition.json"
    if not acquisition_path.is_file():
        raise AuditFailure(
            "kth",
            "acquisition",
            "path",
            "raw/kth_acquisition.json",
            "missing",
            "trusted acquisition manifest is required for source identity",
        )
    acquisition = read_json(
        acquisition_path,
        dataset="kth",
        field="acquisition",
    )
    if acquisition.get("schema") != "kth-acquisition-v1":
        raise AuditFailure(
            "kth",
            "acquisition",
            "schema",
            "kth-acquisition-v1",
            acquisition.get("schema"),
            "acquisition schema mismatch",
        )
    artifacts = acquisition.get("artifacts")
    if not isinstance(artifacts, list):
        raise AuditFailure(
            "kth",
            "acquisition",
            "artifacts",
            "list",
            type(artifacts).__name__,
            "acquisition artifacts are missing",
        )
    table_artifacts = [item for item in artifacts if isinstance(item, Mapping) and item.get("kind") == "sequence_table"]
    action_artifacts = [item for item in artifacts if isinstance(item, Mapping) and item.get("kind") == "action_archive"]
    if len(table_artifacts) != 1:
        raise AuditFailure(
            "kth",
            "acquisition",
            "sequence_table",
            "one sequence-table artifact",
            len(table_artifacts),
            "acquisition has an ambiguous/missing sequence-table record",
        )
    table_artifact = table_artifacts[0]
    table_path = raw / "00sequences.txt"
    if not table_path.is_file():
        raise AuditFailure(
            "kth",
            "acquisition",
            "00sequences.txt",
            "raw/00sequences.txt",
            "missing",
            "official segment table is absent",
        )
    table_sha = sha256_file(table_path)
    if table_artifact.get("sha256") != table_sha or table_artifact.get("bytes") != table_path.stat().st_size:
        raise AuditFailure(
            "kth",
            "acquisition",
            "sequence_table",
            {"bytes": table_artifact.get("bytes"), "sha256": table_artifact.get("sha256")},
            {"bytes": table_path.stat().st_size, "sha256": table_sha},
            "current segment table differs from the trusted acquisition record",
        )
    boxing_artifacts = [item for item in action_artifacts if item.get("action") == "boxing"]
    if len(boxing_artifacts) != 1:
        raise AuditFailure(
            "kth",
            "acquisition",
            "action_archive.boxing",
            "one archive record",
            len(boxing_artifacts),
            "the boxing archive record is ambiguous or absent",
        )
    boxing_artifact = boxing_artifacts[0]
    if not isinstance(boxing_artifact.get("sha256"), str) or len(boxing_artifact["sha256"]) != 64:
        raise AuditFailure(
            "kth",
            "acquisition",
            "action_archive.boxing.sha256",
            "64-hex SHA-256",
            boxing_artifact.get("sha256"),
            "archive digest is malformed",
        )
    if type(boxing_artifact.get("bytes")) is not int or boxing_artifact["bytes"] <= 0:
        raise AuditFailure(
            "kth",
            "acquisition",
            "action_archive.boxing.bytes",
            "positive integer",
            boxing_artifact.get("bytes"),
            "archive length is malformed",
        )
    archive_path = raw / "archives" / str(boxing_artifact.get("relative_path", "boxing.zip")).split("/")[-1]
    if not archive_path.is_file():
        raise AuditFailure(
            "kth",
            "acquisition",
            "archive",
            "raw/archives/boxing.zip",
            "missing",
            "acquired boxing archive is absent",
        )
    if archive_path.stat().st_size != boxing_artifact.get("bytes"):
        raise AuditFailure(
            "kth",
            "acquisition",
            "archive.bytes",
            boxing_artifact.get("bytes"),
            archive_path.stat().st_size,
            "boxing archive length differs from the acquisition record (content is not read)",
        )
    extractions = acquisition.get("extractions")
    if not isinstance(extractions, list):
        raise AuditFailure(
            "kth",
            "acquisition",
            "extractions",
            "list",
            type(extractions).__name__,
            "acquisition extractions are missing",
        )
    boxing_extractions = [
        item for item in extractions if isinstance(item, Mapping) and item.get("action") == "boxing"
    ]
    if len(boxing_extractions) != 1:
        raise AuditFailure(
            "kth",
            "acquisition",
            "extractions.boxing",
            "one boxing extraction",
            len(boxing_extractions),
            "boxing extraction record is ambiguous/absent",
        )
    extraction = boxing_extractions[0]
    if extraction.get("archive_sha256") != boxing_artifact.get("sha256"):
        raise AuditFailure(
            "kth",
            "acquisition",
            "extraction.archive_sha256",
            boxing_artifact.get("sha256"),
            extraction.get("archive_sha256"),
            "extraction is not bound to the original archive digest",
        )
    if extraction.get("archive_bytes") != boxing_artifact.get("bytes"):
        raise AuditFailure(
            "kth",
            "acquisition",
            "extraction.archive_bytes",
            boxing_artifact.get("bytes"),
            extraction.get("archive_bytes"),
            "extraction archive length differs from the acquisition record",
        )
    selected_source_keys = extraction.get("selected_source_keys")
    if not isinstance(selected_source_keys, list) or set(selected_source_keys) != set(KTH_SELECTED_KEYS):
        raise AuditFailure(
            "kth",
            "acquisition",
            "selected_source_keys",
            sorted(KTH_SELECTED_KEYS),
            selected_source_keys,
            "acquisition extraction does not match the four engineering sources",
        )
    records = extraction.get("extracted")
    if not isinstance(records, list):
        raise AuditFailure(
            "kth",
            "acquisition",
            "extracted",
            "list",
            type(records).__name__,
            "extracted member records are missing",
        )
    by_source: dict[str, Mapping[str, Any]] = {}
    sealed_test_metadata_count = 0
    for record in records:
        if not isinstance(record, Mapping):
            raise AuditFailure(
                "kth",
                "acquisition",
                "record",
                "member object",
                record,
                "malformed acquisition member record",
            )
        key = record.get("source_key")
        if not isinstance(key, str) or key not in table.files:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.source_key",
                "official table key",
                key,
                "acquisition member is not in the official table",
            )
        file = table.files[key]
        if _member_key(str(record.get("member_name", ""))) != key:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.member_name",
                key + "_uncomp.avi",
                record.get("member_name"),
                "acquisition member name is bound to another source key",
            )
        if record.get("filename") != file.filename:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.filename",
                file.filename,
                record.get("filename"),
                "acquisition member filename differs from the official table",
            )
        split = OFFICIAL_PERSON_TO_SPLIT[file.person]
        if record.get("split") != split:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.split",
                split,
                record.get("split"),
                "acquisition member split contradicts the official partition",
            )
        if split == "test":
            if record.get("extracted") or record.get("reused"):
                raise AuditFailure(
                    "kth",
                    "acquisition",
                    "sealed_test_member",
                    "metadata only",
                    record,
                    "sealed-test material must not be extracted/reused",
                )
            sealed_test_metadata_count += 1
            continue
        if split not in ("train", "dev"):
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.split",
                "train/dev",
                split,
                "unknown/acquisition split",
            )
        if key not in KTH_SELECTED_KEYS:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.source_key",
                sorted(KTH_SELECTED_KEYS),
                key,
                "acquisition contains a train/dev member outside the selected engineering four",
            )
        if not (record.get("extracted") is True or record.get("reused") is True):
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.extracted",
                "extracted=True or reused=True",
                {"extracted": record.get("extracted"), "reused": record.get("reused")},
                "train/dev acquisition record lacks valid extraction/reuse evidence",
            )
        if type(record.get("bytes")) is not int or record["bytes"] <= 0:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.bytes",
                "positive integer",
                record.get("bytes"),
                "acquisition member length is malformed",
            )
        if not isinstance(record.get("sha256"), str) or len(record["sha256"]) != 64:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.sha256",
                "64-hex SHA-256",
                record.get("sha256"),
                "acquisition member digest is malformed",
            )
        if key in by_source:
            raise AuditFailure(
                "kth",
                "acquisition",
                "record.source_key",
                "unique selected member",
                key,
                "duplicate acquisition member record",
            )
        by_source[key] = record
    if set(by_source) != set(KTH_SELECTED_KEYS):
        raise AuditFailure(
            "kth",
            "acquisition",
            "selected member records",
            sorted(KTH_SELECTED_KEYS),
            sorted(by_source),
            "acquisition lacks one or more selected source records",
        )
    current: dict[str, dict[str, Any]] = {}
    for key in KTH_SELECTED_KEYS:
        file = table.files[key]
        record = by_source[key]
        path = raw / "videos" / file.filename
        if not path.is_file():
            raise AuditFailure(
                "kth",
                "source_identity",
                f"{key}.path",
                file.filename,
                "missing",
                "current extracted video file is absent",
            )
        actual_bytes = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_bytes != record.get("bytes") or actual_sha != record.get("sha256"):
            raise AuditFailure(
                "kth",
                "source_identity",
                f"{key}.length_sha256",
                {"bytes": record.get("bytes"), "sha256": record.get("sha256")},
                {"bytes": actual_bytes, "sha256": actual_sha},
                "current AVI length or SHA-256 differs from the archive-bound acquisition member; "
                "the acquisition member is the original identity proof, not the current hash",
            )
        current[key] = {
            "source_key": key,
            "filename": file.filename,
            "bytes": actual_bytes,
            "sha256": actual_sha,
            "split": OFFICIAL_PERSON_TO_SPLIT[file.person],
            "person": file.person,
            "action": file.action,
            "scenario": file.scenario,
            "acquisition_extracted": record.get("extracted"),
            "acquisition_reused": record.get("reused"),
        }
    archive_dir = raw / "archives"
    present_archives = sorted(path.name for path in archive_dir.glob("*.zip")) if archive_dir.is_dir() else []
    archive_inventory = derive_action_archive_inventory(
        archive_dir,
        action_artifacts,
        dataset="kth",
    )
    return {
        "acquisition": acquisition,
        "archive_artifact": boxing_artifact,
        "archive_path_present": archive_path.is_file(),
        "archive_bytes": archive_path.stat().st_size,
        "archive_sha256": boxing_artifact.get("sha256"),
        "archive_sha256_source": "raw/kth_acquisition.json (archive content not re-read)",
        "archive_member_count": boxing_artifact.get("member_count"),
        "selected_source_records": current,
        "sealed_test_metadata_count": sealed_test_metadata_count,
        "sealed_test_members": extraction.get("sealed_test_members", []),
        "present_action_archives": present_archives,
        "acquired_action_archive_count": archive_inventory["acquired_count"],
        "action_archive_inventory": archive_inventory,
        "action_archive_content_verified": False,
        "license": acquisition.get("license"),
        "citation": acquisition.get("citation"),
        "source_page": acquisition.get("source_page"),
        "acquisition_path_sha256": sha256_file(acquisition_path),
    }


def _kth_expected_ids(
    window: Mapping[str, Any],
    table: KthTableAudit,
) -> dict[str, Any]:
    file = table.files[window["source_key"]]
    split = OFFICIAL_PERSON_TO_SPLIT[file.person]
    source_id = f"kth-{split}-person{file.person}_{file.action}_{file.scenario}"
    return {
        "split": split,
        "subject_id": f"person{file.person}",
        "group_id": f"kth-{split}-person{file.person}",
        "source_id": source_id,
        "sample_id": (
            f"{source_id}-seg{window['segment_index']:02d}-"
            f"s{window['window_start_0']:06d}"
        ),
    }


def _kth_row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    p = row.get("parameters", {})
    return (
        row.get("split"),
        p.get("source_key"),
        p.get("segment_index"),
        p.get("window_start_0based"),
    )


def audit_kth(
    *,
    modules: CodeModules,
    raw_base: Path,
    evidence_dir: Path,
    verify: VerifyResult | None,
    config_path: Path,
) -> dict[str, Any]:
    dataset = "kth"
    raw = raw_base / "kth"
    evidence = evidence_dir
    table_path = raw / "00sequences.txt"
    if not table_path.is_file():
        raise AuditFailure(
            dataset,
            "raw",
            "00sequences.txt",
            "raw/kth/00sequences.txt",
            "missing",
            "official KTH segment table is absent",
        )
    table = load_kth_table(table_path)
    config = validate_kth_subject_config(config_path, table)
    selection_path = evidence / "kth_selection.json"
    selection = read_json(
        selection_path,
        dataset=dataset,
        field="selection",
    )
    validate_kth_selection(selection, table)
    acquisition_info = validate_kth_acquisition(
        raw_base=raw_base,
        table=table,
        selection=selection,
    )
    split_rows, split_sha, _split_bytes = read_jsonl(
        evidence / "data" / "derived" / "split.jsonl",
        dataset=dataset,
        field="split",
    )
    validate_unique_ids_and_order(split_rows, dataset)
    validate_unique_sample_ids(split_rows, dataset)
    expected_split_sha = EXPECTED_SPLIT_SHA256[dataset]
    split_sha_matches = split_sha == expected_split_sha
    source_frame_counts: dict[str, int] = {}
    for row in split_rows:
        key = row.get("parameters", {}).get("source_key")
        frame_count = row.get("parameters", {}).get("source_frame_count")
        if key not in KTH_SELECTED_KEYS:
            raise AuditFailure(
                dataset,
                "sample",
                "parameters.source_key",
                sorted(KTH_SELECTED_KEYS),
                key,
                "row uses a source outside the selected four",
            )
        if type(frame_count) is not int or frame_count <= 0:
            raise AuditFailure(
                dataset,
                "sample",
                "parameters.source_frame_count",
                "positive integer",
                frame_count,
                "recorded source frame count is malformed",
            )
        if key in source_frame_counts and source_frame_counts[key] != frame_count:
            raise AuditFailure(
                dataset,
                "sample",
                "parameters.source_frame_count",
                source_frame_counts[key],
                frame_count,
                "rows disagree on the decoded source frame count",
            )
        source_frame_counts[key] = frame_count
    if set(source_frame_counts) != set(KTH_SELECTED_KEYS):
        raise AuditFailure(
            dataset,
            "sample",
            "source_frame_counts",
            sorted(KTH_SELECTED_KEYS),
            sorted(source_frame_counts),
            "not all selected sources have rows",
        )
    table_split = table_split_counts(table)
    selected_windows = selected_source_windows(
        table,
        decoded_frame_counts=source_frame_counts,
    )
    selected_issue_impact: list[dict[str, Any]] = []
    selected_keys_set = set(KTH_SELECTED_KEYS)
    for issue in table.issues:
        if issue.get("source_key") in selected_keys_set:
            selected_issue_impact.append(issue)
    out_of_range_selected = []
    for key in KTH_SELECTED_KEYS:
        file = table.files[key]
        for segment_index, segment in enumerate(file.segments):
            starts, reason, leftover = window_starts_for_segment(
                segment,
                decoded_frame_count=source_frame_counts[key],
            )
            if reason in ("out_of_range_segment", "reversed_segment"):
                out_of_range_selected.append(
                    {
                        "source_key": key,
                        "segment_index": segment_index,
                        "reason": reason,
                        "segment_start_0": segment.start_0,
                        "segment_end_0_exclusive": segment.end_0_exclusive,
                        "source_frame_count": source_frame_counts[key],
                    }
                )
    expected_keys = expected_selected_sample_keys(
        table,
        decoded_frame_counts=source_frame_counts,
    )
    audit_expected_keys(
        split_rows,
        expected_keys,
        _kth_row_key,
        dataset=dataset,
    )
    order = sample_expected_order(
        table,
        selection,
        decoded_frame_counts=source_frame_counts,
    )
    rows_by_key = {_kth_row_key(row): row for row in split_rows}
    for expected_window in order:
        expected_split = OFFICIAL_PERSON_TO_SPLIT[expected_window["person"]]
        key = (
            expected_split,
            expected_window["source_key"],
            expected_window["segment_index"],
            expected_window["window_start_0"],
        )
        expected_ids = _kth_expected_ids(expected_window, table)
        row = rows_by_key.get(key)
        if row is None:
            raise AuditFailure(
                dataset,
                "expected_set",
                "window_key",
                key,
                "missing",
                "expected window row is missing",
            )
        for field in ("sample_id", "source_id", "group_id", "subject_id"):
            if row.get(field) != expected_ids[field]:
                raise AuditFailure(
                    dataset,
                    "row",
                    field,
                    expected_ids[field],
                    row.get(field),
                    "row identifier differs from the official-table expected identifier",
                )
        parameters = row.get("parameters", {})
        if parameters.get("source_key") != expected_window["source_key"]:
            raise AuditFailure(
                dataset,
                "row",
                "parameters.source_key",
                expected_window["source_key"],
                parameters.get("source_key"),
                "row source key mismatch",
            )
        for field, expected_value in (
            ("person", expected_window["person"]),
            ("action", expected_window["action"]),
            ("scenario", expected_window["scenario"]),
            ("segment_index", expected_window["segment_index"]),
            ("segment_start_1based", expected_window["segment_start_1"]),
            ("segment_end_1based", expected_window["segment_end_1"]),
            ("window_start_0based", expected_window["window_start_0"]),
            ("window_end_0based_exclusive", expected_window["window_end_0_exclusive"]),
            ("origin", expected_window["origin"]),
        ):
            if parameters.get(field) != expected_value:
                raise AuditFailure(
                    dataset,
                    "window",
                    f"parameters.{field}",
                    expected_value,
                    parameters.get(field),
                    "KTH window metadata differs from the official table",
                )
        if parameters.get("frame_indices_absolute") != list(range(expected_window["window_start_0"], expected_window["window_start_0"] + 20)):
            raise AuditFailure(
                dataset,
                "window",
                "parameters.frame_indices_absolute",
                list(range(expected_window["window_start_0"], expected_window["window_start_0"] + 20)),
                parameters.get("frame_indices_absolute"),
                "absolute frame list is not the full 20-frame window",
            )
        if parameters.get("long_frame_ids") != list(range(expected_window["window_start_0"], expected_window["window_start_0"] + 10)):
            raise AuditFailure(
                dataset,
                "window",
                "parameters.long_frame_ids",
                list(range(expected_window["window_start_0"], expected_window["window_start_0"] + 10)),
                parameters.get("long_frame_ids"),
                "long input is not the first ten window frames",
            )
        if parameters.get("short_frame_ids") != list(range(expected_window["window_start_0"] + 8, expected_window["window_start_0"] + 10)):
            raise AuditFailure(
                dataset,
                "window",
                "parameters.short_frame_ids",
                list(range(expected_window["window_start_0"] + 8, expected_window["window_start_0"] + 10)),
                parameters.get("short_frame_ids"),
                "short input is not the last two long-input frames",
            )
        if parameters.get("target_frame_ids") != list(range(expected_window["window_start_0"] + 10, expected_window["window_start_0"] + 20)):
            raise AuditFailure(
                dataset,
                "window",
                "parameters.target_frame_ids",
                list(range(expected_window["window_start_0"] + 10, expected_window["window_start_0"] + 20)),
                parameters.get("target_frame_ids"),
                "target frames are not the ten frames after the long input",
            )
        source_record = acquisition_info["selected_source_records"][expected_window["source_key"]]
        if parameters.get("source_file_sha256") != source_record["sha256"]:
            raise AuditFailure(
                dataset,
                "source_identity",
                "parameters.source_file_sha256",
                source_record["sha256"],
                parameters.get("source_file_sha256"),
                "A4 source file SHA does not match the archive-bound acquisition member",
            )
        if parameters.get("source_file") != source_record["filename"]:
            raise AuditFailure(
                dataset,
                "source_identity",
                "parameters.source_file",
                source_record["filename"],
                parameters.get("source_file"),
                "A4 source filename differs from the acquired member",
            )
        segment_hash = parameters.get("segment_sha256")
        if not isinstance(segment_hash, str) or len(segment_hash) != 64:
            raise AuditFailure(
                dataset,
                "segment_hash",
                "parameters.segment_sha256",
                "64-hex segment hash from the accepted verify rebuild",
                segment_hash,
                "segment hash is missing/malformed",
            )
    for split in ("train", "dev"):
        values, shape = read_sequences(modules, evidence / "sequences" / f"{split}_sequences.npy")
        expected_count = sum(1 for window in order if OFFICIAL_PERSON_TO_SPLIT[window["person"]] == split)
        expected_shape = (expected_count, 20, 1, 64, 64)
        if shape != expected_shape:
            raise AuditFailure(
                dataset,
                "array",
                f"sequences.{split}",
                expected_shape,
                shape,
                "sequence shape differs from the expected count/20x1x64x64",
            )
        split_order = [
            window for window in order if OFFICIAL_PERSON_TO_SPLIT[window["person"]] == split
        ]
        for index, window in enumerate(split_order):
            row = rows_by_key[
                (
                    split,
                    window["source_key"],
                    window["segment_index"],
                    window["window_start_0"],
                )
            ]
            start = index * 20 * FRAME_PIXELS
            frames = values[start : start + 20 * FRAME_PIXELS]
            validate_window_row(
                row,
                frames,
                dataset=dataset,
                expected_dataset=KTH_DATASET,
                expected_fps=25.0,
                expected_preprocessing=KTH_PREPROCESSING_VERSION,
                expected_subject_null=False,
                expected_split=split,
                check_kth_padding=True,
            )
    split_order_rows = {
        split: [row for row in split_rows if row["split"] == split] for split in ("train", "dev")
    }
    source_index = sorted(
        acquisition_info["selected_source_records"].values(),
        key=lambda item: (0 if item["split"] == "train" else 1, item["person"], item["source_key"]),
    )
    per_person: dict[str, dict[str, Any]] = {}
    for source in source_index:
        key = source["source_key"]
        windows = selected_windows[key]
        person = source["person"]
        if person not in per_person:
            per_person[person] = {
                "person": person,
                "split": source["split"],
                "row_count": 0,
                "window_count": 0,
                "videos": {},
            }
        per_person[person]["row_count"] += len(windows)
        per_person[person]["window_count"] += len(windows)
        per_person[person]["videos"].setdefault(
            (source["action"], source["scenario"]),
            {
                "action": source["action"],
                "scenario": source["scenario"],
                "video": source["filename"],
                "segments": len(table.files[key].segments),
                "windows": len(windows),
                "source_sha256": source["sha256"],
            },
        )
    expected_person_windows = {
        "11": 15,
        "12": 27,
        "19": 16,
        "20": 17,
    }
    for person, expected in expected_person_windows.items():
        actual = per_person.get(person, {}).get("window_count", 0)
        if actual != expected:
            raise AuditFailure(
                dataset,
                "expected_counts",
                f"person{person}.windows",
                expected,
                actual,
                "per-person window count differs from the official-table reference",
            )
    if len(split_order_rows["train"]) != EXPECTED_KTH_TRAIN_WINDOWS or len(split_order_rows["dev"]) != EXPECTED_KTH_DEV_WINDOWS:
        raise AuditFailure(
            dataset,
            "expected_counts",
            "split.windows",
            {"train": EXPECTED_KTH_TRAIN_WINDOWS, "dev": EXPECTED_KTH_DEV_WINDOWS},
            {"train": len(split_order_rows["train"]), "dev": len(split_order_rows["dev"])},
            "split window counts differ from the official-table reference",
        )
    person_sets = {
        split: {row["subject_id"] for row in split_order_rows[split]} for split in ("train", "dev")
    }
    source_sets = {
        split: {row["parameters"]["source_file_sha256"] for row in split_order_rows[split]}
        for split in ("train", "dev")
    }
    segment_sets = {
        split: {row["parameters"]["segment_sha256"] for row in split_order_rows[split]}
        for split in ("train", "dev")
    }
    window_sets = {
        split: {row["source_sha256"] for row in split_order_rows[split]}
        for split in ("train", "dev")
    }
    kth_conflict_maps = _kth_conflict_maps(split_rows)
    intersection_specs = (
        ("person", person_sets, "subject/person level"),
        ("source_video_sha256", source_sets, "source AVI byte SHA-256"),
        (
            "full_segment_pixel_sha256",
            segment_sets,
            "segment hashes recorded by the accepted B4-v2 verify rebuild",
        ),
        ("full_window_pixel_sha256", window_sets, "full 20-frame rendered window sha256"),
    )
    intersections = []
    for key, set_pair, note in intersection_specs:
        common = set_pair["train"] & set_pair["dev"]
        conflict = None
        if common:
            example_value = sorted(common)[0]
            conflict = _intersection_conflict(
                example_value,
                kth_conflict_maps["train"].get(key, {}).get(example_value, []),
                kth_conflict_maps["dev"].get(key, {}).get(example_value, []),
            )
        intersections.append(
            {
                "dataset": dataset,
                "key": key,
                "left_split": "train",
                "right_split": "dev",
                "left_count": len(set_pair["train"]),
                "right_count": len(set_pair["dev"]),
                "intersection_count": len(common),
                "status": "REQUIRED_ZERO",
                "required": True,
                "conflict_example": _conflict_example_text(conflict),
                "conflict": conflict,
                "note": note,
            }
        )
    # Test metadata is known, but no test row/video/archive content is opened or audited.
    test_people = set(OFFICIAL_SUBJECTS["test"])
    intersections.append(
        {
            "dataset": dataset,
            "key": "official_person_metadata",
            "left_split": "train",
            "right_split": "test",
            "left_count": len(set(OFFICIAL_SUBJECTS["train"])),
            "right_count": len(test_people),
            "intersection_count": len(set(OFFICIAL_SUBJECTS["train"]) & test_people),
            "status": "KNOWN_METADATA",
            "required": False,
            "conflict_example": "",
            "conflict": None,
            "note": "official partition metadata; no test content implied",
        }
    )
    for key, note in (
        ("sealed_test_video_content", "no sealed-test AVI was opened; test content intersection is NOT_CHECKED"),
        ("sealed_test_segment_pixel_content", "no sealed-test segment pixels read; NOT_CHECKED"),
        ("sealed_test_window_pixel_content", "no sealed-test window pixels read; NOT_CHECKED"),
    ):
        intersections.append(
            not_checked_intersection_row(
                dataset,
                key,
                left_split="dev",
                right_split="test",
                note=note,
            )
        )
    required_intersection_failures = collect_required_intersection_failures(
        intersections,
        dataset,
    )
    issue_totals = table_issue_counts(table)
    boxing_train_dev_expected = sum(
        1
        for file in table.files.values()
        if file.action == "boxing" and OFFICIAL_PERSON_TO_SPLIT[file.person] in ("train", "dev")
    )
    acquired_action_archive_count = acquisition_info["acquired_action_archive_count"]
    action_inventory = acquisition_info["action_archive_inventory"]
    selected_source_count = len(source_index)
    test_files = [file for file in table.files.values() if OFFICIAL_PERSON_TO_SPLIT[file.person] == "test"]
    test_metadata = {
        "people": list(OFFICIAL_SUBJECTS["test"]),
        "row_count": len(test_files),
        "file_count": len(test_files),
        "segment_count": sum(len(file.segments) for file in test_files),
        "missing_media_rows": [file.source_key for file in test_files if file.missing_media],
        "content_accessed": False,
        "policy": "metadata only; no test video or archive member opened/decoded",
    }
    if len(test_files) != 216 or sum(len(file.segments) for file in test_files) != 863:
        raise AuditFailure(
            dataset,
            "coverage",
            "test_metadata",
            {"files": 216, "segments": 863},
            {"files": len(test_files), "segments": sum(len(file.segments) for file in test_files)},
            "test metadata counts differ from the official table recomputation",
        )
    table_missing_media = [file for file in table.files.values() if file.missing_media]
    table_missing_media_by_split = {
        split: [
            file.source_key
            for file in table.files.values()
            if file.missing_media and OFFICIAL_PERSON_TO_SPLIT[file.person] == split
        ]
        for split in ("train", "dev", "test")
    }
    train_dev_files = [
        file
        for file in table.files.values()
        if OFFICIAL_PERSON_TO_SPLIT[file.person] in ("train", "dev")
    ]
    train_dev_missing_media = [
        file for file in train_dev_files if file.missing_media
    ]
    boxing_train_dev_files = [
        file
        for file in train_dev_files
        if file.action == "boxing"
    ]
    source_rows = [
        {
            "source_key": source["source_key"],
            "split": source["split"],
            "person": source["person"],
            "action": source["action"],
            "scenario": source["scenario"],
            "filename": source["filename"],
            "source_sha256": source["sha256"],
            "source_bytes": source["bytes"],
            "segments": len(table.files[source["source_key"]].segments),
            "windows": len(selected_windows[source["source_key"]]),
            "acquisition_extracted": source["acquisition_extracted"],
            "acquisition_reused": source["acquisition_reused"],
        }
        for source in source_index
    ]
    person_rows = []
    for person, info in sorted(per_person.items()):
        for video in info["videos"].values():
            person_rows.append(
                {
                    "person": person,
                    "split": info["split"],
                    "action": video["action"],
                    "scenario": video["scenario"],
                    "videos": 1,
                    "segments": video["segments"],
                    "windows": video["windows"],
                    "source_sha256": video["source_sha256"],
                }
            )
    split_audit_rows = []
    for split in ("train", "dev", "test"):
        counts = table_split[split]
        expected_people = len(OFFICIAL_SUBJECTS[split])
        expected_rows = 192 if split in ("train", "dev") else 216
        expected_missing_media = 1 if split == "train" else 0
        expected_with_media = expected_rows - expected_missing_media
        expected_segments = {"train": 760, "dev": 768, "test": 863}[split]
        missing_media_count = len(table_missing_media_by_split[split])
        split_audit_rows.extend(
            [
                {
                    "dataset": dataset,
                    "split": split,
                    "level": "official_people",
                    "expected": expected_people,
                    "actual": counts["people"],
                    "unit": "person",
                    "difference": counts["people"] - expected_people,
                    "status": "PASS" if counts["people"] == expected_people else "FAIL",
                    "note": "official 8/8/9 subject partition",
                },
                {
                    "dataset": dataset,
                    "split": split,
                    "level": "official_table_rows_all_actions",
                    "expected": expected_rows,
                    "actual": counts["rows_all_actions"],
                    "unit": "table_row",
                    "difference": counts["rows_all_actions"] - expected_rows,
                    "status": "PASS" if counts["rows_all_actions"] == expected_rows else "FAIL",
                    "note": "official table rows, not verified existing videos; 600 total, one missing-media row",
                },
                {
                    "dataset": dataset,
                    "split": split,
                    "level": "official_table_rows_with_media",
                    "expected": expected_with_media,
                    "actual": counts["rows_all_actions"] - missing_media_count,
                    "unit": "table_row",
                    "difference": (counts["rows_all_actions"] - missing_media_count) - expected_with_media,
                    "status": "PASS"
                    if (counts["rows_all_actions"] - missing_media_count) == expected_with_media
                    else "FAIL",
                    "note": "table rows with annotated segments; missing-media rows are not counted as existing videos",
                },
                {
                    "dataset": dataset,
                    "split": split,
                    "level": "official_table_missing_media_rows",
                    "expected": expected_missing_media,
                    "actual": missing_media_count,
                    "unit": "table_row",
                    "difference": missing_media_count - expected_missing_media,
                    "status": "PASS" if missing_media_count == expected_missing_media else "FAIL",
                    "note": "known missing-media rows: " + (",".join(table_missing_media_by_split[split]) or "none"),
                },
                {
                    "dataset": dataset,
                    "split": split,
                    "level": "official_segments_all_actions",
                    "expected": expected_segments,
                    "actual": counts["segments_all_actions"],
                    "unit": "segment",
                    "difference": counts["segments_all_actions"] - expected_segments,
                    "status": "PASS" if counts["segments_all_actions"] == expected_segments else "FAIL",
                    "note": "2391 total official segments recomputed from table",
                },
            ]
        )
    split_audit_rows.extend(
        [
            {
                "dataset": dataset,
                "split": "train+dev",
                "level": "official_train_dev_planned_table_rows",
                "expected": 384,
                "actual": len(train_dev_files),
                "unit": "table_row",
                "difference": len(train_dev_files) - 384,
                "status": "PASS" if len(train_dev_files) == 384 else "FAIL",
                "note": "planned train/dev source rows; includes the known missing-media row",
            },
            {
                "dataset": dataset,
                "split": "train+dev",
                "level": "official_train_dev_table_rows_with_media",
                "expected": 383,
                "actual": len(train_dev_files) - len(train_dev_missing_media),
                "unit": "table_row",
                "difference": (len(train_dev_files) - len(train_dev_missing_media)) - 383,
                "status": "PASS" if len(train_dev_files) - len(train_dev_missing_media) == 383 else "FAIL",
                "note": "planned denominator remains 384; one missing-media row is not an existing video",
            },
            {
                "dataset": dataset,
                "split": "train+dev",
                "level": "official_train_dev_missing_media_rows",
                "expected": 1,
                "actual": len(train_dev_missing_media),
                "unit": "table_row",
                "difference": len(train_dev_missing_media) - 1,
                "status": "PASS" if len(train_dev_missing_media) == 1 else "FAIL",
                "note": "known: " + (",".join(file.source_key for file in train_dev_missing_media) or "none"),
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "selected_sources",
                "expected": 2,
                "actual": len([source for source in source_index if source["split"] == "train"]),
                "unit": "source_video",
                "difference": len([source for source in source_index if source["split"] == "train"]) - 2,
                "status": "PASS" if len([source for source in source_index if source["split"] == "train"]) == 2 else "FAIL",
                "note": "person11/person12 boxing d1",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "selected_sources",
                "expected": 2,
                "actual": len([source for source in source_index if source["split"] == "dev"]),
                "unit": "source_video",
                "difference": len([source for source in source_index if source["split"] == "dev"]) - 2,
                "status": "PASS" if len([source for source in source_index if source["split"] == "dev"]) == 2 else "FAIL",
                "note": "person19/person20 boxing d1",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "selected_rows",
                "expected": EXPECTED_KTH_TRAIN_WINDOWS,
                "actual": len(split_order_rows["train"]),
                "unit": "row",
                "difference": len(split_order_rows["train"]) - EXPECTED_KTH_TRAIN_WINDOWS,
                "status": "PASS" if len(split_order_rows["train"]) == EXPECTED_KTH_TRAIN_WINDOWS else "FAIL",
                "note": "one A4 row per selected window",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "selected_rows",
                "expected": EXPECTED_KTH_DEV_WINDOWS,
                "actual": len(split_order_rows["dev"]),
                "unit": "row",
                "difference": len(split_order_rows["dev"]) - EXPECTED_KTH_DEV_WINDOWS,
                "status": "PASS" if len(split_order_rows["dev"]) == EXPECTED_KTH_DEV_WINDOWS else "FAIL",
                "note": "one A4 row per selected window",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "independent_person_groups",
                "expected": 2,
                "actual": len(person_sets["train"]),
                "unit": "person",
                "difference": len(person_sets["train"]) - 2,
                "status": "PASS" if len(person_sets["train"]) == 2 else "FAIL",
                "note": "person11 and person12",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "independent_person_groups",
                "expected": 2,
                "actual": len(person_sets["dev"]),
                "unit": "person",
                "difference": len(person_sets["dev"]) - 2,
                "status": "PASS" if len(person_sets["dev"]) == 2 else "FAIL",
                "note": "person19 and person20",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "independent_source_groups",
                "expected": 2,
                "actual": len(source_sets["train"]),
                "unit": "source_video",
                "difference": len(source_sets["train"]) - 2,
                "status": "PASS" if len(source_sets["train"]) == 2 else "FAIL",
                "note": "two independent AVI byte identities",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "independent_source_groups",
                "expected": 2,
                "actual": len(source_sets["dev"]),
                "unit": "source_video",
                "difference": len(source_sets["dev"]) - 2,
                "status": "PASS" if len(source_sets["dev"]) == 2 else "FAIL",
                "note": "two independent AVI byte identities",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "selected_segments",
                "expected": 8,
                "actual": sum(len(table.files[source["source_key"]].segments) for source in source_index if source["split"] == "train"),
                "unit": "segment",
                "difference": 0,
                "status": "PASS" if sum(len(table.files[source["source_key"]].segments) for source in source_index if source["split"] == "train") == 8 else "FAIL",
                "note": "four annotated segments per selected train source",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "selected_segments",
                "expected": 8,
                "actual": sum(len(table.files[source["source_key"]].segments) for source in source_index if source["split"] == "dev"),
                "unit": "segment",
                "difference": 0,
                "status": "PASS" if sum(len(table.files[source["source_key"]].segments) for source in source_index if source["split"] == "dev") == 8 else "FAIL",
                "note": "four annotated segments per selected dev source",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "selected_windows",
                "expected": EXPECTED_KTH_TRAIN_WINDOWS,
                "actual": len(split_order_rows["train"]),
                "unit": "window",
                "difference": len(split_order_rows["train"]) - EXPECTED_KTH_TRAIN_WINDOWS,
                "status": "PASS" if len(split_order_rows["train"]) == EXPECTED_KTH_TRAIN_WINDOWS else "FAIL",
                "note": "42 = 15+27",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "selected_windows",
                "expected": EXPECTED_KTH_DEV_WINDOWS,
                "actual": len(split_order_rows["dev"]),
                "unit": "window",
                "difference": len(split_order_rows["dev"]) - EXPECTED_KTH_DEV_WINDOWS,
                "status": "PASS" if len(split_order_rows["dev"]) == EXPECTED_KTH_DEV_WINDOWS else "FAIL",
                "note": "33 = 16+17",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "selected_window_frames",
                "expected": EXPECTED_KTH_TRAIN_WINDOWS * 20,
                "actual": len(split_order_rows["train"]) * 20,
                "unit": "frame",
                "difference": len(split_order_rows["train"]) * 20 - EXPECTED_KTH_TRAIN_WINDOWS * 20,
                "status": "PASS",
                "note": "42 x 20",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "selected_window_frames",
                "expected": EXPECTED_KTH_DEV_WINDOWS * 20,
                "actual": len(split_order_rows["dev"]) * 20,
                "unit": "frame",
                "difference": len(split_order_rows["dev"]) * 20 - EXPECTED_KTH_DEV_WINDOWS * 20,
                "status": "PASS",
                "note": "33 x 20",
            },
            {
                "dataset": dataset,
                "split": "train",
                "level": "boxing_sources_in_train_dev_inventory",
                "expected": 32,
                "actual": len([source for source in source_index if source["split"] == "train"]),
                "unit": "source_file",
                "difference": len([source for source in source_index if source["split"] == "train"]) - 32,
                "status": "PARTIAL",
                "note": "boxing train/dev inventory; selected subset is the two train sources",
            },
            {
                "dataset": dataset,
                "split": "dev",
                "level": "boxing_sources_in_train_dev_inventory",
                "expected": 32,
                "actual": len([source for source in source_index if source["split"] == "dev"]),
                "unit": "source_file",
                "difference": len([source for source in source_index if source["split"] == "dev"]) - 32,
                "status": "PARTIAL",
                "note": "boxing train/dev inventory; selected subset is the two dev sources",
            },
            {
                "dataset": dataset,
                "split": "train+dev",
                "level": "boxing_train_dev_source_inventory",
                "expected": 64,
                "actual": selected_source_count,
                "unit": "source_file",
                "difference": selected_source_count - 64,
                "status": "PARTIAL",
                "note": "selected four of 64 boxing train/dev planned sources",
            },
            {
                "dataset": dataset,
                "split": "all",
                "level": "action_archive_records",
                "expected": 6,
                "actual": action_inventory["acquisition_record_count"],
                "unit": "archive_record",
                "difference": action_inventory["acquisition_record_count"] - 6,
                "status": "PARTIAL",
                "note": "trusted acquisition records only; all six action packages are expected",
            },
            {
                "dataset": dataset,
                "split": "all",
                "level": "action_archive_directory_present",
                "expected": 6,
                "actual": action_inventory["directory_present_expected_count"],
                "unit": "archive_file",
                "difference": action_inventory["directory_present_expected_count"] - 6,
                "status": "PARTIAL",
                "note": "same-named directory entries are metadata only and are not acquisition proof",
            },
            {
                "dataset": dataset,
                "split": "all",
                "level": "acquired_action_archives",
                "expected": 6,
                "actual": acquired_action_archive_count,
                "unit": "archive",
                "difference": acquired_action_archive_count - 6,
                "status": "PARTIAL",
                "note": "acquired = trusted record and matching file size; archive content NOT_CHECKED",
            },
            {
                "dataset": dataset,
                "split": "all",
                "level": "action_archive_content_verified",
                "expected": 6,
                "actual": action_inventory["content_verified_count"],
                "unit": "archive",
                "difference": action_inventory["content_verified_count"] - 6,
                "status": "NOT_CHECKED",
                "note": "archive content is deliberately not re-read/decrypted/unpacked",
            },
            {
                "dataset": dataset,
                "split": "all",
                "level": "action_archive_metadata_anomalies",
                "expected": 0,
                "actual": len(action_inventory["anomalies"]),
                "unit": "anomaly",
                "difference": len(action_inventory["anomalies"]),
                "status": "CONFLICT" if action_inventory["anomalies"] else "PASS",
                "note": "unrecorded named ZIPs/other anomalies never increase the acquired count",
            },
        ]
    )
    split_audit_rows.append(
        {
            "dataset": dataset,
            "split": "test",
            "level": "sealed_test_people_metadata",
            "expected": 9,
            "actual": len(test_metadata["people"]),
            "unit": "person",
            "difference": 0,
            "status": "METADATA_ONLY",
            "note": "no test video/archive member read",
        }
    )
    coverage = {
        "official_people": 25,
        "train_people": 8,
        "dev_people": 8,
        "test_people": 9,
        "official_table_rows": table.row_count,
        "official_table_rows_with_media": table.row_count - len(table_missing_media),
        "official_table_missing_media_rows": len(table_missing_media),
        "official_table_missing_media_keys": sorted(file.source_key for file in table_missing_media),
        "official_segments": table.segment_count,
        "official_table_rows_by_split": {split: table_split[split]["rows_all_actions"] for split in ("train", "dev", "test")},
        "official_table_rows_with_media_by_split": {
            split: table_split[split]["rows_all_actions"] - len(table_missing_media_by_split[split])
            for split in ("train", "dev", "test")
        },
        "official_table_missing_media_by_split": {
            split: table_missing_media_by_split[split] for split in ("train", "dev", "test")
        },
        "official_segments_by_split": {split: table_split[split]["segments_all_actions"] for split in ("train", "dev", "test")},
        "train_dev_planned_source_rows": len(train_dev_files),
        "train_dev_table_rows_with_media": len(train_dev_files) - len(train_dev_missing_media),
        "train_dev_missing_media_rows": len(train_dev_missing_media),
        "train_dev_missing_media_keys": sorted(file.source_key for file in train_dev_missing_media),
        "test_planned_source_rows": len(test_files),
        "test_table_rows_with_media": len(test_files) - len(table_missing_media_by_split["test"]),
        "test_missing_media_rows": len(table_missing_media_by_split["test"]),
        "boxing_train_dev_planned_source_rows": len(boxing_train_dev_files),
        "boxing_train_dev_missing_media_rows": sum(1 for file in boxing_train_dev_files if file.missing_media),
        "selected_source_keys": list(KTH_SELECTED_KEYS),
        "selected_source_count": selected_source_count,
        "selected_source_capacity": f"{selected_source_count}/{len(KTH_SELECTED_KEYS)} explicit selection",
        "boxing_train_dev_expected_sources": boxing_train_dev_expected,
        "boxing_train_dev_available_sources": selected_source_count,
        "boxing_train_dev_source_fraction": f"{selected_source_count}/{boxing_train_dev_expected}",
        "train_dev_all_action_expected_sources": len(train_dev_files),
        "train_dev_all_action_available_sources": selected_source_count,
        "train_dev_all_action_source_fraction": f"{selected_source_count}/{len(train_dev_files)}",
        "acquired_action_archives": acquired_action_archive_count,
        "action_archive_fraction": f"{acquired_action_archive_count}/{len(KTH_ACTIONS)}",
        "action_archive_recorded_count": action_inventory["acquisition_record_count"],
        "action_archive_directory_present_count": action_inventory["directory_present_expected_count"],
        "action_archive_missing_count": action_inventory["missing_count"],
        "action_archive_content_verified_count": action_inventory["content_verified_count"],
        "action_archive_complete": action_inventory["complete"],
        "action_archive_content_verified": action_inventory["content_verified"],
        "action_archive_anomalies": action_inventory["anomalies"],
        "action_archive_inventory": action_inventory,
        "table_metadata_issue_counts": issue_totals,
        "table_metadata_issue_counts_by_split": {
            split: sum(
                1
                for issue in table.issues
                if issue.get("source_key") in table.files
                and OFFICIAL_PERSON_TO_SPLIT[table.files[issue["source_key"]].person] == split
            )
            for split in ("train", "dev", "test")
        },
        "selected_issue_impact": selected_issue_impact,
        "selected_out_of_range_or_reversed": out_of_range_selected,
        "selected_metadata_gap_overlap_short": selected_issue_impact,
        "test_metadata": test_metadata,
        "source_records_from_acquisition": source_rows,
        "source_video_sha256_from_acquisition": {
            key: record["sha256"] for key, record in acquisition_info["selected_source_records"].items()
        },
    }
    test_access = {
        "sealed_test_video_opened": False,
        "sealed_test_zip_member_opened": False,
        "sealed_test_archive_content_read": False,
        "test_people_metadata_read": True,
        "test_row_count_in_a4": 0,
        "note": "KTH test subjects were read only as official raw table metadata: persons, filenames, and segment metadata. No test AVI or test archive member was opened/decoded/extracted; test intersections are NOT_CHECKED.",
    }
    remaining_gaps = [
        {
            "dataset": dataset,
            "gap": "train/dev planned sources versus media presence",
            "evidence": (
                f"planned={len(train_dev_files)}, with_media={len(train_dev_files) - len(train_dev_missing_media)}, "
                f"missing={len(train_dev_missing_media)}: "
                f"{','.join(file.source_key for file in train_dev_missing_media) or 'none'}; "
                "600 table rows include 1 missing-media row"
            ),
            "impact": "The 384 planned denominator is retained; missing-media rows are not counted as existing videos.",
        },
        {
            "dataset": dataset,
            "gap": "boxing train/dev source inventory",
            "evidence": (
                f"{coverage['boxing_train_dev_source_fraction']} boxing train/dev selected/planned sources "
                f"({len(source_index)} selected; {boxing_train_dev_expected} planned); "
                f"train/dev all actions {coverage['train_dev_all_action_source_fraction']}"
            ),
            "impact": "Engineering-window verification covers only the explicit four selected sources; no full action-inventory or formal training/development claim.",
        },
        {
            "dataset": dataset,
            "gap": "acquired action archives",
            "evidence": (
                f"acquired={action_inventory['acquired_count']}/6, records={action_inventory['acquisition_record_count']}, "
                f"directory_present={action_inventory['directory_present_expected_count']}, "
                f"content_verified={action_inventory['content_verified_count']}, "
                f"anomalies={len(action_inventory['anomalies'])}; "
                f"missing={action_inventory['missing_count']}"
            ),
            "impact": "Other KTH actions are not auditable from local evidence; named or empty ZIPs never increase acquired count; archive content remains NOT_CHECKED.",
        },
        {
            "dataset": dataset,
            "gap": "sealed-test content",
            "evidence": (
                f"test people={len(test_metadata['people'])}, test table rows={test_metadata['row_count']}, "
                f"test segments={test_metadata['segment_count']}; no test video/archive member opened"
            ),
            "impact": "Test-content intersections are NOT_CHECKED, not zero.",
        },
        {
            "dataset": dataset,
            "gap": "formal D2/D3 list freeze",
            "evidence": "B4-v2 engineering evidence (4 sources, 16 segments, 42+33 windows)",
            "impact": "B6 engineering-sample pass does not freeze later formal D2/D3 train/dev lists; re-audit after expansion.",
        },
        {
            "dataset": dataset,
            "gap": "table metadata anomalies",
            "evidence": f"full table issues={issue_totals}; selected-source issues={len(selected_issue_impact)}",
            "impact": "Full-table metadata anomalies remain upstream; the selected four do not inherit them in this engineering sample.",
        },
    ]
    input_records = [
        input_record(dataset=dataset, label="evidence/data/derived/split.jsonl", path=evidence / "data" / "derived" / "split.jsonl"),
        input_record(dataset=dataset, label="evidence/sequences/train_sequences.npy", path=evidence / "sequences" / "train_sequences.npy"),
        input_record(dataset=dataset, label="evidence/sequences/dev_sequences.npy", path=evidence / "sequences" / "dev_sequences.npy"),
        input_record(dataset=dataset, label="raw/00sequences.txt", path=table_path),
        input_record(dataset=dataset, label="raw/kth_acquisition.json", path=raw / "kth_acquisition.json"),
        input_record(dataset=dataset, label="evidence/kth_selection.json", path=selection_path),
        input_record(dataset=dataset, label="raw/archives/boxing.zip", path=raw / "archives" / "boxing.zip", note="size only; archive content not re-read", read_sha=False),
        {
            "dataset": dataset,
            "input": "raw/archives/boxing.zip (acquisition-recorded digest, not recomputed)",
            "exists": True,
            "bytes": acquisition_info["archive_bytes"],
            "sha256": acquisition_info["archive_sha256"],
            "note": "from raw/kth_acquisition.json; archive content not read by B6",
        },
    ]
    for key in KTH_SELECTED_KEYS:
        file = table.files[key]
        input_records.append(
            input_record(
                dataset=dataset,
                label=f"raw/videos/{file.filename}",
                path=raw / "videos" / file.filename,
            )
        )
    return {
        "dataset": dataset,
        "split_sha256": split_sha,
        "split_sha256_expected": expected_split_sha,
        "split_sha256_matches": split_sha_matches,
        "split_sha256_warning": (
            ""
            if split_sha_matches
            else "split.jsonl raw bytes differ from the first-day digest; semantic set/row/array audit continues"
        ),
        "verify": verify.as_dict() if verify is not None else None,
        "inputs": input_records,
        "table": {
            "row_count": table.row_count,
            "segment_count": table.segment_count,
            "header_splits": {split: list(people) for split, people in table.header_splits.items()},
            "issue_counts": issue_totals,
            "issue_counts_by_split": {
                split: sum(
                    1
                    for issue in table.issues
                    if issue.get("source_key") in table.files
                    and OFFICIAL_PERSON_TO_SPLIT[table.files[issue["source_key"]].person] == split
                )
                for split in ("train", "dev", "test")
            },
            "split_counts": table_split,
            "selected_issue_impact": selected_issue_impact,
            "selected_out_of_range_or_reversed": out_of_range_selected,
        },
        "config": {
            "schema": config.get("schema"),
            "splits": {split: list(people) for split, people in OFFICIAL_SUBJECTS.items()},
            "people_25_each_once": True,
            "pairwise_disjoint": True,
        },
        "selection": {
            "path": "evidence/kth_selection.json",
            "source_kind": selection.get("source_kind"),
            "actions": selection.get("actions"),
            "source_keys": selection.get("source_keys"),
            "equals_engineering_four": True,
        },
        "acquisition": acquisition_info,
        "sample_audit": {
            "expected_rows": EXPECTED_KTH_WINDOWS,
            "actual_rows": len(split_rows),
            "train_rows": len(split_order_rows["train"]),
            "dev_rows": len(split_order_rows["dev"]),
            "train_windows": len(split_order_rows["train"]),
            "dev_windows": len(split_order_rows["dev"]),
            "train_window_frames": len(split_order_rows["train"]) * 20,
            "dev_window_frames": len(split_order_rows["dev"]) * 20,
            "expected_per_person_windows": expected_person_windows,
            "expected_source_keys": list(KTH_SELECTED_KEYS),
            "source_count": 4,
            "segment_count": 16,
            "window_frames": EXPECTED_KTH_FRAMES,
            "per_person_action_scenario": person_rows,
            "fps": 25.0,
            "gray_channel": 1,
            "resize": "160x120 -> 64x48 area, top/bottom 8 zero rows",
            "frame_hashes_rebuilt": True,
            "b4_v2_verify_segment_hashes_reused": True,
            "b4_v2_verify_exit_code": verify.exit_code if verify is not None else None,
        },
        "coverage": coverage,
        "test_access": test_access,
        "remaining_gaps": remaining_gaps,
        "intersections": intersections,
        "required_intersection_failures": [
            failure.as_dict() for failure in required_intersection_failures
        ],
        "split_audit_rows": split_audit_rows,
        "source_rows": source_rows,
        "person_action_scenario_rows": person_rows,
        "sample_rows": split_rows,
    }


# ---------------------------------------------------------------------------
# Output tables, summary, and command-line execution
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_safe(row.get(key, "")) for key in fieldnames})


def _json_report_copy(report: Mapping[str, Any]) -> dict[str, Any]:
    copy = dict(report)
    for key in (
        "source_pool_full_sets",
        "source_pool_index_rows",
        "used_source_rows",
        "sample_rows",
        "source_rows",
        "person_action_scenario_rows",
    ):
        if key in copy:
            copy.pop(key, None)
    return _json_safe(copy)


def _moving_sample_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in report["used_source_rows"]:
        row = item["row"]
        parameters = row["parameters"]
        trajectories = parameters.get("trajectory", [])
        for track, image in enumerate(parameters.get("source_images", [])):
            trajectory = trajectories[track] if track < len(trajectories) else {}
            trajectory_key = parameters.get("trajectory_key")
            rows.append(
                {
                    "dataset": row["dataset"],
                    "split": row["split"],
                    "sample_index": parameters.get("sample_index"),
                    "sample_id": row["sample_id"],
                    "group_id": row["group_id"],
                    "source_id": row["source_id"],
                    "origin": row["origin"],
                    "frame_ids": row["frame_ids"],
                    "target_ids": row["target_ids"],
                    "source_sha256": row["source_sha256"],
                    "protected_tail_sha256": row["protected_tail_sha256"],
                    "target_sha256": row["target_sha256"],
                    "digit_labels": parameters.get("digit_labels"),
                    "digit_combo_key": parameters.get("digit_combo_key"),
                    "digit_combo_owner": parameters.get("digit_combo_owner"),
                    "track": track,
                    "track_source_index": trajectory.get("source_image_canonical_index"),
                    "track_label": trajectory.get("digit_label"),
                    "track_rounded_anchor_positions": trajectory.get("rounded_anchor_positions"),
                    "source_digest_sha256": image.get("digest_sha256"),
                    "source_indices": image.get("indices"),
                    "source_label": image.get("label"),
                    "source_split": image.get("split"),
                    "source_pixel_bytes": image.get("pixel_bytes"),
                    "trajectory_key": trajectory_key,
                }
            )
    return rows


def _moving_source_pool_index(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    used: dict[int, set[str]] = defaultdict(set)
    for item in report["used_source_rows"]:
        row = item["row"]
        for image in row["parameters"].get("source_images", []):
            digest = image.get("digest_sha256")
            for index in image.get("indices", []):
                used[index].add(row["sample_id"])
    rows = []
    for item in report["source_pool_index_rows"]:
        rows.append(
            {
                "dataset": "moving_mnist",
                "split": item["split"],
                "index": item["index"],
                "digest_sha256": item["digest"],
                "label": item["label"],
                "used_in_engineering_samples": bool(used.get(item["index"])),
                "used_by_sample_ids": sorted(used.get(item["index"], set())),
            }
        )
    return rows


def _kth_sample_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in report["sample_rows"]:
        parameters = row["parameters"]
        rows.append(
            {
                "dataset": row["dataset"],
                "split": row["split"],
                "sample_id": row["sample_id"],
                "subject_id": row["subject_id"],
                "group_id": row["group_id"],
                "source_id": row["source_id"],
                "source_key": parameters.get("source_key"),
                "person": parameters.get("person"),
                "action": parameters.get("action"),
                "scenario": parameters.get("scenario"),
                "source_file": parameters.get("source_file"),
                "source_file_sha256": parameters.get("source_file_sha256"),
                "source_file_bytes": parameters.get("source_file_bytes"),
                "source_frame_count": parameters.get("source_frame_count"),
                "segment_index": parameters.get("segment_index"),
                "segment_start_1based": parameters.get("segment_start_1based"),
                "segment_end_1based": parameters.get("segment_end_1based"),
                "segment_start_0based": parameters.get("segment_start_0based"),
                "segment_end_0based_exclusive": parameters.get("segment_end_0based_exclusive"),
                "segment_sha256": parameters.get("segment_sha256"),
                "window_start_0based": parameters.get("window_start_0based"),
                "window_end_0based_exclusive": parameters.get("window_end_0based_exclusive"),
                "origin": row["origin"],
                "frame_ids": row["frame_ids"],
                "target_ids": row["target_ids"],
                "long_frame_ids": parameters.get("long_frame_ids"),
                "short_frame_ids": parameters.get("short_frame_ids"),
                "target_frame_ids": parameters.get("target_frame_ids"),
                "source_sha256": row["source_sha256"],
                "protected_tail_sha256": row["protected_tail_sha256"],
                "target_sha256": row["target_sha256"],
                "fps": row["fps"],
                "preprocessing_version": row["preprocessing_version"],
            }
        )
    return rows


def _flatten_coverage(moving: Mapping[str, Any] | None, kth: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if moving is not None:
        c = moving["coverage"]
        a = moving["author_record"]
        conflicts = ",".join(item["code"] for item in a["conflicts"]) or "none"
        rows.extend(
            [
                {"dataset": "moving_mnist", "scope": "raw MNIST train images", "expected": c["raw_images"], "actual": c["raw_images"], "unit": "image", "complete": True, "note": "60,000 source images counted"},
                {"dataset": "moving_mnist", "scope": "unique source images", "expected": EXPECTED_MNIST_RAW_COUNT, "actual": c["unique_images"], "unit": "image", "complete": c["unique_images"] == EXPECTED_MNIST_RAW_COUNT, "note": "grouped by pixel digest"},
                {"dataset": "moving_mnist", "scope": "train source pool", "expected": EXPECTED_MNIST_TRAIN_POOL, "actual": c["train_pool"], "unit": "image", "complete": c["train_pool"] == EXPECTED_MNIST_TRAIN_POOL, "note": "B3 source-pool ownership rule"},
                {"dataset": "moving_mnist", "scope": "dev source pool", "expected": EXPECTED_MNIST_DEV_POOL, "actual": c["dev_pool"], "unit": "image", "complete": c["dev_pool"] == EXPECTED_MNIST_DEV_POOL, "note": "B3 source-pool ownership rule"},
                {"dataset": "moving_mnist", "scope": "used unique source images train", "expected": "", "actual": c["used_unique_source_images"]["train"], "unit": "image", "complete": "", "note": "actual references only; not an expected source-pool size"},
                {"dataset": "moving_mnist", "scope": "used unique source images dev", "expected": "", "actual": c["used_unique_source_images"]["dev"], "unit": "image", "complete": "", "note": "actual references only; not an expected source-pool size"},
                {"dataset": "moving_mnist", "scope": "author standard test", "expected": 1, "actual": 0, "unit": "verified_complete_file", "complete": False, "note": f"state={a['state']}; final_present={a['current']['final_path_present']}; current_partial_bytes={a['current']['partial_bytes']}; historical_partial_bytes={a['partial_manifest_bytes']}; conflicts={conflicts}; content_verified=False; sealed_established=False"},
                {"dataset": "moving_mnist", "scope": "author final presence vs historical manifest", "expected": 0, "actual": 1 if a["current"]["final_path_present"] else 0, "unit": "file", "complete": not a["current"]["final_path_present"], "note": "current metadata versus manifest; unverified final file is not sealed"},
                {"dataset": "moving_mnist", "scope": "author partial bytes vs historical manifest", "expected": a["partial_manifest_bytes"] if a["partial_manifest_bytes"] is not None else "", "actual": a["current"]["partial_bytes"] if a["current"]["partial_bytes"] is not None else "", "unit": "byte", "complete": a["current_partial_matches_manifest"], "note": f"current part present={a['current']['partial_path_present']}; content not read"},
            ]
        )
    if kth is not None:
        c = kth["coverage"]
        rows.extend(
            [
                {"dataset": "kth", "scope": "official people (metadata)", "expected": 25, "actual": c["official_people"], "unit": "person", "complete": c["official_people"] == 25, "note": "8 train + 8 dev + 9 test, each once"},
                {"dataset": "kth", "scope": "official table rows (all actions)", "expected": 600, "actual": c["official_table_rows"], "unit": "table_row", "complete": c["official_table_rows"] == 600, "note": f"table rows, not verified existing videos; rows_with_media={c['official_table_rows_with_media']}, missing_media={c['official_table_missing_media_rows']}"},
                {"dataset": "kth", "scope": "official table rows with media", "expected": 599, "actual": c["official_table_rows_with_media"], "unit": "table_row", "complete": c["official_table_rows_with_media"] == 599, "note": "one missing-media row is retained in the 600-row denominator"},
                {"dataset": "kth", "scope": "official table missing-media rows", "expected": 1, "actual": c["official_table_missing_media_rows"], "unit": "table_row", "complete": c["official_table_missing_media_rows"] == 1, "note": ",".join(c["official_table_missing_media_keys"])},
                {"dataset": "kth", "scope": "official segments", "expected": 2391, "actual": c["official_segments"], "unit": "segment", "complete": c["official_segments"] == 2391, "note": "full table"},
                {"dataset": "kth", "scope": "train/dev planned source rows", "expected": 384, "actual": c["train_dev_planned_source_rows"], "unit": "table_row", "complete": c["train_dev_planned_source_rows"] == 384, "note": f"with_media={c['train_dev_table_rows_with_media']}; missing_media={c['train_dev_missing_media_rows']} ({','.join(c['train_dev_missing_media_keys'])})"},
                {"dataset": "kth", "scope": "train/dev table rows with media", "expected": 383, "actual": c["train_dev_table_rows_with_media"], "unit": "table_row", "complete": c["train_dev_table_rows_with_media"] == 383, "note": "does not remove the missing row from the 384 denominator"},
                {"dataset": "kth", "scope": "selected sources", "expected": 4, "actual": c["selected_source_count"], "unit": "source_video", "complete": c["selected_source_count"] == 4, "note": "explicit four"},
                {"dataset": "kth", "scope": "boxing train/dev sources", "expected": 64, "actual": c["boxing_train_dev_available_sources"], "unit": "source_video", "complete": False, "note": f"{c['boxing_train_dev_source_fraction']} selected/available by source; denominator remains planned sources"},
                {"dataset": "kth", "scope": "action archives", "expected": 6, "actual": c["acquired_action_archives"], "unit": "archive", "complete": False, "note": f"acquired={c['action_archive_fraction']}; records={c['action_archive_recorded_count']}; directory_present={c['action_archive_directory_present_count']}; content_verified={c['action_archive_content_verified_count']}; anomalies={len(c['action_archive_anomalies'])}"},
                {"dataset": "kth", "scope": "action archive content verified", "expected": 6, "actual": c["action_archive_content_verified_count"], "unit": "archive", "complete": False, "note": "archive content is NOT_CHECKED"},
                {"dataset": "kth", "scope": "test content", "expected": "", "actual": "NOT_CHECKED", "unit": "content", "complete": False, "note": "only official metadata; no test video/archive member read"},
            ]
        )
    return rows


def _flatten_test_access(moving: Mapping[str, Any] | None, kth: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if moving is not None:
        a = moving["author_record"]
        conflicts = ",".join(item["code"] for item in a["conflicts"]) or "none"
        final_present = a["current"]["final_path_present"]
        part_present = a["current"]["partial_path_present"]
        part_bytes = a["current"]["partial_bytes"]
        history_bytes = a["partial_manifest_bytes"]
        rows.extend(
            [
                {"dataset": "moving_mnist", "content": "author test final", "accessed": False, "status": "UNVERIFIED_PRESENT" if final_present else "ABSENT", "note": f"current final_present={final_present}, final_bytes={a['current']['final_bytes']}, historical manifest status={a['status']}, state={a['state']}, conflicts={conflicts}; content_verified=False; not read"},
                {"dataset": "moving_mnist", "content": "author test .part", "accessed": False, "status": "SIZE_ONLY" if part_present else ("ABSENT_VS_MANIFEST" if history_bytes is not None else "NOT_ACQUIRED"), "note": f"current partial_present={part_present}, current_partial_bytes={part_bytes}, historical_partial_bytes={history_bytes}; state={a['state']}, conflicts={conflicts}; content not read/hashed"},
                {"dataset": "moving_mnist", "content": "standard test performance", "accessed": False, "status": "NOT_CHECKED", "note": "no evaluation and no local generated substitute"},
            ]
        )
    if kth is not None:
        rows.extend(
            [
                {"dataset": "kth", "content": "official test people/metadata", "accessed": True, "status": "METADATA_ONLY", "note": "raw table header/rows and sealed-test metadata only"},
                {"dataset": "kth", "content": "sealed-test AVI", "accessed": False, "status": "NOT_READ", "note": "no test video opened/decoded/extracted"},
                {"dataset": "kth", "content": "sealed-test archive member", "accessed": False, "status": "NOT_READ", "note": "no test compressed member opened; archive stat size only"},
                {"dataset": "kth", "content": "test rows in A4", "accessed": False, "status": "ZERO", "note": "A4 contains only train/dev rows"},
            ]
        )
    rows.append(
        {
            "dataset": "all",
            "content": "historical operations",
            "accessed": "NOT_AUDITED",
            "status": "NOT_VOUCHED",
            "note": "B6 reports only the current flow; it does not certify earlier test-content access or non-access.",
        }
    )
    return rows


def _flatten_gaps(moving: Mapping[str, Any] | None, kth: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for report in (moving, kth):
        if report is None:
            continue
        for gap in report["remaining_gaps"]:
            rows.append(
                {
                    "dataset": gap["dataset"],
                    "gap": gap["gap"],
                    "evidence": gap["evidence"],
                    "impact": gap["impact"],
                }
            )
    return rows


def _write_verify_log(path: Path, result: VerifyResult | None, *, label: str) -> None:
    if result is None:
        path.write_text(
            f"{label} verify\nSTATUS: SKIPPED\n",
            encoding="utf-8",
            newline="\n",
        )
        return
    path.write_text(
        "\n".join(
            [
                f"{label} verify",
                f"COMMAND: {result.command_display}",
                f"EXECUTION: {'simulated' if result.simulated else 'real'}",
                f"EXIT_CODE: {result.exit_code if result.exit_code is not None else 'LAUNCH_ERROR'}",
                f"LAUNCH_ERROR: {result.launch_error or ''}",
                f"STATUS: {'OK' if result.passed else 'FAILED'}",
                "STDOUT:",
                result.stdout,
                "STDERR:",
                result.stderr,
            ]
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _relative_input_path(
    path: str | os.PathLike[str] | None,
    *,
    raw_root: Path,
    moving_evidence: Path,
    kth_evidence: Path,
    code_root: Path,
) -> str | None:
    if path is None:
        return None
    actual = Path(path)
    if not actual.is_absolute():
        return actual.as_posix()
    roots = (
        (raw_root, "raw"),
        (moving_evidence, "evidence"),
        (kth_evidence, "evidence"),
        (code_root, "code"),
    )
    for root, prefix in roots:
        try:
            relative = actual.resolve().relative_to(root.resolve())
            return f"{prefix}/{relative.as_posix()}"
        except (ValueError, OSError):
            continue
    try:
        return actual.name
    except OSError:
        return str(actual)


def _exception_record(
    error: BaseException,
    *,
    dataset: str,
    raw_root: Path,
    moving_evidence: Path,
    kth_evidence: Path,
    code_root: Path,
) -> dict[str, Any]:
    if isinstance(error, AuditFailure):
        record = error.as_dict()
        source_path = record.get("file")
        line = record.get("line")
    else:
        source_path = getattr(error, "filename", None)
        line = getattr(error, "lineno", None)
        if isinstance(error, OSError):
            field = "file"
            expected = "readable file metadata/input"
        elif isinstance(error, json.JSONDecodeError):
            field = "json"
            expected = "valid JSON"
        elif isinstance(error, KeyError):
            field = "key"
            expected = "required key"
        else:
            field = "exception"
            expected = "successful audit step"
        record = {
            "dataset": dataset,
            "check": "exception",
            "field": field,
            "expected": expected,
            "actual": f"{type(error).__name__}: {error}",
            "message": str(error),
            "file": source_path,
            "line": line,
            "reason": f"{type(error).__name__}: {error}",
            "exception_type": type(error).__name__,
        }
    relative = _relative_input_path(
        source_path,
        raw_root=raw_root,
        moving_evidence=moving_evidence,
        kth_evidence=kth_evidence,
        code_root=code_root,
    )
    if relative is None:
        if dataset == "kth" and record.get("check") == "selection":
            relative = "evidence/kth_selection.json"
        elif dataset == "kth" and record.get("check") in ("table", "acquisition"):
            relative = "raw/kth/00sequences.txt"
        elif dataset == "moving_mnist" and record.get("check") == "source_pool":
            relative = "raw/moving_mnist/mnist"
    record["dataset"] = dataset
    record["file"] = relative
    record["line"] = line
    if not record.get("reason"):
        record["reason"] = record.get("message")
    return _json_safe(record)


def _verify_failure_record(result: VerifyResult, dataset: str) -> dict[str, Any]:
    if result.launch_error:
        field = "launch"
        reason = result.launch_error
    else:
        field = "exit_code"
        reason = "accepted verify command returned non-zero"
    return AuditFailure(
        dataset,
        "verify",
        field,
        0 if field == "exit_code" else "successful launch",
        result.exit_code if field == "exit_code" else result.launch_error,
        reason,
        file=f"verify:{dataset}",
        exception_type="VerifyFailure",
    ).as_dict()


def _summary_markdown(
    moving: Mapping[str, Any] | None,
    kth: Mapping[str, Any] | None,
    *,
    failures: Sequence[Mapping[str, Any]],
    verify_moving: VerifyResult | None,
    verify_kth: VerifyResult | None,
    split_sha_before: Mapping[str, str],
) -> str:
    lines = [
        "# B6 v2 split and coverage audit summary",
        "",
        "This is an engineering-data audit, not a model result and not a formal D2/D3 data freeze.",
        "",
        "## Input and verify status",
        "",
        "| Dataset | split.jsonl SHA-256 (before) | First-day reference | Match | Verify execution | Verify exit |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, ref in EXPECTED_SPLIT_SHA256.items():
        actual = split_sha_before.get(dataset, "")
        result = verify_moving if dataset == "moving_mnist" else verify_kth
        execution = "SKIPPED" if result is None else ("simulated" if result.simulated else "real")
        exit_text = (
            "SKIPPED"
            if result is None
            else ("LAUNCH_ERROR" if result.exit_code is None else str(result.exit_code))
        )
        lines.append(
            f"| {dataset} | `{actual}` | `{ref}` | {actual == ref} | {execution} | {exit_text} |"
        )
    deviations = [
        dataset
        for dataset, ref in EXPECTED_SPLIT_SHA256.items()
        if split_sha_before.get(dataset, "") != ref
    ]
    if deviations:
        lines.extend(
            [
                "",
                "**Version deviation:** the raw split.jsonl bytes differ from the first-day reference for "
                + ", ".join(deviations)
                + ". The semantic sample-set/row/array audit was still run; byte difference is reported separately.",
            ]
        )
    lines.extend(["", "## Moving MNIST", ""])
    if moving is None:
        lines.append("Moving MNIST audit did not complete; see failures below.")
    else:
        s = moving["sample_audit"]
        c = moving["coverage"]
        a = moving["author_record"]
        lines.extend(
            [
                f"- Samples: {s['actual_rows']} rows ({s['train_rows']} train + {s['dev_rows']} dev), "
                f"{s['train_window_frames'] + s['dev_window_frames']} frames; expected sample_index 0..7 in both splits.",
                f"- Full source pool: {c['raw_images']} raw images, {c['unique_images']} unique; "
                f"train {c['train_pool']}, dev {c['dev_pool']} (reference {EXPECTED_MNIST_TRAIN_POOL}/{EXPECTED_MNIST_DEV_POOL}).",
                f"- Used source images: train {c['used_unique_source_images']['train']}, "
                f"dev {c['used_unique_source_images']['dev']} unique; full source-pool fraction "
                f"{c['used_source_pool_fraction']['train']} and {c['used_source_pool_fraction']['dev']}.",
                f"- Label-pair intersection: {next(x['intersection_count'] for x in moving['intersections'] if x['key'] == 'unordered_digit_label_pair')}; "
                f"single-digit label categories are diagnostic and may repeat; "
                f"single-digit trajectory diagnostic intersection="
                f"{next(x['intersection_count'] for x in moving['intersections'] if x['key'] == 'single_digit_2d_trajectory')}; "
                f"unordered two-trajectory intersection="
                f"{next(x['intersection_count'] for x in moving['intersections'] if x['key'] == 'unordered_two_trajectory')}; "
                f"full-20-frame pixel intersection="
                f"{next(x['intersection_count'] for x in moving['intersections'] if x['key'] == 'full_20_frame_pixel')}.",
                f"- Author test: manifest_status={a['status']}, current_final_present={a['current']['final_path_present']}, "
                f"current_final_bytes={a['current']['final_bytes']}, current_partial_present={a['current']['partial_path_present']}, "
                f"current_partial_bytes={a['current']['partial_bytes']}, historical_partial_bytes={a['partial_manifest_bytes']}, "
                f"state={a['state']}, sealed_state={a['sealed_state']}, "
                f"conflicts={','.join(item['code'] for item in a['conflicts']) or 'none'}, "
                f"expected_bytes={a['expected_bytes']}, full_sha256={a['full_sha256']}, license={a['license']!r}; "
                "content_verified=False; sealed_established=False.",
                "- Current audit read no author-test or .part content; it used only manifest records and file stat metadata. "
                "Presence or matching size does not establish sealing.",
            ]
        )
    lines.extend(["", "## KTH", ""])
    if kth is None:
        lines.append("KTH audit did not complete; see failures below.")
    else:
        s = kth["sample_audit"]
        c = kth["coverage"]
        lines.extend(
            [
                f"- Official partition: 8 train + 8 dev + 9 test people; 600 table rows "
                f"({c['official_table_rows_with_media']} with media, {c['official_table_missing_media_rows']} missing-media: "
                f"{','.join(c['official_table_missing_media_keys'])}), 2391 segments; "
                f"table issues {kth['table']['issue_counts']}.",
                f"- Selected sources: {kth['selection']['source_keys']}; {c['selected_source_capacity']}. "
                "Windows by person: 11=15, 12=27, 19=16, 20=17.",
                f"- Rows: {s['train_rows']} train + {s['dev_rows']} dev = {s['actual_rows']}; "
                f"windows {s['train_windows']}+{s['dev_windows']}, {s['window_frames']} window frames; "
                f"4 people, 16 annotated segments.",
                f"- Coverage: train/dev planned source rows {c['train_dev_planned_source_rows']} "
                f"({c['train_dev_table_rows_with_media']} with media, {c['train_dev_missing_media_rows']} missing: "
                f"{','.join(c['train_dev_missing_media_keys'])}); boxing train/dev selected/planned "
                f"{c['boxing_train_dev_source_fraction']} by source; all train/dev actions "
                f"{c['train_dev_all_action_source_fraction']}; action archives {c['action_archive_fraction']} "
                f"(records={c['action_archive_recorded_count']}, directory_present={c['action_archive_directory_present_count']}, "
                f"content_verified={c['action_archive_content_verified_count']}, anomalies={len(c['action_archive_anomalies'])}). "
                "Missing items remain in their planned denominators; a named/empty ZIP is not acquisition evidence.",
                f"- Table anomalies: full {kth['table']['issue_counts']}; selected-source impact "
                f"{len(kth['table']['selected_issue_impact'])}; selected out-of-range/reversed "
                f"{len(kth['table']['selected_out_of_range_or_reversed'])}.",
                "- Full segment pixel hashes are reused from this round's accepted B4-v2 verify "
                "rebuild (exit recorded above); full window hashes were recomputed from the arrays.",
                f"- Test access: {kth['test_access']['note']}",
            ]
        )
    required_failures = [
        failure
        for failure in failures
        if failure.get("check") == "required_intersection"
    ]
    lines.extend(
        [
            "",
            "## Cross-split results",
            "",
            "Required intersections are retained in `intersections.csv` and `audit_report.json`; "
            "the allowed single-digit label-category diagnostic is not a required-zero failure. "
            "Unexecuted test-content checks are NOT_CHECKED, not zero.",
            "",
        ]
    )
    if required_failures:
        lines.append("Required-zero failures in this run:")
        for failure in required_failures:
            lines.append(
                f"- {failure.get('dataset')} / {failure.get('field')}: "
                f"count={failure.get('actual')}; {failure.get('message')}"
            )
    else:
        lines.append("All executed protocol-required train/dev intersections are zero in this run.")
    lines.extend(
        [
            "",
            "Current-flow test-access scope only: B6 inspected the author-test manifest/size and KTH test "
            "person/segment metadata, not test content. This does not certify earlier operations or any "
            "historical use of test material.",
            "",
            "## Remaining gaps",
            "",
        ]
    )
    for gap in _flatten_gaps(moving, kth):
        lines.append(f"- **{gap['dataset']} — {gap['gap']}**: {gap['evidence']}. {gap['impact']}")
    lines.extend(["", "## Failures", ""])
    if failures:
        for failure in failures:
            location = failure.get("file") or "<unknown>"
            line = f":{failure['line']}" if failure.get("line") is not None else ""
            reason = failure.get("reason") or failure.get("message")
            lines.append(
                f"- `{failure.get('dataset')}` / `{failure.get('field')}` at `{location}{line}`: "
                f"{reason}; expected={failure.get('expected')!r}; actual={failure.get('actual')!r}"
            )
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "B6 engineering-sample verification does not freeze later D2/D3 formal data lists. "
            "Re-run this audit after any expansion of the actual train/dev evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="B6 offline split/coverage audit")
    parser.add_argument("--code-root", required=True, help="B4-v2 code root providing B3-v3 and B4-v2 adapters")
    parser.add_argument("--raw-root", required=True, help="raw root containing moving_mnist and kth")
    parser.add_argument("--moving-mnist-evidence", required=True)
    parser.add_argument("--kth-evidence", required=True)
    parser.add_argument("--output", required=True, help="new B6 evidence directory")
    parser.add_argument("--verify-python", help="isolated interpreter used for the two accepted verify commands")
    parser.add_argument("--config", help="pilot TOML passed to both verify commands")
    parser.add_argument("--subjects", help="KTH subject JSON passed to the KTH verify command")
    parser.add_argument("--skip-verify", action="store_true", help="development only: do not run the two verify commands")
    return parser


INTERSECTION_FIELDS = (
    "dataset",
    "key",
    "left_split",
    "right_split",
    "left_count",
    "right_count",
    "intersection_count",
    "status",
    "required",
    "conflict_example",
    "note",
)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    output = Path(args.output)
    if output.exists():
        print(f"refusing to overwrite existing output directory: {output}", file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=False)
    code_root = Path(args.code_root)
    raw_root = Path(args.raw_root)
    moving_evidence = Path(args.moving_mnist_evidence)
    kth_evidence = Path(args.kth_evidence)
    config = Path(args.config) if args.config else code_root / "configs" / "pilot.toml"
    subjects = Path(args.subjects) if args.subjects else code_root / "configs" / "kth_subjects.json"
    modules = load_code_modules(code_root)
    roots = {
        "raw_root": raw_root,
        "moving_evidence": moving_evidence,
        "kth_evidence": kth_evidence,
        "code_root": code_root,
    }
    failures: list[dict[str, Any]] = []
    split_sha_before: dict[str, str] = {}
    for dataset, evidence in (("moving_mnist", moving_evidence), ("kth", kth_evidence)):
        split_path = evidence / "data" / "derived" / "split.jsonl"
        try:
            split_sha_before[dataset] = sha256_file(split_path) if split_path.is_file() else ""
        except OSError as error:
            split_sha_before[dataset] = ""
            failures.append(
                _exception_record(
                    error,
                    dataset=dataset,
                    raw_root=raw_root,
                    moving_evidence=moving_evidence,
                    kth_evidence=kth_evidence,
                    code_root=code_root,
                )
            )
    verify_moving: VerifyResult | None = None
    verify_kth: VerifyResult | None = None
    if args.skip_verify:
        failures.append(
            AuditFailure(
                "all",
                "verify",
                "skipped",
                "both accepted verify commands",
                "skipped",
                "verify skip is development-only and cannot count as an audit pass",
                file="verify:all",
                reason="verify skipped",
            ).as_dict()
        )
    if not args.skip_verify:
        if not args.verify_python:
            failures.append(
                AuditFailure(
                    "all",
                    "verify",
                    "verify_python",
                    "isolated interpreter",
                    None,
                    "--verify-python is required unless --skip-verify is used",
                    file="verify:all",
                    reason="verify interpreter not supplied",
                ).as_dict()
            )
        else:
            moving_display = (
                "python -B -m temporal_review.moving_mnist verify "
                "--raw-root <raw-root>/moving_mnist "
                "--output <moving-mnist-evidence> --config <code-root>/configs/pilot.toml"
            )
            kth_display = (
                "python -B -m temporal_review.kth verify "
                "--raw-root <raw-root>/kth "
                "--output <kth-evidence> --config <code-root>/configs/pilot.toml "
                "--subjects <code-root>/configs/kth_subjects.json"
            )
            try:
                verify_moving = run_verify(
                    [
                        args.verify_python,
                        "-B",
                        "-m",
                        "temporal_review.moving_mnist",
                        "verify",
                        "--raw-root",
                        str(raw_root / "moving_mnist"),
                        "--output",
                        str(moving_evidence),
                        "--config",
                        str(config),
                    ],
                    label="moving_mnist",
                    command_display=moving_display,
                    cwd=code_root,
                )
            except Exception as error:
                verify_moving = VerifyResult(
                    label="moving_mnist",
                    command_display=moving_display,
                    exit_code=None,
                    stdout="",
                    stderr="",
                    passed=False,
                    launch_error=f"{type(error).__name__}: {error}",
                )
            try:
                verify_kth = run_verify(
                    [
                        args.verify_python,
                        "-B",
                        "-m",
                        "temporal_review.kth",
                        "verify",
                        "--raw-root",
                        str(raw_root / "kth"),
                        "--output",
                        str(kth_evidence),
                        "--config",
                        str(config),
                        "--subjects",
                        str(subjects),
                    ],
                    label="kth",
                    command_display=kth_display,
                    cwd=code_root,
                )
            except Exception as error:
                verify_kth = VerifyResult(
                    label="kth",
                    command_display=kth_display,
                    exit_code=None,
                    stdout="",
                    stderr="",
                    passed=False,
                    launch_error=f"{type(error).__name__}: {error}",
                )
            for result, dataset in (
                (verify_moving, "moving_mnist"),
                (verify_kth, "kth"),
            ):
                if result is not None and not result.passed:
                    failures.append(_verify_failure_record(result, dataset))
    _write_verify_log(output / "verify_moving_mnist.log", verify_moving, label="Moving MNIST")
    _write_verify_log(output / "verify_kth.log", verify_kth, label="KTH")
    moving: dict[str, Any] | None = None
    kth: dict[str, Any] | None = None
    try:
        moving = audit_moving_mnist(
            modules=modules,
            raw_base=raw_root,
            evidence_dir=moving_evidence,
            verify=verify_moving,
        )
    except Exception as error:
        failures.append(
            _exception_record(
                error,
                dataset="moving_mnist",
                raw_root=raw_root,
                moving_evidence=moving_evidence,
                kth_evidence=kth_evidence,
                code_root=code_root,
            )
        )
        moving = None
    try:
        kth = audit_kth(
            modules=modules,
            raw_base=raw_root,
            evidence_dir=kth_evidence,
            verify=verify_kth,
            config_path=subjects,
        )
    except Exception as error:
        failures.append(
            _exception_record(
                error,
                dataset="kth",
                raw_root=raw_root,
                moving_evidence=moving_evidence,
                kth_evidence=kth_evidence,
                code_root=code_root,
            )
        )
        kth = None
    split_sha_after: dict[str, str] = {}
    for dataset, evidence in (("moving_mnist", moving_evidence), ("kth", kth_evidence)):
        split_path = evidence / "data" / "derived" / "split.jsonl"
        try:
            split_sha_after[dataset] = sha256_file(split_path) if split_path.is_file() else ""
        except OSError as error:
            split_sha_after[dataset] = ""
            failures.append(
                _exception_record(
                    error,
                    dataset=dataset,
                    raw_root=raw_root,
                    moving_evidence=moving_evidence,
                    kth_evidence=kth_evidence,
                    code_root=code_root,
                )
            )
    split_rows = [
        {
            "dataset": dataset,
            "sha256_before": split_sha_before.get(dataset, ""),
            "sha256_expected": EXPECTED_SPLIT_SHA256[dataset],
            "matches_expected": split_sha_before.get(dataset, "") == EXPECTED_SPLIT_SHA256[dataset],
            "sha256_after_verify": split_sha_after.get(dataset, ""),
            "unchanged_by_verify": split_sha_before.get(dataset, "") == split_sha_after.get(dataset, ""),
        }
        for dataset in ("moving_mnist", "kth")
    ]
    _write_csv(output / "split_sha256.csv", split_rows)
    all_split_audit: list[dict[str, Any]] = []
    all_intersections: list[dict[str, Any]] = []
    all_inputs: list[dict[str, Any]] = []
    if moving is not None:
        all_split_audit.extend(moving["split_audit_rows"])
        all_intersections.extend(moving["intersections"])
        all_inputs.extend(moving["inputs"])
        _write_csv(
            output / "moving_mnist_sample_index.csv",
            _moving_sample_rows(moving),
        )
        _write_csv(
            output / "moving_mnist_source_pool_index.csv",
            _moving_source_pool_index(moving),
        )
    if kth is not None:
        all_split_audit.extend(kth["split_audit_rows"])
        all_intersections.extend(kth["intersections"])
        all_inputs.extend(kth["inputs"])
        _write_csv(output / "kth_sample_index.csv", _kth_sample_rows(kth))
        _write_csv(output / "kth_source_index.csv", kth["source_rows"])
        _write_csv(output / "kth_person_action_scenario.csv", kth["person_action_scenario_rows"])
    _write_csv(output / "split_audit.csv", all_split_audit)
    _write_csv(
        output / "intersections.csv",
        all_intersections,
        fieldnames=INTERSECTION_FIELDS,
    )
    _write_csv(output / "input_sha256.csv", all_inputs)
    _write_csv(output / "coverage.csv", _flatten_coverage(moving, kth))
    _write_csv(output / "test_access.csv", _flatten_test_access(moving, kth))
    _write_csv(output / "remaining_gaps.csv", _flatten_gaps(moving, kth))
    required_failures = [
        item
        for item in all_intersections
        if item.get("required") and item.get("intersection_count") not in (0, "NOT_CHECKED")
    ]
    for item in required_failures:
        failures.append(
            AuditFailure(
                str(item["dataset"]),
                "required_intersection",
                str(item["key"]),
                0,
                item["intersection_count"],
                "protocol-required cross-split intersection is non-empty; "
                f"conflict={item.get('conflict_example', '')}",
                file="intersections.csv",
                reason="protocol-required cross-split intersection is non-empty",
                exception_type="RequiredIntersectionError",
            ).as_dict()
        )
    report = {
        "schema": "b6-split-audit-v2",
        "tool_version": "b6-v2",
        "datasets": {
            "moving_mnist": _json_report_copy(moving) if moving is not None else None,
            "kth": _json_report_copy(kth) if kth is not None else None,
        },
        "split_sha256": split_rows,
        "verify": {
            "moving_mnist": verify_moving.as_dict() if verify_moving is not None else None,
            "kth": verify_kth.as_dict() if verify_kth is not None else None,
        },
        "failures": failures,
        "required_intersection_failures": [
            {
                "dataset": item["dataset"],
                "key": item["key"],
                "left_split": item["left_split"],
                "right_split": item["right_split"],
                "left_count": item["left_count"],
                "right_count": item["right_count"],
                "intersection_count": item["intersection_count"],
                "status": item["status"],
                "required": item["required"],
                "conflict_example": item["conflict_example"],
                "conflict": item.get("conflict"),
            }
            for item in required_failures
        ],
        "conclusion": {
            "engineering_sample_audit_passed": not failures and moving is not None and kth is not None,
            "moving_mnist_sample_audit_complete": moving is not None,
            "kth_sample_audit_complete": kth is not None,
            "test_content_audited": False,
            "formal_d2_d3_freeze": False,
            "historical_test_access_vouched": False,
            "note": "B6 engineering-sample verification does not freeze later D2/D3 train/dev lists; rerun after expansion. "
            "Current-flow test-access statements do not vouch for historical operations.",
        },
    }
    (output / "audit_report.json").write_text(
        json.dumps(_json_safe(report), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "audit_summary.md").write_text(
        _summary_markdown(
            moving,
            kth,
            failures=failures,
            verify_moving=verify_moving,
            verify_kth=verify_kth,
            split_sha_before=split_sha_before,
        ),
        encoding="utf-8",
        newline="\n",
    )
    passed = not failures and moving is not None and kth is not None
    print(json.dumps({"ok": passed, "failures": len(failures), "output": str(output)}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
