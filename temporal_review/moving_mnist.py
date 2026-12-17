"""B3 public Moving MNIST access, isolation, and local sample generation.

Only MNIST *training* images/labels are downloaded for the local custom
protocol.  The author's Moving MNIST test file is a separate, sealed artifact:
this module may stream-hash and record it through an explicit fetch command but
never decodes it, and the local train/dev generator never opens it.  The local
protocol is explicitly not the author's original training distribution.

The generator partitions unique source-image pixel digests into train/dev source
pools, partitions digit combinations, and partitions normalized rounded
trajectory keys.  A sample index has a stable local seed; changing order,
batching, or a requested prefix does not change earlier samples.  A4 rows follow
the B1/A4 conventions (20 frames, one channel, 64x64, float32, origin 9).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import http.client
import json
import math
import os
import random
import sys
from array import array
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import mnist_io
from .mnist_io import MnistIOError
from .records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from .rendering import FRAME_PIXELS, FUTURE_FRAMES, HISTORY_FRAMES, IMAGE_SIZE
from .synthetic import PixelHashes, pixel_hashes, validate_unique_content

GENERATOR_VERSION = "B3-v1"
PREPROCESSING_VERSION = "B3-v1-moving-mnist-local-float32"
VERIFICATION_VERSION = "B3-v2"
RAW_MANIFEST_SCHEMA = "B3-v2-raw-manifest"
AUTHOR_SEALED_STATUS = "sealed_author_test_not_decoded"
AUTHOR_CONFLICT_STATUSES = frozenset(
    {
        "sealed_baseline_missing",
        "sealed_baseline_length_conflict",
        "sealed_digest_conflict",
        "verified_digest_mismatch",
    }
)
SOURCE_POOL_PROTOCOL = "B3-v1-source-pool"
DIGIT_COMBO_PROTOCOL = "B3-v1-digit-combo"
TRAJECTORY_PROTOCOL = "B3-v1-trajectory"
DATASET = "moving_mnist_local_protocol"
PROTOCOL = "B3-v1-local-mnist-train-protocol"
FPS = 1.0
ORIGIN = HISTORY_FRAMES - 1
TOTAL_FRAMES = HISTORY_FRAMES + FUTURE_FRAMES
FRAME_IDS = tuple(range(HISTORY_FRAMES))
TARGET_IDS = tuple(range(HISTORY_FRAMES, TOTAL_FRAMES))
TIMES = tuple(range(-ORIGIN, FUTURE_FRAMES + 1))
DIGIT_SIZE = 28
DIGIT_PIXELS = DIGIT_SIZE * DIGIT_SIZE
MAX_ANCHOR = IMAGE_SIZE - DIGIT_SIZE
MAX_TRAJECTORY_ATTEMPTS = 100000
DEFAULT_TRAIN_SAMPLES = 8
DEFAULT_DEV_SAMPLES = 8
MIN_SOURCE_EXAMPLES = 8
START_UNITS = tuple(range(0, 4 * MAX_ANCHOR + 1))
VELOCITY_UNITS = tuple(range(-6, 7))

MNIST_SOURCE_PAGE = (
    "https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py"
)
MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
AUTHOR_TEST_PAGE = "https://www.cs.toronto.edu/~nitish/unsupervised_video/"
AUTHOR_TEST_URL = (
    "https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy"
)
MNIST_IMAGE_MD5 = "f68b3c2dcbeaaa9fbdd348bbdeb94873"
MNIST_LABEL_MD5 = "d53e105ee54ea40749a09fcbcd1e9432"
LICENSE_UNVERIFIED = (
    "not verified: no explicit license text was retrieved from the source page"
)


class MovingMNISTError(ValueError):
    """A B3 raw-data, isolation, generation, or manifest error tied to a field."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


@dataclass(frozen=True)
class RawArtifact:
    key: str
    role: str
    relative_path: str
    url: str
    source_page: str
    expected_md5: str | None
    license_status: str
    used_by: str
    decode_allowed_before_e4: bool
    page_reported_bytes: int | None = None
    expected_bytes: int | None = None
    expected_bytes_origin: str | None = None
    expected_bytes_status: str | None = None


RAW_ARTIFACTS = (
    RawArtifact(
        key="mnist_train_images",
        role="mnist_train_source_images",
        relative_path="mnist/train-images-idx3-ubyte.gz",
        url=MNIST_MIRROR + "train-images-idx3-ubyte.gz",
        source_page=MNIST_SOURCE_PAGE,
        expected_md5=MNIST_IMAGE_MD5,
        license_status=LICENSE_UNVERIFIED,
        used_by="B3 local custom protocol train/dev source images",
        decode_allowed_before_e4=True,
        expected_bytes=9912422,
        expected_bytes_origin="public MNIST mirror compressed file length",
        expected_bytes_status="expected_and_md5_pinned",
    ),
    RawArtifact(
        key="mnist_train_labels",
        role="mnist_train_source_labels",
        relative_path="mnist/train-labels-idx1-ubyte.gz",
        url=MNIST_MIRROR + "train-labels-idx1-ubyte.gz",
        source_page=MNIST_SOURCE_PAGE,
        expected_md5=MNIST_LABEL_MD5,
        license_status=LICENSE_UNVERIFIED,
        used_by="B3 local custom protocol train/dev source labels",
        decode_allowed_before_e4=True,
        expected_bytes=28881,
        expected_bytes_origin="public MNIST mirror compressed file length",
        expected_bytes_status="expected_and_md5_pinned",
    ),
    RawArtifact(
        key="moving_mnist_author_test",
        role="author_test_only",
        relative_path="mnist_test_seq.npy",
        url=AUTHOR_TEST_URL,
        source_page=AUTHOR_TEST_PAGE,
        expected_md5=None,
        license_status=LICENSE_UNVERIFIED,
        used_by="sealed only; disabled for train/dev before E4 freeze",
        decode_allowed_before_e4=False,
        page_reported_bytes=819200096,
        expected_bytes=819200096,
        expected_bytes_origin=(
            "B3-v1 recorded 819200096-byte content length; the author page only "
            "lists about 782 MB; pending verification against a complete transfer"
        ),
        expected_bytes_status="pending_full_transfer_verification",
    ),
)
ARTIFACT_BY_KEY = {artifact.key: artifact for artifact in RAW_ARTIFACTS}


@dataclass(frozen=True)
class SourceImage:
    digest: str
    label: int
    canonical_index: int
    indices: tuple[int, ...]
    labels: tuple[int, ...]
    split: str
    pixels: bytes

    def as_dict(self) -> dict[str, Any]:
        return {
            "digest_sha256": self.digest,
            "label": self.label,
            "canonical_index": self.canonical_index,
            "indices": list(self.indices),
            "labels_seen": list(self.labels),
            "split": self.split,
            "pixel_bytes": len(self.pixels),
        }


@dataclass(frozen=True)
class SourcePools:
    train: tuple[SourceImage, ...]
    dev: tuple[SourceImage, ...]
    by_split_label: Mapping[str, Mapping[int, tuple[SourceImage, ...]]]
    raw_image_count: int
    unique_image_count: int
    duplicate_index_count: int
    image_file_sha256: str
    label_file_sha256: str
    image_file_md5: str
    label_file_md5: str
    source_version: str

    def lookup(self, split: str, canonical_index: int, digest: str) -> SourceImage:
        members = self.train if split == "train" else self.dev
        for image in members:
            if image.canonical_index == canonical_index and image.digest == digest:
                return image
        raise MovingMNISTError(
            "source_image",
            f"source image {canonical_index} ({digest}) is not in the {split} pool",
        )

    def summary(self) -> dict[str, Any]:
        counts: dict[str, dict[str, int]] = {}
        for split in ("train", "dev"):
            members = self.train if split == "train" else self.dev
            per_label = [0 for _ in range(10)]
            for image in members:
                per_label[image.label] += 1
            counts[split] = {
                "unique_images": len(members),
                "counts_by_label": {str(index): count for index, count in enumerate(per_label)},
            }
        duplicate_groups = [
            image.as_dict()
            for image in self.train + self.dev
            if len(image.indices) > 1
        ]
        return {
            "source_pool_protocol": SOURCE_POOL_PROTOCOL,
            "source_version": self.source_version,
            "raw_image_count": self.raw_image_count,
            "unique_image_count": self.unique_image_count,
            "duplicate_index_count": self.duplicate_index_count,
            "counts": counts,
            "duplicate_groups": duplicate_groups,
            "raw_files": {
                "images": {
                    "md5": self.image_file_md5,
                    "sha256": self.image_file_sha256,
                },
                "labels": {
                    "md5": self.label_file_md5,
                    "sha256": self.label_file_sha256,
                },
            },
            "author_test_file_used": False,
        }


@dataclass(frozen=True)
class MovingMNISTSample:
    dataset: str
    split: str
    sample_index: int
    group_id: str
    sample_id: str
    source_id: str
    origin: int
    frame_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    fps: float
    generator_seed: int
    candidate_index: int
    candidate_seed: int
    frames: array
    parameters: Mapping[str, Any]
    digit_labels: tuple[int, int]
    trajectory_key: tuple[tuple[tuple[int, int], ...], ...]

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE)

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def long_history(self) -> array:
        return self.frames[: HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def short_history(self) -> array:
        return self.frames[(HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def target(self) -> array:
        return self.frames[HISTORY_FRAMES * FRAME_PIXELS :]

    def frame(self, index: int) -> array:
        if type(index) is not int:
            raise MovingMNISTError("frame_index", "must be a strict integer")
        if not 0 <= index < TOTAL_FRAMES:
            raise MovingMNISTError("frame_index", f"must be in 0..{TOTAL_FRAMES - 1}")
        start = index * FRAME_PIXELS
        return self.frames[start : start + FRAME_PIXELS]

    def pixel_hashes(self) -> PixelHashes:
        return pixel_hashes(self.frames)


def _int_or_error(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise MovingMNISTError(field, f"must be an integer >= {minimum}")
    return value


def _count_or_error(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise MovingMNISTError(field, "must be a non-negative integer")
    return value


def _seed_from_text(text: str) -> int:
    return int.from_bytes(
        hashlib.sha256(text.encode("utf-8")).digest()[:8],
        byteorder="big",
        signed=False,
    )


def source_split_for_digest(digest: str) -> str:
    if not isinstance(digest, str) or len(digest) != 64:
        raise MovingMNISTError("digest", "must be a 64-character SHA-256 hex digest")
    material = f"{SOURCE_POOL_PROTOCOL}|source-pool|{digest}".encode("utf-8")
    bucket = hashlib.sha256(material).digest()[0] % 5
    return "dev" if bucket == 0 else "train"


def digit_combo_key(labels: Sequence[int]) -> tuple[int, int]:
    if len(labels) != 2 or any(type(label) is not int or not 0 <= label <= 9 for label in labels):
        raise MovingMNISTError("digit_labels", "must contain two digits in 0..9")
    return tuple(sorted((labels[0], labels[1])))  # type: ignore[return-value]


def combo_split_owner(labels: Sequence[int]) -> str:
    first, second = digit_combo_key(labels)
    material = f"{DIGIT_COMBO_PROTOCOL}|{first}|{second}".encode("utf-8")
    bucket = hashlib.sha256(material).digest()[0] % 5
    return "dev" if bucket == 0 else "train"


def round_half_up_units(units: int) -> int:
    """Round quarter-pixel units to the nearest integer, halves upward."""

    return (int(units) + 2) // 4


def _trajectory_from_candidate(
    *,
    x0_units: int,
    y0_units: int,
    vx_units: int,
    vy_units: int,
) -> tuple[tuple[int, int], ...]:
    positions: list[tuple[int, int]] = []
    for time in TIMES:
        x_units = x0_units + vx_units * time
        y_units = y0_units + vy_units * time
        x = round_half_up_units(x_units)
        y = round_half_up_units(y_units)
        if not 0 <= x <= MAX_ANCHOR or not 0 <= y <= MAX_ANCHOR:
            raise MovingMNISTError("bounds", "a rounded digit anchor leaves the canvas")
        positions.append((x, y))
    return tuple(positions)


def _trajectory_key(
    first: Sequence[tuple[int, int]],
    second: Sequence[tuple[int, int]],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    return tuple(sorted((tuple(first), tuple(second))))


def trajectory_split_owner(
    trajectory_key: Sequence[Sequence[Sequence[int]]],
) -> str:
    material = (
        f"{TRAJECTORY_PROTOCOL}|"
        + json.dumps(
            trajectory_key,
            separators=(",", ":"),
            ensure_ascii=True,
        )
    )
    bucket = hashlib.sha256(material.encode("utf-8")).digest()[0] % 5
    return "dev" if bucket == 0 else "train"


def derive_sample_seed(split: str, sample_index: int) -> int:
    if split not in ("train", "dev"):
        raise MovingMNISTError("split", "must be train or dev")
    sample_index = _int_or_error(sample_index, "sample_index")
    return _seed_from_text(
        f"{GENERATOR_VERSION}|sample|{split}|{sample_index}"
    )


def derive_candidate_seed(
    split: str,
    sample_index: int,
    candidate_index: int,
) -> int:
    if split not in ("train", "dev"):
        raise MovingMNISTError("split", "must be train or dev")
    sample_index = _int_or_error(sample_index, "sample_index")
    candidate_index = _int_or_error(candidate_index, "candidate_index")
    return _seed_from_text(
        f"{GENERATOR_VERSION}|candidate|{split}|{sample_index}|{candidate_index}"
    )


def build_source_pools(
    images: Sequence[bytes],
    labels: Sequence[int],
    *,
    image_file_sha256: str,
    label_file_sha256: str,
    image_file_md5: str,
    label_file_md5: str,
) -> SourcePools:
    """Build disjoint train/dev source pools from raw MNIST training images."""

    if len(images) != len(labels):
        raise MovingMNISTError("count", "image and label counts differ")
    if not images:
        raise MovingMNISTError("count", "source images must not be empty")
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, (pixels, label) in enumerate(zip(images, labels)):
        if not isinstance(pixels, (bytes, bytearray)) or len(pixels) != DIGIT_PIXELS:
            raise MovingMNISTError("source_image", f"index {index} must contain 784 bytes")
        if type(label) is not int or not 0 <= label <= 9:
            raise MovingMNISTError("source_label", f"index {index} label must be in 0..9")
        digest = hashlib.sha256(bytes(pixels)).hexdigest()
        grouped[digest].append((index, label))

    train: list[SourceImage] = []
    dev: list[SourceImage] = []
    for digest, members in grouped.items():
        members.sort()
        indices = tuple(index for index, _ in members)
        labels_seen = tuple(sorted({label for _, label in members}))
        canonical_index, canonical_label = members[0]
        split = source_split_for_digest(digest)
        image = SourceImage(
            digest=digest,
            label=canonical_label,
            canonical_index=canonical_index,
            indices=indices,
            labels=labels_seen,
            split=split,
            pixels=bytes(images[canonical_index]),
        )
        (train if split == "train" else dev).append(image)
    train.sort(key=lambda item: (item.label, item.canonical_index, item.digest))
    dev.sort(key=lambda item: (item.label, item.canonical_index, item.digest))
    if not train or not dev:
        raise MovingMNISTError(
            "source_pool",
            "both train and dev source pools must be non-empty; use a larger source",
        )
    train_digests = {item.digest for item in train}
    dev_digests = {item.digest for item in dev}
    if train_digests & dev_digests:
        raise MovingMNISTError("source_pool", "train/dev source digests overlap")
    by_split_label: dict[str, dict[int, tuple[SourceImage, ...]]] = {}
    for split, members in (("train", train), ("dev", dev)):
        grouped_labels: dict[int, list[SourceImage]] = defaultdict(list)
        for image in members:
            grouped_labels[image.label].append(image)
        by_split_label[split] = {
            label: tuple(grouped_labels[label])
            for label in range(10)
        }
    duplicate_index_count = sum(len(item.indices) - 1 for item in train + dev)
    source_version = (
        f"mnist-train-image={image_file_sha256};labels={label_file_sha256};"
        f"protocol={SOURCE_POOL_PROTOCOL}"
    )
    return SourcePools(
        train=tuple(train),
        dev=tuple(dev),
        by_split_label=by_split_label,
        raw_image_count=len(images),
        unique_image_count=len(grouped),
        duplicate_index_count=duplicate_index_count,
        image_file_sha256=image_file_sha256,
        label_file_sha256=label_file_sha256,
        image_file_md5=image_file_md5,
        label_file_md5=label_file_md5,
        source_version=source_version,
    )


_LOAD_MANIFEST = object()


def _artifact_info(
    manifest: Mapping[str, Any] | None,
    key: str,
) -> Mapping[str, Any] | None:
    if not isinstance(manifest, Mapping):
        return None
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Sequence):
        return None
    for item in artifacts:
        if isinstance(item, Mapping) and item.get("key") == key:
            return item
    return None


def _sha256_text(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 64:
        try:
            int(value, 16)
        except ValueError:
            return None
        return value.lower()
    return None


def _sealed_author_sha(
    manifest: Mapping[str, Any] | None,
    *,
    expected_bytes: int | None = None,
) -> str | None:
    info = _artifact_info(manifest, "moving_mnist_author_test")
    if not info:
        return None
    explicit = info.get("sealed_baseline_sha256")
    candidate = _sha256_text(explicit)
    if candidate is not None:
        return candidate
    if info.get("status") != AUTHOR_SEALED_STATUS:
        return None
    if expected_bytes is not None:
        reported_bytes = info.get("bytes")
        if type(reported_bytes) is not int or reported_bytes != expected_bytes:
            # A v1 placeholder such as a 1-byte file must not become a trusted
            # sealed baseline merely because v1 labelled it sealed.
            return None
    return _sha256_text(info.get("sha256"))


def _manifest_snapshot(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(
        {
            "schema": manifest.get("schema"),
            "generated_utc": manifest.get("generated_utc"),
            "raw_root": manifest.get("raw_root"),
            "artifacts": manifest.get("artifacts"),
            "download_errors": manifest.get("download_errors", {}),
        }
    )


def _manifest_history_for_write(manifest: Mapping[str, Any] | None) -> list[Any]:
    if manifest is None:
        return []
    history = list(manifest.get("history", [])) if isinstance(manifest.get("history"), list) else []
    history.append(_manifest_snapshot(manifest))
    return history


def _load_existing_raw_manifest(root: Path) -> dict[str, Any] | None:
    path = root / "raw_manifest.json"
    if not path.is_file():
        return None
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise MovingMNISTError(
            "manifest",
            f"existing raw manifest {path} is unreadable; refusing to overwrite",
        ) from None
    if not isinstance(manifest, dict):
        raise MovingMNISTError(
            "manifest",
            f"existing raw manifest {path} must be a JSON object",
        )
    return manifest


def _effective_expected_bytes(
    artifact: RawArtifact,
    author_expected_bytes: int | None,
) -> tuple[int | None, str | None, str | None]:
    if artifact.key == "moving_mnist_author_test" and author_expected_bytes is not None:
        if type(author_expected_bytes) is not int or author_expected_bytes <= 0:
            raise MovingMNISTError(
                "expected_bytes",
                "author_expected_bytes must be a positive integer",
            )
        return (
            author_expected_bytes,
            "caller-configured expected length for offline/validation operation",
            "configured_for_validation",
        )
    return (
        artifact.expected_bytes,
        artifact.expected_bytes_origin,
        artifact.expected_bytes_status,
    )


def _raw_info(
    raw_root: Path,
    artifact: RawArtifact,
    *,
    errors: Mapping[str, str] | None = None,
    baseline: Mapping[str, Any] | None = None,
    author_expected_bytes: int | None = None,
    verified_author_sha256: str | None = None,
) -> dict[str, Any]:
    path = raw_root / artifact.relative_path
    expected_bytes, expected_origin, expected_status = _effective_expected_bytes(
        artifact,
        author_expected_bytes,
    )
    verified_sha = _sha256_text(verified_author_sha256)
    if verified_author_sha256 is not None and verified_sha is None:
        raise MovingMNISTError(
            "verified_author_sha256",
            "must be a 64-character hexadecimal SHA-256",
        )
    baseline_info = _artifact_info(baseline, artifact.key)
    baseline_sha = (
        _sealed_author_sha(baseline, expected_bytes=expected_bytes)
        if artifact.key == "moving_mnist_author_test"
        else None
    )
    info: dict[str, Any] = {
        "key": artifact.key,
        "role": artifact.role,
        "source_page": artifact.source_page,
        "url": artifact.url,
        "relative_path": artifact.relative_path,
        "expected_md5": artifact.expected_md5,
        "expected_bytes": expected_bytes,
        "expected_bytes_origin": expected_origin,
        "expected_bytes_status": expected_status,
        "page_reported_bytes": artifact.page_reported_bytes,
        "license": artifact.license_status,
        "used_by": artifact.used_by,
        "decode_allowed_before_e4": artifact.decode_allowed_before_e4,
        "sha256_externally_verified": False,
    }
    if baseline_sha is not None:
        info["sealed_baseline_sha256"] = baseline_sha
    if errors and artifact.key in errors:
        info["download_error"] = errors[artifact.key]
    elif baseline_info and baseline_info.get("download_error"):
        info["last_download_error"] = baseline_info.get("download_error")
    if path.is_file():
        size = path.stat().st_size
        acquired = datetime.fromtimestamp(
            path.stat().st_mtime,
            tz=timezone.utc,
        ).isoformat()
        if artifact.key == "moving_mnist_author_test":
            md5 = None
            sha256 = mnist_io.sha256_file(path)
        else:
            md5 = mnist_io.md5_file(path)
            sha256 = mnist_io.sha256_file(path)
        length_matches = (
            None if expected_bytes is None else size == expected_bytes
        )
        info.update(
            {
                "status": "present",
                "bytes": size,
                "acquired_utc": acquired,
                "md5": md5,
                "sha256": sha256,
                "sha256_origin": None,
                "complete": bool(
                    size > 0 and (expected_bytes is None or length_matches)
                ),
                "length_matches_expected": length_matches,
                "conflict": False,
            }
        )
        if artifact.key == "moving_mnist_author_test":
            seal_method: str | None = None
            if size == 0:
                status = "empty"
                origin = "locally_computed_partial_digest"
            elif expected_bytes is not None and size != expected_bytes:
                status = "length_mismatch"
                origin = "locally_computed_partial_digest"
            elif baseline_sha is not None:
                if sha256 != baseline_sha:
                    status = "sealed_digest_conflict"
                    origin = "locally_computed_current_digest"
                    info["conflict"] = True
                    info["status_reason"] = (
                        "current complete-length author SHA-256 differs from the "
                        "sealed baseline"
                    )
                else:
                    status = AUTHOR_SEALED_STATUS
                    origin = "locally_computed_first_digest"
                    seal_method = "sealed_baseline_match"
                    info["complete"] = True
            elif verified_sha is not None:
                if sha256 == verified_sha:
                    status = AUTHOR_SEALED_STATUS
                    origin = "locally_computed_first_digest"
                    seal_method = "verified_complete_transfer"
                    info["complete"] = True
                    info["verified_transfer_sha256"] = verified_sha
                else:
                    status = "verified_digest_mismatch"
                    origin = "locally_computed_current_digest"
                    info["conflict"] = True
                    info["status_reason"] = (
                        "current file SHA-256 differs from the supplied verified "
                        "transfer digest"
                    )
            else:
                status = "complete_unverified"
                origin = "locally_computed_unverified"
                info["status_reason"] = (
                    "complete-length local file has no trusted digest or verified "
                    "complete-transfer attestation; not sealed"
                )
            if (
                baseline_sha is not None
                and expected_bytes is not None
                and size != expected_bytes
            ):
                status = "sealed_baseline_length_conflict"
                origin = "locally_computed_current_digest"
                seal_method = None
                info["conflict"] = True
                info["status_reason"] = (
                    f"current file length {size} differs from expected {expected_bytes} "
                    "after a sealed baseline"
                )
            info["status"] = status
            info["sha256_origin"] = origin
            info["sealed"] = status == AUTHOR_SEALED_STATUS
            info["seal_method"] = seal_method
            info["sha256_matches_sealed_baseline"] = (
                sha256 == baseline_sha if baseline_sha is not None else None
            )
            info["sha256_matches_verified_transfer"] = (
                sha256 == verified_sha if verified_sha is not None else None
            )
        else:
            if expected_bytes is not None and size != expected_bytes:
                status = "length_mismatch"
                info["status_reason"] = (
                    f"file length {size} differs from expected {expected_bytes}"
                )
            elif artifact.expected_md5 is not None and md5 != artifact.expected_md5:
                status = "md5_mismatch"
                info["status_reason"] = (
                    f"MD5 {md5} does not match expected {artifact.expected_md5}"
                )
            else:
                status = "validated_md5"
            info["status"] = status
            info["sha256_origin"] = "locally_computed_first_digest"
            info["sealed"] = status == "validated_md5"
            info["sha256_matches_sealed_baseline"] = None
    else:
        info.update(
            {
                "status": "missing",
                "bytes": None,
                "acquired_utc": None,
                "md5": None,
                "sha256": None,
                "sha256_origin": None,
                "complete": False,
                "length_matches_expected": None,
                "conflict": False,
                "sealed": False,
                "sha256_matches_sealed_baseline": None,
            }
        )
        if artifact.key == "moving_mnist_author_test":
            if baseline_sha is not None:
                info["status"] = "sealed_baseline_missing"
                info["conflict"] = True
                info["status_reason"] = (
                    "author test file was sealed in the baseline but is now absent"
                )
            else:
                info["status"] = "not_acquired"
        else:
            info["status"] = (
                "missing" if artifact.expected_md5 is not None else "not_acquired"
            )
    if artifact.key == "moving_mnist_author_test":
        partial_path = raw_root / (artifact.relative_path + ".part")
        if partial_path.is_file():
            info["partial"] = {
                "relative_path": artifact.relative_path + ".part",
                "bytes": partial_path.stat().st_size,
                "acquired_utc": datetime.fromtimestamp(
                    partial_path.stat().st_mtime,
                    tz=timezone.utc,
                ).isoformat(),
                "sha256": None,
            }
    return info


def _effective_download_errors(
    baseline: Mapping[str, Any] | None,
    download_errors: Mapping[str, str] | None,
) -> dict[str, str]:
    if download_errors is not None:
        return dict(download_errors)
    if isinstance(baseline, Mapping):
        stored = baseline.get("download_errors")
        if isinstance(stored, Mapping):
            return {str(key): str(value) for key, value in stored.items()}
    return {}


def raw_manifest(
    raw_root: str | os.PathLike[str],
    *,
    download_errors: Mapping[str, str] | None = None,
    baseline_manifest: Mapping[str, Any] | None | object = _LOAD_MANIFEST,
    history: Sequence[Any] | None = None,
    author_expected_bytes: int | None = None,
    verified_author_sha256: str | None = None,
) -> dict[str, Any]:
    """Describe current raw bytes without decoding the sealed author test file."""

    root = Path(raw_root)
    baseline = (
        _load_existing_raw_manifest(root)
        if baseline_manifest is _LOAD_MANIFEST
        else baseline_manifest
    )
    effective_errors = _effective_download_errors(baseline, download_errors)
    if history is None:
        if isinstance(baseline, Mapping) and isinstance(baseline.get("history"), list):
            history = list(baseline.get("history", []))
        else:
            history = []
    return {
        "schema": RAW_MANIFEST_SCHEMA,
        "verification_version": VERIFICATION_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_root": str(root),
        "artifacts": [
            _raw_info(
                root,
                artifact,
                errors=effective_errors,
                baseline=baseline,
                author_expected_bytes=author_expected_bytes,
                verified_author_sha256=verified_author_sha256,
            )
            for artifact in RAW_ARTIFACTS
        ],
        "download_errors": effective_errors,
        "author_test_policy": (
            "sealed author test file; not decoded, sliced, evaluated, or used "
            "for train/dev before E4 freeze"
        ),
        "license_note": (
            "license texts were not retrieved; all licenses remain unverified"
        ),
        "local_protocol": PROTOCOL,
        "history": list(history),
    }


def write_raw_manifest(
    raw_root: str | os.PathLike[str],
    *,
    download_errors: Mapping[str, str] | None = None,
) -> Path:
    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "raw_manifest.json"
    if path.exists():
        raise MovingMNISTError("path", f"refusing to overwrite {path}")
    path.write_text(
        json.dumps(
            raw_manifest(root, download_errors=download_errors),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def validate_raw_mnist(raw_root: str | os.PathLike[str]) -> tuple[Any, Any, dict[str, str]]:
    """Validate the MNIST train IDX files and return their payloads and hashes."""

    root = Path(raw_root)
    image_path = root / ARTIFACT_BY_KEY["mnist_train_images"].relative_path
    label_path = root / ARTIFACT_BY_KEY["mnist_train_labels"].relative_path
    for artifact, path in (
        (ARTIFACT_BY_KEY["mnist_train_images"], image_path),
        (ARTIFACT_BY_KEY["mnist_train_labels"], label_path),
    ):
        if not path.is_file():
            raise MovingMNISTError("raw", f"missing {artifact.relative_path}")
        md5 = mnist_io.md5_file(path)
        if artifact.expected_md5 is not None and md5 != artifact.expected_md5:
            raise MovingMNISTError(
                "md5",
                f"{artifact.relative_path} MD5 {md5} != expected {artifact.expected_md5}; "
                "refusing to reuse a conflicting file",
            )
    try:
        images = mnist_io.load_idx_images(
            image_path,
            expected_count=mnist_io.MNIST_TRAIN_COUNT,
        )
        labels = mnist_io.load_idx_labels(
            label_path,
            expected_count=mnist_io.MNIST_TRAIN_COUNT,
        )
    except MnistIOError as error:
        raise MovingMNISTError(error.field, error.message) from None
    hashes = {
        "image_file_sha256": mnist_io.sha256_file(image_path),
        "label_file_sha256": mnist_io.sha256_file(label_path),
        "image_file_md5": mnist_io.md5_file(image_path),
        "label_file_md5": mnist_io.md5_file(label_path),
    }
    return images, labels, hashes


def load_source_pools(raw_root: str | os.PathLike[str]) -> SourcePools:
    """Load/validate MNIST train IDX files and build isolated source pools."""

    images, labels, hashes = validate_raw_mnist(raw_root)
    image_list = [images.image(index) for index in range(images.count)]
    label_list = [labels.label(index) for index in range(labels.count)]
    return build_source_pools(
        image_list,
        label_list,
        image_file_sha256=hashes["image_file_sha256"],
        label_file_sha256=hashes["label_file_sha256"],
        image_file_md5=hashes["image_file_md5"],
        label_file_md5=hashes["label_file_md5"],
    )


def _source_reference(image: SourceImage) -> dict[str, Any]:
    return {
        "digest_sha256": image.digest,
        "label": image.label,
        "canonical_index": image.canonical_index,
        "indices": list(image.indices),
        "labels_seen": list(image.labels),
        "split": image.split,
        "pixel_bytes": len(image.pixels),
    }


def _source_image_lookup(pools: SourcePools, split: str, reference: Mapping[str, Any]) -> SourceImage:
    canonical_index = reference.get("canonical_index")
    digest = reference.get("digest_sha256")
    if type(canonical_index) is not int or not isinstance(digest, str):
        raise MovingMNISTError("source_image", "source reference is incomplete")
    return pools.lookup(split, canonical_index, digest)


def _normalized_source(pixels: bytes) -> tuple[float, ...]:
    if len(pixels) != DIGIT_PIXELS:
        raise MovingMNISTError("source_image", "source image must be 28x28")
    return tuple(value / 255.0 for value in pixels)


def _render_frames(
    *,
    sources: Sequence[SourceImage],
    trajectories: Sequence[Sequence[tuple[int, int]]],
) -> array:
    if len(sources) != 2 or len(trajectories) != 2:
        raise MovingMNISTError("scene", "two source images and two trajectories are required")
    normalized = [_normalized_source(source.pixels) for source in sources]
    frames = array("f")
    for frame_index in range(TOTAL_FRAMES):
        canvas = array("f", [0.0]) * FRAME_PIXELS
        for source_values, positions in zip(normalized, trajectories):
            x, y = positions[frame_index]
            for row in range(DIGIT_SIZE):
                target_start = (y + row) * IMAGE_SIZE + x
                source_start = row * DIGIT_SIZE
                for column in range(DIGIT_SIZE):
                    value = source_values[source_start + column]
                    if value > canvas[target_start + column]:
                        canvas[target_start + column] = value
        frames.extend(canvas)
    return frames


def _candidate_scene(
    pools: SourcePools,
    *,
    split: str,
    labels: tuple[int, int],
    rng: Any,
) -> tuple[tuple[SourceImage, SourceImage], tuple[tuple[tuple[int, int], ...], ...], tuple[dict[str, Any], dict[str, Any]]]:
    sources: list[SourceImage] = []
    for label in labels:
        pool = pools.by_split_label[split][label]
        if not pool:
            raise MovingMNISTError(
                "source_pool",
                f"split {split!r} has no source image for digit {label}",
            )
        sources.append(rng.choice(pool))
    if sources[0].digest == sources[1].digest:
        raise MovingMNISTError("source_image", "the two digit instances need distinct sources")
    trajectories: list[tuple[tuple[int, int], ...]] = []
    details: list[dict[str, Any]] = []
    for _ in range(2):
        vx_units = rng.choice(VELOCITY_UNITS)
        vy_units = rng.choice(VELOCITY_UNITS)
        if vx_units == 0 and vy_units == 0:
            raise MovingMNISTError("trajectory", "each digit must have a non-zero velocity")
        x0_units = rng.choice(START_UNITS)
        y0_units = rng.choice(START_UNITS)
        positions = _trajectory_from_candidate(
            x0_units=x0_units,
            y0_units=y0_units,
            vx_units=vx_units,
            vy_units=vy_units,
        )
        trajectories.append(positions)
        details.append(
            {
                "start_origin_quarter_units": [x0_units, y0_units],
                "velocity_quarter_units_per_frame": [vx_units, vy_units],
                "continuous_quarter_units": [
                    [x0_units + vx_units * time, y0_units + vy_units * time]
                    for time in TIMES
                ],
                "rounded_anchor_positions": [list(position) for position in positions],
                "rounding": "floor(quarter_units / 4 + 0.5)",
            }
        )
    if tuple(trajectories[0]) == tuple(trajectories[1]):
        raise MovingMNISTError("trajectory", "the two digit trajectories must differ")
    return (sources[0], sources[1]), (trajectories[0], trajectories[1]), (details[0], details[1])


def _sample_parameters(
    pools: SourcePools,
    *,
    split: str,
    sample_index: int,
    labels: tuple[int, int],
    sources: Sequence[SourceImage],
    trajectories: Sequence[Sequence[tuple[int, int]]],
    trajectory_details: Sequence[Mapping[str, Any]],
    trajectory_key: tuple[tuple[tuple[int, int], ...], ...],
    sample_seed: int,
    candidate_index: int,
    candidate_seed: int,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL,
        "dataset_role": "local_custom_reproduction_protocol",
        "author_test_used": False,
        "generator_version": GENERATOR_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "sample_index": sample_index,
        "split": split,
        "fps": FPS,
        "origin": ORIGIN,
        "frame_ids": list(FRAME_IDS),
        "target_ids": list(TARGET_IDS),
        "time_range": [TIMES[0], TIMES[-1]],
        "shape": [TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE],
        "dtype": "float32",
        "source_pool": {
            "protocol": SOURCE_POOL_PROTOCOL,
            "split": split,
            "source_version": pools.source_version,
            "images_md5": pools.image_file_md5,
            "labels_md5": pools.label_file_md5,
            "images_sha256": pools.image_file_sha256,
            "labels_sha256": pools.label_file_sha256,
            "owner_rule": "SHA-256(source_pool_protocol|source-pool|image_digest)[0] % 5 == 0 -> dev else train",
        },
        "digit_labels": list(labels),
        "digit_combo_key": list(labels),
        "digit_combo_owner": combo_split_owner(labels),
        "source_images": [_source_reference(source) for source in sources],
        "trajectory_owner": trajectory_split_owner(trajectory_key),
        "trajectory_key": [
            [list(position) for position in trajectory]
            for trajectory in trajectory_key
        ],
        "trajectory": [
            {
                "track": track,
                "source_image_digest_sha256": sources[track].digest,
                "source_image_canonical_index": sources[track].canonical_index,
                "digit_label": labels[track],
                **dict(trajectory_details[track]),
            }
            for track in range(2)
        ],
        "scene": {
            "background": 0.0,
            "digit_image_size": [DIGIT_SIZE, DIGIT_SIZE],
            "canvas_size": [IMAGE_SIZE, IMAGE_SIZE],
            "source_normalization": "uint8 / 255.0",
            "overlap_rule": "pixelwise maximum of the two normalized digit images",
            "boundary_rule": (
                "rounded 28x28 anchors must stay in x,y 0..36 for all 20 frames; "
                "invalid candidates are rejected, with no clipping or bouncing"
            ),
            "rounding_rule": "floor(quarter_pixel_position / 4 + 0.5)",
        },
        "sample_seed": sample_seed,
        "candidate_index": candidate_index,
        "candidate_seed": candidate_seed,
        "generator_seed": sample_seed,
    }


def generate_sample(
    pools: SourcePools,
    split: str,
    sample_index: int,
    *,
    max_candidates: int = MAX_TRAJECTORY_ATTEMPTS,
) -> MovingMNISTSample:
    """Generate one deterministic sample for a stable split/index pair."""

    if split not in ("train", "dev"):
        raise MovingMNISTError("split", "must be train or dev")
    sample_index = _int_or_error(sample_index, "sample_index")
    sample_seed = derive_sample_seed(split, sample_index)
    for candidate_index in range(max_candidates):
        candidate_seed = derive_candidate_seed(split, sample_index, candidate_index)
        rng = random.Random(candidate_seed)
        raw_a = rng.randrange(10)
        raw_b = rng.randrange(10)
        labels = tuple(sorted((raw_a, raw_b)))
        if combo_split_owner(labels) != split:
            continue
        try:
            sources, trajectories, details = _candidate_scene(
                pools,
                split=split,
                labels=labels,
                rng=rng,
            )
        except MovingMNISTError:
            continue
        trajectory_key = _trajectory_key(trajectories[0], trajectories[1])
        if trajectory_split_owner(trajectory_key) != split:
            continue
        frames = _render_frames(sources=sources, trajectories=trajectories)
        group_id = f"b3-{split}-v{sample_index:06d}"
        sample_id = f"{group_id}-s1"
        source_id = f"{group_id}-src"
        parameters = _sample_parameters(
            pools,
            split=split,
            sample_index=sample_index,
            labels=labels,
            sources=sources,
            trajectories=trajectories,
            trajectory_details=details,
            trajectory_key=trajectory_key,
            sample_seed=sample_seed,
            candidate_index=candidate_index,
            candidate_seed=candidate_seed,
        )
        return MovingMNISTSample(
            dataset=DATASET,
            split=split,
            sample_index=sample_index,
            group_id=group_id,
            sample_id=sample_id,
            source_id=source_id,
            origin=ORIGIN,
            frame_ids=FRAME_IDS,
            target_ids=TARGET_IDS,
            fps=FPS,
            generator_seed=sample_seed,
            candidate_index=candidate_index,
            candidate_seed=candidate_seed,
            frames=frames,
            parameters=parameters,
            digit_labels=labels,
            trajectory_key=trajectory_key,
        )
    raise MovingMNISTError(
        "allocation",
        f"no isolated {split} sample for index {sample_index} after "
        f"{max_candidates} deterministic candidates",
    )


def iter_samples(
    pools: SourcePools,
    split: str,
    *,
    count: int,
) -> Iterator[MovingMNISTSample]:
    count = _count_or_error(count, "count")
    for sample_index in range(count):
        yield generate_sample(pools, split, sample_index)


def _render_from_parameters(
    parameters: Mapping[str, Any],
    pools: SourcePools,
    *,
    expected_split: str | None = None,
) -> array:
    inner_split = parameters.get("split")
    if inner_split not in ("train", "dev"):
        raise MovingMNISTError("parameters.split", "split is missing or invalid")
    split = inner_split if expected_split is None else expected_split
    if split not in ("train", "dev"):
        raise MovingMNISTError("parameters.split", "split is invalid")
    if inner_split != split:
        raise MovingMNISTError(
            "parameters.split",
            f"inner split {inner_split!r} contradicts the outer split {split!r}",
        )
    source_refs = parameters.get("source_images")
    trajectory_items = parameters.get("trajectory")
    if (
        not isinstance(source_refs, Sequence)
        or len(source_refs) != 2
        or not isinstance(trajectory_items, Sequence)
        or len(trajectory_items) != 2
    ):
        raise MovingMNISTError(
            "parameters",
            "source images and trajectories are required",
        )
    sources: list[SourceImage] = []
    for index, reference in enumerate(source_refs):
        if not isinstance(reference, Mapping):
            raise MovingMNISTError(
                f"parameters.source_images[{index}]",
                "source reference must be a mapping",
            )
        if reference.get("split") != split:
            raise MovingMNISTError(
                f"parameters.source_images[{index}].split",
                f"source reference split {reference.get('split')!r} contradicts {split!r}",
            )
        digest = reference.get("digest_sha256")
        if not isinstance(digest, str) or source_split_for_digest(digest) != split:
            raise MovingMNISTError(
                f"parameters.source_images[{index}].digest_sha256",
                "pixel digest is not owned by the requested split",
            )
        source = _source_image_lookup(pools, split, reference)
        if source.split != split:
            raise MovingMNISTError(
                f"parameters.source_images[{index}].split",
                "resolved source image is in the wrong pixel-owned split",
            )
        sources.append(source)
    trajectories: list[tuple[tuple[int, int], ...]] = []
    for item_index, item in enumerate(trajectory_items):
        if not isinstance(item, Mapping):
            raise MovingMNISTError(
                f"parameters.trajectory[{item_index}]",
                "trajectory entry must be a mapping",
            )
        points = item.get("rounded_anchor_positions")
        if not isinstance(points, Sequence) or len(points) != TOTAL_FRAMES:
            raise MovingMNISTError(
                f"parameters.trajectory[{item_index}].rounded_anchor_positions",
                "trajectory must have 20 rounded points",
            )
        parsed: list[tuple[int, int]] = []
        for point_index, point in enumerate(points):
            if (
                not isinstance(point, Sequence)
                or len(point) != 2
                or type(point[0]) is not int
                or type(point[1]) is not int
            ):
                raise MovingMNISTError(
                    f"parameters.trajectory[{item_index}].rounded_anchor_positions[{point_index}]",
                    "rounded trajectory point is invalid",
                )
            parsed.append((point[0], point[1]))
        trajectories.append(tuple(parsed))
    if len(sources) != 2 or len(trajectories) != 2:
        raise MovingMNISTError("parameters", "two digit sources and trajectories are required")
    return _render_frames(sources=sources, trajectories=trajectories)


def split_row_for_sample(sample: MovingMNISTSample) -> dict[str, Any]:
    hashes = sample.pixel_hashes()
    return {
        "dataset": sample.dataset,
        "split": sample.split,
        "source_id": sample.source_id,
        "subject_id": None,
        "group_id": sample.group_id,
        "sample_id": sample.sample_id,
        "origin": sample.origin,
        "frame_ids": list(sample.frame_ids),
        "target_ids": list(sample.target_ids),
        "source_sha256": hashes.source_sha256,
        "fps": sample.fps,
        "preprocessing_version": PREPROCESSING_VERSION,
        "pair_id": None,
        "generator_seed": sample.generator_seed,
        "generator_version": GENERATOR_VERSION,
        "parameters": copy.deepcopy(dict(sample.parameters)),
        "protected_tail_sha256": hashes.protected_tail_sha256,
        "target_sha256": hashes.target_sha256,
    }


def source_example_selection(
    pools: SourcePools,
    samples: Sequence[MovingMNISTSample],
    split: str,
    *,
    count: int = MIN_SOURCE_EXAMPLES,
) -> tuple[SourceImage, ...]:
    """Select at least ``count`` distinct actual source images for one split."""

    count = _count_or_error(count, "count")
    selected: list[SourceImage] = []
    seen: set[str] = set()
    for sample in samples:
        if sample.split != split:
            continue
        for reference in sample.parameters["source_images"]:
            digest = reference["digest_sha256"]
            if digest in seen:
                continue
            selected.append(pools.lookup(split, reference["canonical_index"], digest))
            seen.add(digest)
    pool = pools.train if split == "train" else pools.dev
    for image in pool:
        if len(selected) >= count:
            break
        if image.digest not in seen:
            selected.append(image)
            seen.add(image.digest)
    if len(selected) < count:
        raise MovingMNISTError(
            "source_examples",
            f"only {len(selected)} distinct {split} sources available, need {count}",
        )
    return tuple(selected[: max(count, len(selected))])


def _isolation_metrics(
    *,
    train_sources: set[str],
    dev_sources: set[str],
    train_combos: set[tuple[int, ...]],
    dev_combos: set[tuple[int, ...]],
    train_trajectories: set[Any],
    dev_trajectories: set[Any],
) -> dict[str, Any]:
    report = {
        "source_digest_intersection": len(train_sources & dev_sources),
        "digit_combo_intersection": len(train_combos & dev_combos),
        "trajectory_intersection": len(train_trajectories & dev_trajectories),
        "train_source_digests": len(train_sources),
        "dev_source_digests": len(dev_sources),
        "train_combos": len(train_combos),
        "dev_combos": len(dev_combos),
        "train_trajectories": len(train_trajectories),
        "dev_trajectories": len(dev_trajectories),
    }
    if report["source_digest_intersection"]:
        raise MovingMNISTError(
            "source_pool",
            "train/dev source image digest overlap detected",
        )
    if report["digit_combo_intersection"]:
        raise MovingMNISTError(
            "digit_combo",
            "train/dev digit combination overlap detected",
        )
    if report["trajectory_intersection"]:
        raise MovingMNISTError(
            "trajectory",
            "train/dev rounded trajectory overlap detected",
        )
    return report


def _isolation_report(
    train_samples: Sequence[MovingMNISTSample],
    dev_samples: Sequence[MovingMNISTSample],
) -> dict[str, Any]:
    """Isolation from verified/generated samples, not from mutable row fields."""

    def source_digests(samples: Sequence[MovingMNISTSample]) -> set[str]:
        result: set[str] = set()
        for sample in samples:
            for reference in sample.parameters["source_images"]:
                result.add(reference["digest_sha256"])
        return result

    return _isolation_metrics(
        train_sources=source_digests(train_samples),
        dev_sources=source_digests(dev_samples),
        train_combos={tuple(sample.digit_labels) for sample in train_samples},
        dev_combos={tuple(sample.digit_labels) for sample in dev_samples},
        train_trajectories={sample.trajectory_key for sample in train_samples},
        dev_trajectories={sample.trajectory_key for sample in dev_samples},
    )


def _isolation_report_from_rows(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Structural row-key helper used only after a caller has verified rows."""

    def source_digests(rows: Sequence[Mapping[str, Any]]) -> set[str]:
        result: set[str] = set()
        for row in rows:
            for reference in row["parameters"]["source_images"]:
                result.add(reference["digest_sha256"])
        return result

    def combos(rows: Sequence[Mapping[str, Any]]) -> set[tuple[int, ...]]:
        return {tuple(row["parameters"]["digit_combo_key"]) for row in rows}

    def trajectories(rows: Sequence[Mapping[str, Any]]) -> set[Any]:
        return {
            tuple(
                tuple(tuple(point) for point in trajectory)
                for trajectory in row["parameters"]["trajectory_key"]
            )
            for row in rows
        }

    return _isolation_metrics(
        train_sources=source_digests(train_rows),
        dev_sources=source_digests(dev_rows),
        train_combos=combos(train_rows),
        dev_combos=combos(dev_rows),
        train_trajectories=trajectories(train_rows),
        dev_trajectories=trajectories(dev_rows),
    )


def validate_isolation(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Structural source/combo/trajectory check for already-generated row keys."""

    return _isolation_report_from_rows(train_rows, dev_rows)


def _write_png_source(path: Path, image: SourceImage) -> None:
    mnist_io.write_png_gray(
        path,
        image.pixels,
        width=DIGIT_SIZE,
        height=DIGIT_SIZE,
    )


def write_evidence(
    pools: SourcePools,
    train_samples: Sequence[MovingMNISTSample],
    dev_samples: Sequence[MovingMNISTSample],
    *,
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    raw_root: str | os.PathLike[str],
    download_errors: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Write a new dedicated B3 evidence directory; never overwrite."""

    output = Path(output_dir)
    if output.exists():
        raise MovingMNISTError(
            "output",
            f"refusing to overwrite existing evidence path {str(output)!r}",
        )
    output.mkdir(parents=True, exist_ok=False)
    train_rows = [split_row_for_sample(sample) for sample in train_samples]
    dev_rows = [split_row_for_sample(sample) for sample in dev_samples]
    all_rows = train_rows + dev_rows
    validate_unique_content(all_rows)
    validate_split_manifest(all_rows)
    _isolation_report(train_samples, dev_samples)

    # The dedicated A4 manifest lives under this new evidence root, never in an
    # existing experiment's split.jsonl.
    write_split_manifest(all_rows, config_path, output)

    sequences_dir = output / "sequences"
    sequences_dir.mkdir(parents=True, exist_ok=True)
    for split, samples in (("train", train_samples), ("dev", dev_samples)):
        values = array("f")
        for sample in samples:
            values.extend(sample.frames)
        mnist_io.write_npy_float32(
            sequences_dir / f"{split}_sequences.npy",
            values,
            shape=(len(samples), TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE),
        )

    examples: list[dict[str, Any]] = []
    for split, samples in (("train", train_samples), ("dev", dev_samples)):
        selected = source_example_selection(pools, samples, split)
        directory = output / "source_examples" / split
        directory.mkdir(parents=True, exist_ok=True)
        for image in selected:
            filename = f"{split}-idx{image.canonical_index:06d}-{image.digest[:12]}.png"
            _write_png_source(directory / filename, image)
            examples.append(
                {
                    "suite": split,
                    "source_image_index": image.canonical_index,
                    "source_image_indices": list(image.indices),
                    "source_image_digest_sha256": image.digest,
                    "digit_label": image.label,
                    "pixels": image.pixels.hex(),
                    "image_file": f"source_examples/{split}/{filename}",
                }
            )
    with (output / "source_examples.csv").open("x", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "suite",
            "source_image_index",
            "source_image_indices",
            "source_image_digest_sha256",
            "digit_label",
            "image_file",
        ]
        import csv

        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for item in examples:
            writer.writerow(
                {
                    "suite": item["suite"],
                    "source_image_index": item["source_image_index"],
                    "source_image_indices": json.dumps(item["source_image_indices"]),
                    "source_image_digest_sha256": item["source_image_digest_sha256"],
                    "digit_label": item["digit_label"],
                    "image_file": item["image_file"],
                }
            )

    (output / "source_pool_summary.json").write_text(
        json.dumps(pools.summary(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "raw_manifest.json").write_text(
        json.dumps(
            raw_manifest(raw_root, download_errors=download_errors),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    isolation = _isolation_report(train_samples, dev_samples)
    (output / "isolation_report.json").write_text(
        json.dumps(isolation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    report = {
        "generator_version": GENERATOR_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "verification_version": VERIFICATION_VERSION,
        "protocol": PROTOCOL,
        "raw_root": str(raw_root),
        "train_samples": len(train_samples),
        "dev_samples": len(dev_samples),
        "train_source_examples": len([item for item in examples if item["suite"] == "train"]),
        "dev_source_examples": len([item for item in examples if item["suite"] == "dev"]),
        "source_pools": {
            "train": len(pools.train),
            "dev": len(pools.dev),
            "duplicates": pools.duplicate_index_count,
        },
        "isolation": isolation,
        "author_test_used_in_train_dev": False,
    }
    (output / "generation_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def _read_sequence_file(root: Path, split: str) -> tuple[array, int]:
    path = root / "sequences" / f"{split}_sequences.npy"
    values, shape = mnist_io.read_npy_float32(path)
    if (
        len(shape) != 5
        or shape[1:] != (TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE)
        or shape[0] < 0
    ):
        raise MovingMNISTError(
            "shape",
            f"{path.name} shape {shape} does not match "
            f"(N, {TOTAL_FRAMES}, 1, {IMAGE_SIZE}, {IMAGE_SIZE})",
        )
    return values, shape[0]


def _strict_mismatch(
    expected: Any,
    actual: Any,
    path: str = "",
) -> tuple[str, str] | None:
    """Return the first exact-type/value mismatch, including nested fields."""

    label = path or "<row>"
    if type(expected) is not type(actual):
        return (
            label,
            f"type {type(expected).__name__} does not match {type(actual).__name__}",
        )
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            missing = sorted(set(expected) - set(actual), key=repr)
            extra = sorted(set(actual) - set(expected), key=repr)
            parts: list[str] = []
            if missing:
                parts.append(f"missing keys {missing}")
            if extra:
                parts.append(f"unexpected keys {extra}")
            return label, "; ".join(parts)
        for key in sorted(expected, key=repr):
            child = f"{path}.{key}" if path else str(key)
            mismatch = _strict_mismatch(expected[key], actual[key], child)
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return label, f"length {len(expected)} does not match {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual)):
            child = f"{path}[{index}]"
            mismatch = _strict_mismatch(left, right, child)
            if mismatch is not None:
                return mismatch
        return None
    if expected != actual:
        return label, f"expected {expected!r}, found {actual!r}"
    return None


def _verify_expected_row(
    expected_row: Mapping[str, Any],
    actual_row: Mapping[str, Any],
    *,
    split: str,
    sample_index: int,
) -> None:
    mismatch = _strict_mismatch(expected_row, actual_row)
    if mismatch is not None:
        field, detail = mismatch
        raise MovingMNISTError(
            field,
            f"sample {split}[{sample_index}] field {field}: {detail}",
        )


def _indexed_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
    sequence_count: int,
) -> dict[int, Mapping[str, Any]]:
    if len(rows) != sequence_count:
        raise MovingMNISTError(
            "parameters.sample_index",
            f"sample {split}: {len(rows)} manifest rows but sequence file has "
            f"{sequence_count} samples",
        )
    indexed: dict[int, Mapping[str, Any]] = {}
    for position, row in enumerate(rows):
        parameters = row.get("parameters")
        if not isinstance(parameters, Mapping):
            raise MovingMNISTError(
                "parameters",
                f"sample {split}[row {position}] field parameters: must be an object",
            )
        sample_index = parameters.get("sample_index")
        if type(sample_index) is not int or sample_index < 0:
            raise MovingMNISTError(
                "parameters.sample_index",
                f"sample {split}[row {position}] field parameters.sample_index: "
                "must be a strict non-negative integer",
            )
        if sample_index in indexed:
            raise MovingMNISTError(
                "parameters.sample_index",
                f"sample {split}[{sample_index}] field parameters.sample_index: "
                "duplicate sample index",
            )
        indexed[sample_index] = row
    expected_indices = set(range(sequence_count))
    if set(indexed) != expected_indices:
        missing = sorted(expected_indices - set(indexed))
        extra = sorted(set(indexed) - expected_indices)
        raise MovingMNISTError(
            "parameters.sample_index",
            f"sample {split}: incomplete sample indices; missing={missing}, "
            f"extra={extra}",
        )
    return indexed


def verify_evidence_with_pools(
    pools: SourcePools,
    *,
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Verify ownership/reproducibility, rebuild, and hash every recorded sample.

    The outer split and strict integer sample index select the frozen sample for
    every row.  Rows are never treated as an index by position.  Regenerated
    rows are compared exactly (including types and all nested fields) before the
    recorded parameters are used for the retained direct-rebuild path.
    """

    root = Path(output_dir)
    rows = read_split_manifest(config_path, root)
    validate_unique_content(rows)
    validate_split_manifest(rows)
    grouped: dict[str, list[Mapping[str, Any]]] = {"train": [], "dev": []}
    for row in rows:
        if row["split"] not in grouped:
            raise MovingMNISTError("split", "evidence must contain only train/dev rows")
        grouped[row["split"]].append(row)
    if not grouped["train"] or not grouped["dev"]:
        raise MovingMNISTError("rows", "evidence must contain train and dev rows")

    rebuilt_counts = {"train": 0, "dev": 0}
    expected_samples: dict[str, list[MovingMNISTSample]] = {"train": [], "dev": []}
    for split in ("train", "dev"):
        values, sequence_count = _read_sequence_file(root, split)
        indexed = _indexed_rows(
            grouped[split],
            split=split,
            sequence_count=sequence_count,
        )
        for sample_index in range(sequence_count):
            row = indexed[sample_index]
            expected_sample = generate_sample(pools, split, sample_index)
            expected_samples[split].append(expected_sample)
            expected_row = split_row_for_sample(expected_sample)
            _verify_expected_row(
                expected_row,
                row,
                split=split,
                sample_index=sample_index,
            )
            try:
                rebuilt = _render_from_parameters(
                    row["parameters"],
                    pools,
                    expected_split=split,
                )
            except MovingMNISTError as error:
                raise MovingMNISTError(
                    error.field,
                    f"sample {split}[{sample_index}] field {error.field}: "
                    f"{error.message}",
                ) from None
            if row["parameters"].get("author_test_used") is not False:
                raise MovingMNISTError(
                    "parameters.author_test_used",
                    f"sample {split}[{sample_index}] field "
                    "parameters.author_test_used: local rows must not use author test",
                )
            start = sample_index * TOTAL_FRAMES * FRAME_PIXELS
            if start + TOTAL_FRAMES * FRAME_PIXELS > len(values):
                raise MovingMNISTError(
                    "reconstruction",
                    f"sample {split}[{sample_index}] field frames: outside sequence file",
                )
            for frame_index in range(TOTAL_FRAMES):
                offset = start + frame_index * FRAME_PIXELS
                stored_frame = values[offset : offset + FRAME_PIXELS]
                rebuilt_frame = rebuilt[
                    frame_index * FRAME_PIXELS : (frame_index + 1) * FRAME_PIXELS
                ]
                if any(
                    not math.isfinite(value) or not 0.0 <= value <= 1.0
                    for value in stored_frame
                ):
                    raise MovingMNISTError(
                        "pixels",
                        f"sample {split}[{sample_index}] field frames[{frame_index}]: "
                        "contains non-finite or out-of-range pixels",
                    )
                if stored_frame != rebuilt_frame:
                    raise MovingMNISTError(
                        "reconstruction",
                        f"sample {split}[{sample_index}] field frames[{frame_index}]: "
                        "does not rebuild from recorded parameters",
                    )
            hashes = pixel_hashes(rebuilt)
            for field_name, expected_hash in (
                ("source_sha256", hashes.source_sha256),
                ("protected_tail_sha256", hashes.protected_tail_sha256),
                ("target_sha256", hashes.target_sha256),
            ):
                if row[field_name] != expected_hash:
                    raise MovingMNISTError(
                        field_name,
                        f"sample {split}[{sample_index}] field {field_name}: "
                        "hash mismatch",
                    )
            if row["frame_ids"] != list(FRAME_IDS) or row["target_ids"] != list(TARGET_IDS):
                raise MovingMNISTError(
                    "frames",
                    f"sample {split}[{sample_index}] field frames: frame alignment mismatch",
                )
            if row["origin"] != ORIGIN:
                raise MovingMNISTError(
                    "origin",
                    f"sample {split}[{sample_index}] field origin: mismatch",
                )
            if row["frame_ids"][-1] + 1 != row["target_ids"][0]:
                raise MovingMNISTError(
                    "target",
                    f"sample {split}[{sample_index}] field target_ids: suffix mismatch",
                )
            rebuilt_counts[split] += 1

    isolation = _isolation_report(
        expected_samples["train"],
        expected_samples["dev"],
    )
    return {
        "success": True,
        "verification_version": VERIFICATION_VERSION,
        "rows": len(rows),
        "train_samples": len(grouped["train"]),
        "dev_samples": len(grouped["dev"]),
        "rebuilt": rebuilt_counts,
        "source_pool_digest_intersection": isolation["source_digest_intersection"],
        "digit_combo_intersection": isolation["digit_combo_intersection"],
        "trajectory_intersection": isolation["trajectory_intersection"],
        "author_test_used": False,
    }


def verify_evidence(
    *,
    raw_root: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Validate raw MNIST then verify A4 rows and direct sample reconstruction."""

    pools = load_source_pools(raw_root)
    return verify_evidence_with_pools(
        pools,
        output_dir=output_dir,
        config_path=config_path,
    )


def read_author_test_sequences(*_args: Any, **_kwargs: Any) -> Any:
    """Sealed author-test access is deliberately disabled before E4 freeze."""

    raise MovingMNISTError(
        "sealed",
        "the author Moving MNIST test file is sealed; access is disabled "
        "before E4 freeze and the B3 train/dev protocol never uses it",
    )


def refresh_raw_manifest(
    raw_root: str | os.PathLike[str],
    *,
    download_errors: Mapping[str, str] | None = None,
    author_expected_bytes: int | None = None,
    baseline_manifest: Mapping[str, Any] | None | object = _LOAD_MANIFEST,
    verified_author_sha256: str | None = None,
) -> dict[str, Any]:
    """Re-measure raw files, refresh a non-conflicting manifest, keep history.

    A sealed author baseline that no longer matches current bytes raises a
    ``sealed_conflict`` and leaves ``raw_manifest.json`` untouched.
    """

    root = Path(raw_root)
    baseline = (
        _load_existing_raw_manifest(root)
        if baseline_manifest is _LOAD_MANIFEST
        else baseline_manifest
    )
    manifest = raw_manifest(
        root,
        download_errors=download_errors,
        baseline_manifest=baseline,
        history=_manifest_history_for_write(baseline),
        author_expected_bytes=author_expected_bytes,
        verified_author_sha256=verified_author_sha256,
    )
    author_info = _artifact_info(manifest, "moving_mnist_author_test")
    if author_info and (
        author_info.get("conflict")
        or author_info.get("status") in AUTHOR_CONFLICT_STATUSES
    ):
        raise MovingMNISTError(
            "sealed_conflict",
            f"author status={author_info.get('status')}; sealed baseline "
            f"SHA-256={author_info.get('sealed_baseline_sha256')}; "
            "manifest baseline was not overwritten",
        )
    manifest_path = root / "raw_manifest.json"
    _write_text_atomic(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    return manifest


def _write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(temporary, path)


def _write_fetch_errors(root: Path, errors: Mapping[str, str]) -> Path:
    path = root / "fetch_errors.log"
    _write_text_atomic(
        path,
        "\n".join(f"{key}: {message}" for key, message in sorted(errors.items()))
        + "\n",
    )
    return path


def fetch_mnist(
    raw_root: str | os.PathLike[str],
    *,
    include_author_test: bool = False,
    author_expected_bytes: int | None = None,
    timeout: float = 120.0,
    allow_resume: bool = True,
) -> dict[str, Any]:
    """Explicitly fetch public MNIST train files and optionally seal the author test.

    The current manifest is always re-measured.  A sealed author baseline is
    preserved: matching bytes reuse it, while changed/missing bytes are a
    conflict that does not overwrite the baseline manifest.  Non-sealed changes
    refresh the manifest and retain prior snapshots in ``history``.
    """

    root = Path(raw_root)
    root.mkdir(parents=True, exist_ok=True)
    baseline = _load_existing_raw_manifest(root)
    author_artifact = ARTIFACT_BY_KEY["moving_mnist_author_test"]
    author_expected, _, _ = _effective_expected_bytes(
        author_artifact,
        author_expected_bytes,
    )
    baseline_author_sha = _sealed_author_sha(
        baseline,
        expected_bytes=author_expected,
    )
    author_transfer_sha: str | None = None
    errors: dict[str, str] = {}
    for key in ("mnist_train_images", "mnist_train_labels"):
        artifact = ARTIFACT_BY_KEY[key]
        destination = root / artifact.relative_path
        try:
            mnist_io.download_url(
                artifact.url,
                destination,
                expected_md5=artifact.expected_md5,
                expected_bytes=artifact.expected_bytes,
                timeout=timeout,
                allow_resume=allow_resume,
            )
        except (MnistIOError, OSError, http.client.HTTPException) as error:
            errors[key] = f"{type(error).__name__}: {error}"
    if include_author_test:
        destination = root / author_artifact.relative_path
        try:
            # Length/hash validation only; never inspect the NPY header or payload.
            result = mnist_io.download_url(
                author_artifact.url,
                destination,
                expected_sha256=baseline_author_sha,
                expected_bytes=author_expected,
                timeout=timeout,
                allow_resume=allow_resume,
            )
            if result.get("verified_complete_transfer"):
                candidate = _sha256_text(result.get("sha256"))
                if candidate is not None:
                    author_transfer_sha = candidate
        except (MnistIOError, OSError, http.client.HTTPException) as error:
            errors["moving_mnist_author_test"] = f"{type(error).__name__}: {error}"

    try:
        manifest = refresh_raw_manifest(
            root,
            download_errors=errors,
            author_expected_bytes=author_expected_bytes,
            baseline_manifest=baseline,
            verified_author_sha256=author_transfer_sha,
        )
    except MovingMNISTError as error:
        if error.field == "sealed_conflict":
            conflict_errors = dict(errors)
            conflict_errors["sealed_author_conflict"] = error.message
            _write_fetch_errors(root, conflict_errors)
        raise
    if errors:
        _write_fetch_errors(root, errors)
        raise MovingMNISTError(
            "download",
            "one or more explicit downloads failed; see raw_manifest.json and "
            "fetch_errors.log",
        )
    return manifest


def _normalized_splits(
    train_samples: Sequence[MovingMNISTSample],
    dev_samples: Sequence[MovingMNISTSample],
) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    return (
        [split_row_for_sample(sample) for sample in train_samples],
        [split_row_for_sample(sample) for sample in dev_samples],
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m temporal_review.moving_mnist",
        description=(
            "B3 public Moving MNIST access and isolated local-protocol samples. "
            "Network and writes occur only through explicit subcommands and paths."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="explicitly fetch public MNIST train files")
    fetch.add_argument("--raw-root", required=True, type=Path)
    fetch.add_argument(
        "--include-author-test",
        action="store_true",
        help="also stream-hash/seal the author test file; never decode it",
    )

    check = subparsers.add_parser("check-raw", help="offline validate raw MNIST IDX files")
    check.add_argument("--raw-root", required=True, type=Path)

    generate = subparsers.add_parser("generate", help="generate isolated train/dev samples")
    generate.add_argument("--raw-root", required=True, type=Path)
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--config", required=True, type=Path)
    generate.add_argument("--train-samples", type=int, default=DEFAULT_TRAIN_SAMPLES)
    generate.add_argument("--dev-samples", type=int, default=DEFAULT_DEV_SAMPLES)

    verify = subparsers.add_parser("verify", help="verify A4 manifest and direct rebuild")
    verify.add_argument("--raw-root", required=True, type=Path)
    verify.add_argument("--output", required=True, type=Path)
    verify.add_argument("--config", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            manifest = fetch_mnist(
                args.raw_root,
                include_author_test=args.include_author_test,
            )
            print(
                "fetch_ok "
                + " ".join(
                    f"{item['key']}={item['status']}"
                    for item in manifest["artifacts"]
                )
            )
            return 0
        if args.command == "check-raw":
            pools = load_source_pools(args.raw_root)
            manifest = raw_manifest(args.raw_root)
            print(
                "raw_ok "
                f"unique_images={pools.unique_image_count} "
                f"train={len(pools.train)} dev={len(pools.dev)} "
                f"author_test={next(item['status'] for item in manifest['artifacts'] if item['key'] == 'moving_mnist_author_test')}"
            )
            return 0
        if args.command == "generate":
            train_count = _count_or_error(args.train_samples, "train_samples")
            dev_count = _count_or_error(args.dev_samples, "dev_samples")
            pools = load_source_pools(args.raw_root)
            train_samples = list(iter_samples(pools, "train", count=train_count))
            dev_samples = list(iter_samples(pools, "dev", count=dev_count))
            report = write_evidence(
                pools,
                train_samples,
                dev_samples,
                output_dir=args.output,
                config_path=args.config,
                raw_root=args.raw_root,
            )
            print(
                "generate_ok "
                f"output={args.output} train={report['train_samples']} "
                f"dev={report['dev_samples']} "
                f"train_sources={report['train_source_examples']} "
                f"dev_sources={report['dev_source_examples']} "
                f"author_test_used={report['author_test_used_in_train_dev']}"
            )
            return 0
        if args.command == "verify":
            report = verify_evidence(
                raw_root=args.raw_root,
                output_dir=args.output,
                config_path=args.config,
            )
            print(
                "verify_ok "
                f"rows={report['rows']} train={report['train_samples']} "
                f"dev={report['dev_samples']} rebuilt={report['rebuilt']}"
            )
            return 0
        parser.error("unknown command")
    except (MovingMNISTError, MnistIOError, RecordError, OSError) as error:
        print(f"moving_mnist_error: {error}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess tests
    sys.exit(main())
