"""Pilot record schemas, validation, and read/write helpers.

All records in this module are synthetic-fixture interfaces.  The module does
not generate data, perturbations, models, metrics, or statistics.  Validation
and reading are side-effect-free; only the explicit ``write_*`` functions
create files or directories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .bootstrap import load_config, validate_config

SCHEMA_VERSION = 1

ALLOWED_SPLITS = ("train", "dev", "pilot_check")
EVALUATION_SPLITS = ("dev", "pilot_check")
REQUIRED_CONTEXTS = (2, 10)
PREDICTION_LENGTH = 10
TRAIN_SEED = 2024
SHUFFLE_REPEATS = 5
PERMUTATION_SIZE = 8
MIN_ORIGIN = 9

PERTURBATIONS = ("clean", "shuffle", "reverse", "fill")
OPTIONAL_PERTURBATIONS = ("reverse", "fill")

RUN_RECORD_TYPES = ("synthetic_fixture", "formal_run")
RUN_STATUSES = ("success", "failed")
FAILED_STATUS = "failed"

SPLIT_MANIFEST_FILENAME = "split.jsonl"
RUN_MANIFEST_FILENAME = "run.json"
METRICS_FILENAME = "metrics.csv"

SPLIT_REQUIRED_FIELDS = (
    "dataset",
    "split",
    "source_id",
    "subject_id",
    "group_id",
    "sample_id",
    "origin",
    "frame_ids",
    "target_ids",
    "source_sha256",
    "fps",
    "preprocessing_version",
    "pair_id",
    "generator_seed",
    "generator_version",
    "parameters",
    "protected_tail_sha256",
    "target_sha256",
)

RUN_REQUIRED_FIELDS = (
    "schema_version",
    "run_id",
    "record_type",
    "dataset",
    "model",
    "seed",
    "context",
    "prediction_length",
    "config_sha256",
    "data_sha256",
    "git_sha",
    "environment",
    "device",
    "updates",
    "selection_rule",
    "dev_metric",
    "elapsed_seconds",
    "peak_memory_bytes",
    "status",
    "failure_reason",
)

METRICS_REQUIRED_FIELDS = (
    "run_id",
    "dataset",
    "split",
    "source_id",
    "group_id",
    "sample_id",
    "origin",
    "target_ids",
    "seed",
    "model",
    "context",
    "horizon",
    "perturbation",
    "repeat",
    "mse",
    "mae",
    "perturbation_seed",
    "permutation",
    "protected_tail_sha256",
    "target_sha256",
    "pixels_changed",
)

_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_GIT_SHA_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_INTEGER_RE = re.compile(r"[+-]?[0-9]+\Z")
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}
_METRICS_STRING_FIELDS = {
    "run_id",
    "dataset",
    "split",
    "source_id",
    "group_id",
    "sample_id",
    "model",
    "perturbation",
    "protected_tail_sha256",
    "target_sha256",
}
_METRICS_INT_FIELDS = {
    "origin",
    "seed",
    "context",
    "horizon",
    "repeat",
    "pixels_changed",
}
_METRICS_NUMBER_FIELDS = {"mse", "mae"}
_METRICS_LIST_FIELDS = {"target_ids", "permutation"}


class RecordError(ValueError):
    """A record problem tied to a source, line or record key, and field."""

    def __init__(
        self,
        field: str,
        message: str,
        *,
        source: str | None = None,
        line: int | None = None,
        record_key: str | None = None,
    ) -> None:
        self.field = field
        self.message = message
        self.source = source
        self.line = line
        self.record_key = record_key
        parts: list[str] = []
        if source is not None:
            parts.append(str(source))
        if line is not None:
            parts.append(f"line {line}")
        if record_key is not None:
            parts.append(f"record {record_key}")
        parts.append(f"field {field}")
        super().__init__(f"{', '.join(parts)}: {message}")


@dataclass(frozen=True)
class BatchArray:
    """A minimal tensor-like value used by ``validate_batch``.

    ``values`` is a nested list matching ``shape``.  The class is only a
    standard-library container; no tensor library is used.
    """

    shape: tuple[int, ...]
    dtype: str
    values: Any


@dataclass(frozen=True)
class EvaluationSummary:
    """Counts returned by ``validate_evaluation`` for one comparison set."""

    sample_count: int
    row_count: int
    clean_rows: int
    shuffle_rows: int
    optional_rows: int
    run_count: int
    dataset_count: int


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _label(record: object, fields: Sequence[str]) -> str | None:
    if not isinstance(record, Mapping):
        return None
    parts: list[str] = []
    for field in fields:
        if field in record and record[field] is not None:
            parts.append(str(record[field]))
    return ":".join(parts) if parts else None


def _require_record(record: object, *, field: str = "record", source: str | None = None) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise RecordError(field, "must be a JSON object", source=source)
    return record


def _require_fields(
    record: Mapping[str, Any],
    fields: Sequence[str],
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    for field in fields:
        if field not in record:
            raise RecordError(
                field,
                "required field is missing",
                source=source,
                line=line,
                record_key=record_key,
            )


def _validate_json_value(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise RecordError(
                field,
                "must be finite; NaN and infinity are not allowed",
                source=source,
                line=line,
                record_key=record_key,
            )
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(
                item,
                f"{field}[{index}]",
                source=source,
                line=line,
                record_key=record_key,
            )
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise RecordError(
                    field,
                    "JSON object keys must be strings",
                    source=source,
                    line=line,
                    record_key=record_key,
                )
            _validate_json_value(
                item,
                f"{field}.{key}",
                source=source,
                line=line,
                record_key=record_key,
            )
        return
    raise RecordError(
        field,
        "must contain only JSON-compatible values",
        source=source,
        line=line,
        record_key=record_key,
    )


def _validate_extra_fields(
    record: Mapping[str, Any],
    known_fields: Sequence[str],
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    known = set(known_fields)
    for key, value in record.items():
        if key in known:
            continue
        if not isinstance(key, str):
            raise RecordError(
                "record",
                "field names must be strings",
                source=source,
                line=line,
                record_key=record_key,
            )
        _validate_json_value(
            value,
            key,
            source=source,
            line=line,
            record_key=record_key,
        )


def _require_text(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RecordError(
            field,
            "must be a non-empty string",
            source=source,
            line=line,
            record_key=record_key,
        )
    return value


def _require_optional_text(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> str | None:
    if value is None:
        return None
    return _require_text(value, field, source=source, line=line, record_key=record_key)


def _require_int(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> int:
    if not _is_strict_int(value):
        raise RecordError(
            field,
            "must be a strict integer; booleans are not accepted",
            source=source,
            line=line,
            record_key=record_key,
        )
    return value


def _require_int_at_least(
    value: Any,
    field: str,
    minimum: int,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> int:
    number = _require_int(value, field, source=source, line=line, record_key=record_key)
    if number < minimum:
        raise RecordError(
            field,
            f"must be at least {minimum}",
            source=source,
            line=line,
            record_key=record_key,
        )
    return number


def _require_exact_int(
    value: Any,
    field: str,
    expected: int,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> int:
    number = _require_int(value, field, source=source, line=line, record_key=record_key)
    if number != expected:
        raise RecordError(
            field,
            f"must equal {expected}",
            source=source,
            line=line,
            record_key=record_key,
        )
    return number


def _require_number(
    value: Any,
    field: str,
    *,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> int | float:
    if type(value) not in (int, float):
        raise RecordError(
            field,
            "must be a finite number; booleans are not accepted",
            source=source,
            line=line,
            record_key=record_key,
        )
    if not math.isfinite(value):  # type: ignore[arg-type]
        raise RecordError(
            field,
            "must be finite; NaN and infinity are not allowed",
            source=source,
            line=line,
            record_key=record_key,
        )
    if minimum is not None:
        if exclusive_minimum and value <= minimum:  # type: ignore[operator]
            raise RecordError(
                field,
                f"must be greater than {minimum}",
                source=source,
                line=line,
                record_key=record_key,
            )
        if not exclusive_minimum and value < minimum:  # type: ignore[operator]
            raise RecordError(
                field,
                f"must be at least {minimum}",
                source=source,
                line=line,
                record_key=record_key,
            )
    return value


def _require_sha256(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> str:
    if not isinstance(value, str) or not _HASH_RE.fullmatch(value):
        raise RecordError(
            field,
            "must be 64 lowercase hexadecimal characters",
            source=source,
            line=line,
            record_key=record_key,
        )
    return value


def _require_git_sha(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> str:
    if not isinstance(value, str) or not _GIT_SHA_RE.fullmatch(value):
        raise RecordError(
            field,
            "must be a 40- or 64-character lowercase hexadecimal Git revision",
            source=source,
            line=line,
            record_key=record_key,
        )
    return value


def _require_int_list(
    value: Any,
    field: str,
    length: int,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> list[int]:
    if not isinstance(value, list):
        raise RecordError(
            field,
            "must be a JSON array of integers",
            source=source,
            line=line,
            record_key=record_key,
        )
    if len(value) != length:
        raise RecordError(
            field,
            f"must contain exactly {length} integers",
            source=source,
            line=line,
            record_key=record_key,
        )
    for item in value:
        if not _is_strict_int(item):
            raise RecordError(
                field,
                "must contain only strict integers; booleans are not accepted",
                source=source,
                line=line,
                record_key=record_key,
            )
    return value


def _require_run_id(
    value: Any,
    *,
    field: str = "run_id",
    source: str | None = None,
    line: int | None = None,
) -> str:
    record_key = value if isinstance(value, str) else None
    if not isinstance(value, str) or not value.strip():
        raise RecordError(field, "must be a non-empty safe directory name", source=source, line=line, record_key=record_key)
    if value in (".", ".."):
        raise RecordError(field, "must not be '.' or '..'", source=source, line=line, record_key=record_key)
    if "/" in value or "\\" in value or ":" in value or "\x00" in value:
        raise RecordError(field, "must not contain path separators, a drive letter, or ':'", source=source, line=line, record_key=record_key)
    if any(character in value for character in '<>"|?*'):
        raise RecordError(field, "must not contain characters reserved by common filesystems", source=source, line=line, record_key=record_key)
    if value != value.strip() or value.endswith("."):
        raise RecordError(field, "must not have leading/trailing whitespace or a trailing dot", source=source, line=line, record_key=record_key)
    if any(ord(character) < 32 or ord(character) == 127 for character in value):
        raise RecordError(field, "must not contain control characters", source=source, line=line, record_key=record_key)
    if len(value) > 255:
        raise RecordError(field, "must be at most 255 characters", source=source, line=line, record_key=record_key)
    if value.casefold() == METRICS_FILENAME.casefold():
        raise RecordError(field, f"must not collide with the reserved {METRICS_FILENAME} file", source=source, line=line, record_key=record_key)
    if value.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise RecordError(field, "must not be a Windows reserved device name", source=source, line=line, record_key=record_key)
    if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise RecordError(field, "must not be an absolute path", source=source, line=line, record_key=record_key)
    return value


def _require_environment(
    value: Any,
    field: str = "environment",
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    if isinstance(value, str):
        _require_text(value, field, source=source, line=line, record_key=record_key)
        return
    if isinstance(value, dict):
        if not value:
            raise RecordError(field, "must not be an empty object", source=source, line=line, record_key=record_key)
        _validate_json_value(value, field, source=source, line=line, record_key=record_key)
        return
    raise RecordError(
        field,
        "must be a non-empty string or JSON object",
        source=source,
        line=line,
        record_key=record_key,
    )


def _require_nonempty_object(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    if not isinstance(value, dict) or not value:
        raise RecordError(
            field,
            "must be a non-empty JSON object",
            source=source,
            line=line,
            record_key=record_key,
        )
    _validate_json_value(value, field, source=source, line=line, record_key=record_key)


def _require_permutation(
    value: Any,
    field: str,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> tuple[int, ...]:
    permutation = _require_int_list(
        value,
        field,
        PERMUTATION_SIZE,
        source=source,
        line=line,
        record_key=record_key,
    )
    if sorted(permutation) != list(range(PERMUTATION_SIZE)):
        raise RecordError(
            field,
            "must be a permutation of indices 0 through 7",
            source=source,
            line=line,
            record_key=record_key,
        )
    if tuple(permutation) == tuple(range(PERMUTATION_SIZE)):
        raise RecordError(
            field,
            "must not be the identity permutation",
            source=source,
            line=line,
            record_key=record_key,
        )
    return tuple(permutation)


def _require_origins_frames(
    origin: int,
    record: Mapping[str, Any],
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> None:
    frame_ids = _require_int_list(
        record["frame_ids"],
        "frame_ids",
        10,
        source=source,
        line=line,
        record_key=record_key,
    )
    target_ids = _require_int_list(
        record["target_ids"],
        "target_ids",
        10,
        source=source,
        line=line,
        record_key=record_key,
    )
    expected_frames = list(range(origin - 9, origin + 1))
    expected_targets = list(range(origin + 1, origin + 11))
    if frame_ids != expected_frames:
        raise RecordError(
            "frame_ids",
            "must be 10 consecutive frame numbers ending at origin",
            source=source,
            line=line,
            record_key=record_key,
        )
    if target_ids != expected_targets:
        raise RecordError(
            "target_ids",
            "must be the 10 consecutive frames immediately after origin",
            source=source,
            line=line,
            record_key=record_key,
        )


def _require_metric_targets(
    origin: int,
    target_ids: Any,
    *,
    source: str | None = None,
    line: int | None = None,
    record_key: str | None = None,
) -> list[int]:
    targets = _require_int_list(
        target_ids,
        "target_ids",
        10,
        source=source,
        line=line,
        record_key=record_key,
    )
    if targets != list(range(origin + 1, origin + 11)):
        raise RecordError(
            "target_ids",
            "must be the 10 consecutive frames immediately after origin",
            source=source,
            line=line,
            record_key=record_key,
        )
    return targets


# ---------------------------------------------------------------------------
# Split manifest
# ---------------------------------------------------------------------------


def _validate_split_record(
    record: object,
    *,
    source: str | None = None,
    line: int | None = None,
) -> None:
    if not isinstance(record, dict):
        raise RecordError("record", "must be a JSON object", source=source, line=line)
    record_key = _label(record, ("sample_id",))
    _require_fields(record, SPLIT_REQUIRED_FIELDS, source=source, line=line, record_key=record_key)

    _require_text(record["dataset"], "dataset", source=source, line=line, record_key=record_key)
    split = _require_text(record["split"], "split", source=source, line=line, record_key=record_key)
    if split not in ALLOWED_SPLITS:
        raise RecordError(
            "split",
            f"must be one of {', '.join(ALLOWED_SPLITS)}; test and formal are forbidden",
            source=source,
            line=line,
            record_key=record_key,
        )
    _require_text(record["source_id"], "source_id", source=source, line=line, record_key=record_key)
    _require_optional_text(record["subject_id"], "subject_id", source=source, line=line, record_key=record_key)
    _require_text(record["group_id"], "group_id", source=source, line=line, record_key=record_key)
    _require_text(record["sample_id"], "sample_id", source=source, line=line, record_key=record_key)

    origin = _require_int_at_least(
        record["origin"],
        "origin",
        MIN_ORIGIN,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_origins_frames(origin, record, source=source, line=line, record_key=record_key)
    _require_sha256(record["source_sha256"], "source_sha256", source=source, line=line, record_key=record_key)
    _require_number(
        record["fps"],
        "fps",
        minimum=0,
        exclusive_minimum=True,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_text(
        record["preprocessing_version"],
        "preprocessing_version",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_optional_text(record["pair_id"], "pair_id", source=source, line=line, record_key=record_key)
    _require_int(record["generator_seed"], "generator_seed", source=source, line=line, record_key=record_key)
    _require_text(
        record["generator_version"],
        "generator_version",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_nonempty_object(
        record["parameters"],
        "parameters",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_sha256(
        record["protected_tail_sha256"],
        "protected_tail_sha256",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_sha256(record["target_sha256"], "target_sha256", source=source, line=line, record_key=record_key)
    _validate_extra_fields(
        record,
        SPLIT_REQUIRED_FIELDS,
        source=source,
        line=line,
        record_key=record_key,
    )


def _check_split_manifest_rows(records: Sequence[dict[str, Any]], *, source: str | None = None) -> None:
    if not records:
        raise RecordError("records", "split manifest must not be empty", source=source)

    sample_keys: dict[tuple[str, str], str] = {}
    origin_keys: dict[tuple[str, str, int], str] = {}
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    source_digests: dict[tuple[str, str], set[str]] = defaultdict(set)

    for record in records:
        record_key = record["sample_id"]
        dataset = record["dataset"]
        split = record["split"]

        sample_key = (dataset, record["sample_id"])
        if sample_key in sample_keys:
            raise RecordError(
                "sample_id",
                "duplicate sample_id in the split manifest",
                source=source,
                record_key=record_key,
            )
        sample_keys[sample_key] = record_key

        origin_key = (dataset, record["source_id"], record["origin"])
        if origin_key in origin_keys:
            raise RecordError(
                "origin",
                "duplicate prediction origin for the same dataset and source_id",
                source=source,
                record_key=record_key,
            )
        origin_keys[origin_key] = record_key

        checks = (
            ("group_id", groups[(dataset, record["group_id"])], record["group_id"]),
            ("source_id", sources[(dataset, record["source_id"])], record["source_id"]),
            ("source_sha256", source_digests[(dataset, record["source_sha256"])], record["source_sha256"]),
        )
        for field, seen_splits, value in checks:
            if seen_splits and split not in seen_splits:
                raise RecordError(
                    field,
                    "must not appear in more than one split within the same dataset",
                    source=source,
                    record_key=record_key,
                )
            seen_splits.add(split)


def validate_split_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str | None = None,
) -> None:
    """Validate split-manifest rows, including uniqueness and split leakage."""

    records = _as_record_list(rows, "split manifest", source=source)
    for record in records:
        _validate_split_record(record, source=source)
    _check_split_manifest_rows(records, source=source)


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------


def _validate_run_record(
    record: object,
    *,
    source: str | None = None,
    line: int | None = None,
) -> None:
    if not isinstance(record, dict):
        raise RecordError("record", "must be a JSON object", source=source, line=line)
    run_id = record.get("run_id")
    record_key = str(run_id) if run_id is not None else None
    _require_fields(record, RUN_REQUIRED_FIELDS, source=source, line=line, record_key=record_key)

    _require_exact_int(
        record["schema_version"],
        "schema_version",
        SCHEMA_VERSION,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_run_id(record["run_id"], source=source, line=line)
    _require_text(record["record_type"], "record_type", source=source, line=line, record_key=record_key)
    if record["record_type"] not in RUN_RECORD_TYPES:
        raise RecordError(
            "record_type",
            f"must be one of {', '.join(RUN_RECORD_TYPES)}",
            source=source,
            line=line,
            record_key=record_key,
        )
    _require_text(record["dataset"], "dataset", source=source, line=line, record_key=record_key)
    _require_text(record["model"], "model", source=source, line=line, record_key=record_key)
    _require_exact_int(
        record["seed"],
        "seed",
        TRAIN_SEED,
        source=source,
        line=line,
        record_key=record_key,
    )
    context = _require_int(
        record["context"],
        "context",
        source=source,
        line=line,
        record_key=record_key,
    )
    if context not in REQUIRED_CONTEXTS:
        raise RecordError(
            "context",
            f"must be one of {REQUIRED_CONTEXTS}",
            source=source,
            line=line,
            record_key=record_key,
        )
    _require_exact_int(
        record["prediction_length"],
        "prediction_length",
        PREDICTION_LENGTH,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_sha256(record["config_sha256"], "config_sha256", source=source, line=line, record_key=record_key)
    _require_sha256(record["data_sha256"], "data_sha256", source=source, line=line, record_key=record_key)
    _require_git_sha(record["git_sha"], "git_sha", source=source, line=line, record_key=record_key)
    _require_environment(
        record["environment"],
        "environment",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_text(record["device"], "device", source=source, line=line, record_key=record_key)

    status = _require_text(record["status"], "status", source=source, line=line, record_key=record_key)
    if status not in RUN_STATUSES:
        raise RecordError(
            "status",
            f"must be one of {', '.join(RUN_STATUSES)}",
            source=source,
            line=line,
            record_key=record_key,
        )
    _require_text(
        record["selection_rule"],
        "selection_rule",
        source=source,
        line=line,
        record_key=record_key,
    )

    failed = status == FAILED_STATUS
    updates = record["updates"]
    if updates is None:
        if not failed:
            raise RecordError(
                "updates",
                "must be an integer for successful runs",
                source=source,
                line=line,
                record_key=record_key,
            )
    else:
        _require_int_at_least(updates, "updates", 0, source=source, line=line, record_key=record_key)

    for field in ("dev_metric", "elapsed_seconds"):
        value = record[field]
        if value is None:
            if not failed:
                raise RecordError(
                    field,
                    "must be a finite number for successful runs",
                    source=source,
                    line=line,
                    record_key=record_key,
                )
        else:
            _require_number(
                value,
                field,
                minimum=0,
                source=source,
                line=line,
                record_key=record_key,
            )

    peak = record["peak_memory_bytes"]
    if peak is None:
        if not failed:
            raise RecordError(
                "peak_memory_bytes",
                "must be an integer for successful runs",
                source=source,
                line=line,
                record_key=record_key,
            )
    else:
        _require_int_at_least(
            peak,
            "peak_memory_bytes",
            0,
            source=source,
            line=line,
            record_key=record_key,
        )

    failure_reason = record["failure_reason"]
    if failed:
        _require_text(
            failure_reason,
            "failure_reason",
            source=source,
            line=line,
            record_key=record_key,
        )
    elif failure_reason is not None:
        raise RecordError(
            "failure_reason",
            "must be null for successful runs",
            source=source,
            line=line,
            record_key=record_key,
        )

    _validate_extra_fields(
        record,
        RUN_REQUIRED_FIELDS,
        source=source,
        line=line,
        record_key=record_key,
    )


def validate_run_manifest(
    manifest: Mapping[str, Any],
    *,
    source: str | None = None,
) -> None:
    """Validate one run manifest record without touching the filesystem."""

    _validate_run_record(manifest, source=source)


# ---------------------------------------------------------------------------
# Metrics table
# ---------------------------------------------------------------------------


def _metric_label(record: object) -> str | None:
    if not isinstance(record, Mapping):
        return None
    parts: list[str] = []
    for field in ("run_id", "sample_id", "origin", "horizon", "perturbation", "repeat"):
        if field in record and record[field] is not None:
            parts.append(f"{field}={record[field]}")
    return ", ".join(parts) if parts else None


def _validate_metrics_record(
    record: object,
    *,
    source: str | None = None,
    line: int | None = None,
) -> None:
    if not isinstance(record, dict):
        raise RecordError("record", "must be a JSON object", source=source, line=line)
    record_key = _metric_label(record)
    _require_fields(record, METRICS_REQUIRED_FIELDS, source=source, line=line, record_key=record_key)

    _require_run_id(record["run_id"], source=source, line=line)
    _require_text(record["dataset"], "dataset", source=source, line=line, record_key=record_key)
    split = _require_text(record["split"], "split", source=source, line=line, record_key=record_key)
    if split not in ALLOWED_SPLITS:
        raise RecordError(
            "split",
            f"must be one of {', '.join(ALLOWED_SPLITS)}; test and formal are forbidden",
            source=source,
            line=line,
            record_key=record_key,
        )
    _require_text(record["source_id"], "source_id", source=source, line=line, record_key=record_key)
    _require_text(record["group_id"], "group_id", source=source, line=line, record_key=record_key)
    _require_text(record["sample_id"], "sample_id", source=source, line=line, record_key=record_key)

    origin = _require_int_at_least(
        record["origin"],
        "origin",
        MIN_ORIGIN,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_metric_targets(
        origin,
        record["target_ids"],
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_exact_int(
        record["seed"],
        "seed",
        TRAIN_SEED,
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_text(record["model"], "model", source=source, line=line, record_key=record_key)
    context = _require_int(record["context"], "context", source=source, line=line, record_key=record_key)
    if context not in REQUIRED_CONTEXTS:
        raise RecordError(
            "context",
            f"must be one of {REQUIRED_CONTEXTS}",
            source=source,
            line=line,
            record_key=record_key,
        )
    horizon = _require_int(record["horizon"], "horizon", source=source, line=line, record_key=record_key)
    if horizon < 1 or horizon > PREDICTION_LENGTH:
        raise RecordError(
            "horizon",
            f"must be between 1 and {PREDICTION_LENGTH}",
            source=source,
            line=line,
            record_key=record_key,
        )
    perturbation = _require_text(
        record["perturbation"],
        "perturbation",
        source=source,
        line=line,
        record_key=record_key,
    )
    if perturbation not in PERTURBATIONS:
        raise RecordError(
            "perturbation",
            f"must be one of {', '.join(PERTURBATIONS)}",
            source=source,
            line=line,
            record_key=record_key,
        )
    repeat = _require_int_at_least(
        record["repeat"],
        "repeat",
        0,
        source=source,
        line=line,
        record_key=record_key,
    )

    _require_number(record["mse"], "mse", minimum=0, source=source, line=line, record_key=record_key)
    _require_number(record["mae"], "mae", minimum=0, source=source, line=line, record_key=record_key)
    _require_sha256(
        record["protected_tail_sha256"],
        "protected_tail_sha256",
        source=source,
        line=line,
        record_key=record_key,
    )
    _require_sha256(record["target_sha256"], "target_sha256", source=source, line=line, record_key=record_key)
    pixels_changed = _require_int_at_least(
        record["pixels_changed"],
        "pixels_changed",
        0,
        source=source,
        line=line,
        record_key=record_key,
    )

    perturbation_seed = record["perturbation_seed"]
    permutation = record["permutation"]

    if perturbation == "clean":
        if repeat != 0:
            raise RecordError(
                "repeat",
                "clean rows must use repeat=0",
                source=source,
                line=line,
                record_key=record_key,
            )
        if perturbation_seed is not None:
            raise RecordError(
                "perturbation_seed",
                "clean rows must not have random parameters",
                source=source,
                line=line,
                record_key=record_key,
            )
        if permutation is not None:
            raise RecordError(
                "permutation",
                "clean rows must not have random parameters",
                source=source,
                line=line,
                record_key=record_key,
            )
        if pixels_changed != 0:
            raise RecordError(
                "pixels_changed",
                "clean rows must report pixels_changed=0",
                source=source,
                line=line,
                record_key=record_key,
            )
    elif perturbation == "shuffle":
        if context != 10:
            raise RecordError(
                "context",
                "shuffle rows are evaluated only for the long-window context (10)",
                source=source,
                line=line,
                record_key=record_key,
            )
        if repeat < 1 or repeat > SHUFFLE_REPEATS:
            raise RecordError(
                "repeat",
                f"shuffle repeats must be between 1 and {SHUFFLE_REPEATS}",
                source=source,
                line=line,
                record_key=record_key,
            )
        _require_int(
            perturbation_seed,
            "perturbation_seed",
            source=source,
            line=line,
            record_key=record_key,
        )
        _require_permutation(
            permutation,
            "permutation",
            source=source,
            line=line,
            record_key=record_key,
        )
    else:
        if context != 10:
            raise RecordError(
                "context",
                f"{perturbation} rows are evaluated only for the long-window context (10)",
                source=source,
                line=line,
                record_key=record_key,
            )
        if repeat != 0:
            raise RecordError(
                "repeat",
                f"{perturbation} rows are deterministic and must use repeat=0",
                source=source,
                line=line,
                record_key=record_key,
            )
        if perturbation_seed is not None:
            raise RecordError(
                "perturbation_seed",
                f"{perturbation} rows must not have random parameters",
                source=source,
                line=line,
                record_key=record_key,
            )
        if permutation is not None:
            raise RecordError(
                "permutation",
                f"{perturbation} rows must not have random parameters",
                source=source,
                line=line,
                record_key=record_key,
            )

    _validate_extra_fields(
        record,
        METRICS_REQUIRED_FIELDS,
        source=source,
        line=line,
        record_key=record_key,
    )


def _metrics_identity(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record["run_id"],
        record["dataset"],
        record["split"],
        record["source_id"],
        record["group_id"],
        record["sample_id"],
        record["origin"],
        tuple(record["target_ids"]),
        record["seed"],
        record["model"],
        record["context"],
        record["horizon"],
        record["perturbation"],
        record["repeat"],
    )


def _metrics_sample_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        record["dataset"],
        record["split"],
        record["source_id"],
        record["group_id"],
        record["sample_id"],
        record["origin"],
        tuple(record["target_ids"]),
    )


def _check_metrics_rows(records: Sequence[dict[str, Any]], *, source: str | None = None) -> None:
    if not records:
        raise RecordError("metrics", "metrics table must not be empty", source=source)

    seen: set[tuple[Any, ...]] = set()
    pixels_by_treatment: dict[tuple[Any, ...], int] = {}
    shuffle_parameters: dict[tuple[Any, ...], tuple[int, tuple[int, ...]]] = {}
    permutations_by_run_sample: dict[tuple[Any, ...], dict[int, tuple[int, ...]]] = defaultdict(dict)

    for record in records:
        identity = _metrics_identity(record)
        record_key = _metric_label(record)
        if identity in seen:
            raise RecordError(
                "metrics",
                "duplicate metric row for the same run, sample, horizon, perturbation, and repeat",
                source=source,
                record_key=record_key,
            )
        seen.add(identity)

        run_id = record["run_id"]
        sample_key = _metrics_sample_key(record)
        perturbation = record["perturbation"]
        repeat = record["repeat"]
        treatment_key = (run_id, sample_key, perturbation, repeat)

        if perturbation != "clean":
            pixels_changed = record["pixels_changed"]
            previous_pixels = pixels_by_treatment.get(treatment_key)
            if previous_pixels is not None and previous_pixels != pixels_changed:
                raise RecordError(
                    "pixels_changed",
                    "must be identical across all horizons for one run_id, sample, "
                    "perturbation, and repeat",
                    source=source,
                    record_key=record_key,
                )
            pixels_by_treatment[treatment_key] = pixels_changed

        if perturbation != "shuffle":
            continue

        parameters = (record["perturbation_seed"], tuple(record["permutation"]))
        previous = shuffle_parameters.get(treatment_key)
        if previous is not None and previous != parameters:
            field = "perturbation_seed" if previous[0] != parameters[0] else "permutation"
            raise RecordError(
                field,
                "shuffle parameters must be identical across all horizons for one "
                "run_id, sample, perturbation, and repeat",
                source=source,
                record_key=record_key,
            )
        if previous is None:
            shuffle_parameters[treatment_key] = parameters
            run_sample_key = (run_id, sample_key)
            sample_permutations = permutations_by_run_sample[run_sample_key]
            for other_repeat, other_permutation in sample_permutations.items():
                if other_repeat != repeat and other_permutation == parameters[1]:
                    raise RecordError(
                        "permutation",
                        "shuffle permutations must be distinct across the five repeats of a sample",
                        source=source,
                        record_key=record_key,
                    )
            sample_permutations[repeat] = parameters[1]


def validate_metrics(
    rows: Iterable[Mapping[str, Any]],
    *,
    source: str | None = None,
) -> None:
    """Validate long-form metric rows without computing any metric."""

    records = _as_record_list(rows, "metrics", source=source)
    for record in records:
        _validate_metrics_record(record, source=source)
    _check_metrics_rows(records, source=source)


# ---------------------------------------------------------------------------
# Batch checking
# ---------------------------------------------------------------------------


def _batch_parts(value: object, name: str) -> tuple[Any, Any, Any]:
    if isinstance(value, BatchArray):
        return value.shape, value.dtype, value.values
    if isinstance(value, Mapping):
        for field in ("shape", "dtype", "values"):
            if field not in value:
                raise RecordError(
                    f"{name}.{field}",
                    "required batch attribute is missing",
                    source="batch",
                )
        return value["shape"], value["dtype"], value["values"]
    raise RecordError(
        name,
        "must be a BatchArray or an object with shape, dtype, and values",
        source="batch",
    )


def _batch_shape(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, (tuple, list)):
        raise RecordError(f"{name}.shape", "must be a tuple of integers", source="batch")
    shape: list[int] = []
    for dimension in value:
        if not _is_strict_int(dimension):
            raise RecordError(
                f"{name}.shape",
                "must contain only strict integers",
                source="batch",
            )
        if dimension < 1:
            raise RecordError(
                f"{name}.shape",
                "all dimensions must be positive",
                source="batch",
            )
        shape.append(dimension)
    return tuple(shape)


def _batch_values(values: Any, shape: tuple[int, ...], name: str) -> None:
    field = f"{name}.values"

    def visit(node: Any, dimensions: tuple[int, ...], path: str) -> None:
        if not dimensions:
            if type(node) not in (int, float):
                raise RecordError(
                    field,
                    f"{path} must be a finite number; booleans are not accepted",
                    source="batch",
                )
            if not math.isfinite(node):
                raise RecordError(
                    field,
                    f"{path} must be finite; NaN and infinity are not allowed",
                    source="batch",
                )
            if node < 0 or node > 1:
                raise RecordError(
                    field,
                    f"{path} must be in [0, 1]",
                    source="batch",
                )
            return
        if not isinstance(node, (list, tuple)):
            raise RecordError(
                field,
                f"{path} must be a nested array matching shape {shape}",
                source="batch",
            )
        if len(node) != dimensions[0]:
            raise RecordError(
                field,
                f"{path} has length {len(node)}; expected {dimensions[0]} for shape {shape}",
                source="batch",
            )
        for index, child in enumerate(node):
            visit(child, dimensions[1:], f"{path}[{index}]")

    visit(values, shape, name)


def _require_batch_dtype(value: Any, name: str) -> None:
    if value != "float32":
        raise RecordError(
            f"{name}.dtype",
            'must be "float32"',
            source="batch",
        )


def validate_batch(X: Any, Y: Any) -> None:
    """Validate a minimal standard-library batch pair.

    ``X`` has shape ``[B, T, C, H, W]`` with ``T`` in ``{2, 10}`` and ``Y``
    has shape ``[B, 10, C, H, W]``.  Both use dtype ``float32`` and finite
    values in ``[0, 1]``.  A batch of size one is valid; nothing is dropped.
    """

    x_shape_raw, x_dtype, x_values = _batch_parts(X, "X")
    y_shape_raw, y_dtype, y_values = _batch_parts(Y, "Y")
    x_shape = _batch_shape(x_shape_raw, "X")
    y_shape = _batch_shape(y_shape_raw, "Y")

    if len(x_shape) != 5:
        raise RecordError("X.shape", "must have five dimensions [B, T, C, H, W]", source="batch")
    if len(y_shape) != 5:
        raise RecordError("Y.shape", "must have five dimensions [B, 10, C, H, W]", source="batch")
    batch, time_steps, channels, height, width = x_shape
    if time_steps not in REQUIRED_CONTEXTS:
        raise RecordError("X.shape", "T must be 2 or 10", source="batch")
    if batch < 1 or channels < 1 or height < 1 or width < 1:
        raise RecordError("X.shape", "B, C, H, and W must be positive", source="batch")
    if y_shape != (batch, PREDICTION_LENGTH, channels, height, width):
        raise RecordError(
            "Y.shape",
            "must equal [B, 10, C, H, W] with the same B, C, H, and W as X",
            source="batch",
        )

    _require_batch_dtype(x_dtype, "X")
    _require_batch_dtype(y_dtype, "Y")
    _batch_values(x_values, x_shape, "X")
    _batch_values(y_values, y_shape, "Y")


# ---------------------------------------------------------------------------
# Evaluation validation
# ---------------------------------------------------------------------------


def _as_record_list(
    value: object,
    what: str,
    *,
    source: str | None = None,
) -> list[dict[str, Any]]:
    if isinstance(value, (str, bytes, dict)) or not isinstance(value, Iterable):
        raise RecordError(
            "records",
            f"{what} must be an iterable of JSON objects",
            source=source,
        )
    records = list(value)
    for record in records:
        if not isinstance(record, dict):
            raise RecordError(
                "records",
                f"{what} must contain JSON objects",
                source=source,
            )
    return records


def _comparison_group_key(manifest: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        manifest["dataset"],
        manifest["model"],
        manifest["seed"],
        manifest["data_sha256"],
        manifest["config_sha256"],
    )


def _expected_row_key(
    sample: Mapping[str, Any],
    horizon: int,
    perturbation: str,
    repeat: int,
    context: int,
) -> tuple[Any, ...]:
    return (
        sample["dataset"],
        sample["split"],
        sample["source_id"],
        sample["group_id"],
        sample["sample_id"],
        sample["origin"],
        tuple(sample["target_ids"]),
        horizon,
        perturbation,
        repeat,
        context,
    )


def _metric_row_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["dataset"],
        row["split"],
        row["source_id"],
        row["group_id"],
        row["sample_id"],
        row["origin"],
        tuple(row["target_ids"]),
        row["horizon"],
        row["perturbation"],
        row["repeat"],
        row["context"],
    )


def _describe_key(key: tuple[Any, ...]) -> str:
    return (
        f"sample {key[4]!r}, origin {key[5]}, horizon {key[7]}, "
        f"perturbation {key[8]!r}, repeat {key[9]}, context {key[10]}"
    )


def validate_evaluation(
    split_rows: Iterable[Mapping[str, Any]],
    metric_rows: Iterable[Mapping[str, Any]],
    run_manifests: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    expected_split: str,
    expected_config_sha256: str,
    expected_data_sha256: str,
    expected_dataset: str | None = None,
    include_optional: bool = False,
) -> EvaluationSummary:
    """Validate a complete main-comparison evaluation.

    The caller supplies the expected split and its split manifest explicitly.
    ``run_manifests`` must be the caller's complete selected run list for this
    evaluation; historical attempts are filtered before the call. Comparison
    groups are built from those manifests, and every metric row must bind to
    the selected run for its group and window. Every target dataset must be
    covered.

    Every expected sample must have exactly the required 70 rows for the main
    comparison (or 90 rows when ``include_optional=True``): a short-window
    clean row, a long-window clean row, and five long-window shuffle rows per
    horizon, plus optional long-window reverse and fill rows. The short and
    long windows use distinct, uniquely selected run IDs; ``run_id`` is not
    part of the cross-window sample pairing key.
    """

    if expected_split not in EVALUATION_SPLITS:
        raise RecordError(
            "expected_split",
            f"pilot evaluation must use one of {', '.join(EVALUATION_SPLITS)}",
        )
    _require_sha256(expected_config_sha256, "expected_config_sha256")
    _require_sha256(expected_data_sha256, "expected_data_sha256")
    if expected_dataset is not None:
        _require_text(expected_dataset, "expected_dataset")
    if type(include_optional) is not bool:
        raise RecordError("include_optional", "must be a strict boolean")

    split_records = _as_record_list(split_rows, "split manifest", source="split manifest")
    for record in split_records:
        _validate_split_record(record, source="split manifest")
    _check_split_manifest_rows(split_records, source="split manifest")

    metric_records = _as_record_list(metric_rows, "metrics", source="metrics")
    for record in metric_records:
        _validate_metrics_record(record, source="metrics")
    _check_metrics_rows(metric_records, source="metrics")

    if isinstance(run_manifests, Mapping):
        manifest_items: list[tuple[Any, Any]] = list(run_manifests.items())
    elif isinstance(run_manifests, (str, bytes)) or not isinstance(run_manifests, Iterable):
        raise RecordError("run_manifests", "must be an iterable or mapping of run manifests")
    else:
        manifest_items = [(index, item) for index, item in enumerate(run_manifests)]
    if not manifest_items:
        raise RecordError("run_manifests", "run manifest collection must not be empty")

    manifests_by_run_id: dict[str, dict[str, Any]] = {}
    for key, manifest in manifest_items:
        if not isinstance(manifest, dict):
            raise RecordError("run_manifests", "every run manifest must be a JSON object")
        manifest_source = f"run manifest {key!r}"
        _validate_run_record(manifest, source=manifest_source)
        run_id = manifest["run_id"]
        if isinstance(run_manifests, Mapping) and key != run_id:
            raise RecordError(
                "run_id",
                "mapping key does not match the manifest run_id",
                source=manifest_source,
                record_key=str(run_id),
            )
        if run_id in manifests_by_run_id:
            raise RecordError(
                "run_id",
                "duplicate run_id in run manifests",
                source=manifest_source,
                record_key=str(run_id),
            )
        if manifest["status"] == FAILED_STATUS:
            raise RecordError(
                "status",
                "failed run manifests must not be used for pairing",
                source=manifest_source,
                record_key=str(run_id),
            )
        if manifest["config_sha256"] != expected_config_sha256:
            raise RecordError(
                "config_sha256",
                "does not match the expected A3 config SHA-256",
                source=manifest_source,
                record_key=str(run_id),
            )
        if manifest["data_sha256"] != expected_data_sha256:
            raise RecordError(
                "data_sha256",
                "does not match the expected split-manifest SHA-256",
                source=manifest_source,
                record_key=str(run_id),
            )
        manifests_by_run_id[run_id] = manifest

    record_types = {manifest["record_type"] for manifest in manifests_by_run_id.values()}
    if len(record_types) > 1:
        raise RecordError(
            "record_type",
            "synthetic_fixture and formal_run run manifests must not be mixed in one evaluation",
            source="run manifests",
        )

    expected_split_records = [
        record
        for record in split_records
        if record["split"] == expected_split
        and (expected_dataset is None or record["dataset"] == expected_dataset)
    ]
    if not expected_split_records:
        raise RecordError(
            "expected_split",
            "no split-manifest samples exist for the expected split and dataset",
        )

    expected_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    expected_by_id: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in expected_split_records:
        expected_by_dataset[record["dataset"]].append(record)
        expected_by_id[(record["dataset"], expected_split, record["sample_id"])] = record
    if expected_dataset is not None and expected_dataset not in expected_by_dataset:
        raise RecordError(
            "expected_dataset",
            "has no samples in the expected split",
        )

    target_datasets = set(expected_by_dataset)
    group_windows: dict[tuple[Any, ...], dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for manifest in manifests_by_run_id.values():
        dataset = manifest["dataset"]
        if dataset not in target_datasets:
            raise RecordError(
                "dataset",
                "run manifest dataset is outside the target evaluation scope",
                source="run manifests",
                record_key=str(manifest["run_id"]),
            )
        group_key = _comparison_group_key(manifest)
        group_windows[group_key][manifest["context"]].append(manifest)

    expected_groups: dict[tuple[Any, ...], dict[str, str]] = {}
    for group_key, windows in group_windows.items():
        for context in REQUIRED_CONTEXTS:
            context_runs = windows.get(context, [])
            if not context_runs:
                present_runs = [run for runs in windows.values() for run in runs]
                raise RecordError(
                    "context",
                    f"comparison group for model {group_key[1]!r} is missing a context={context} run",
                    source="run manifests",
                    record_key=present_runs[0]["run_id"] if present_runs else None,
                )
            if len(context_runs) > 1:
                raise RecordError(
                    "context",
                    f"comparison group for model {group_key[1]!r} has more than one context={context} run",
                    source="run manifests",
                    record_key=context_runs[1]["run_id"],
                )
        short = windows[2][0]
        long = windows[10][0]
        if short["run_id"] == long["run_id"]:
            raise RecordError(
                "run_id",
                "context=2 and context=10 must use different run_ids",
                source="run manifests",
                record_key=short["run_id"],
            )
        expected_groups[group_key] = {
            "short_run_id": short["run_id"],
            "long_run_id": long["run_id"],
        }

    group_datasets = {group_key[0] for group_key in expected_groups}
    for dataset in sorted(target_datasets):
        if dataset not in group_datasets:
            raise RecordError(
                "dataset",
                f"no comparison group is defined for target dataset {dataset!r}",
                source="run manifests",
            )

    group_rows: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    referenced_run_ids: set[str] = set()
    for row in metric_records:
        if row["split"] != expected_split:
            raise RecordError(
                "split",
                "metric rows must belong to the expected evaluation split",
                source="metrics",
                record_key=_metric_label(row),
            )
        if expected_dataset is not None and row["dataset"] != expected_dataset:
            raise RecordError(
                "dataset",
                "metric row is outside the requested expected_dataset",
                source="metrics",
                record_key=_metric_label(row),
            )
        if row["dataset"] not in expected_by_dataset:
            raise RecordError(
                "dataset",
                "metric row has no samples in the expected split manifest",
                source="metrics",
                record_key=_metric_label(row),
            )
        manifest = manifests_by_run_id.get(row["run_id"])
        if manifest is None:
            raise RecordError(
                "run_id",
                "metric row references a run_id with no run manifest",
                source="metrics",
                record_key=_metric_label(row),
            )
        for row_field, manifest_field in (
            ("dataset", "dataset"),
            ("model", "model"),
            ("seed", "seed"),
            ("context", "context"),
        ):
            if row[row_field] != manifest[manifest_field]:
                raise RecordError(
                    row_field,
                    f"does not match the run manifest field {manifest_field}",
                    source="metrics",
                    record_key=_metric_label(row),
                )

        sample = expected_by_id.get((row["dataset"], expected_split, row["sample_id"]))
        if sample is None:
            raise RecordError(
                "sample_id",
                "metric row sample is not in the expected split manifest",
                source="metrics",
                record_key=_metric_label(row),
            )
        for row_field in ("source_id", "group_id", "origin", "target_ids"):
            if row[row_field] != sample[row_field]:
                raise RecordError(
                    row_field,
                    "does not match the split-manifest sample",
                    source="metrics",
                    record_key=_metric_label(row),
                )
        for hash_field in ("protected_tail_sha256", "target_sha256"):
            if row[hash_field] != sample[hash_field]:
                raise RecordError(
                    hash_field,
                    "does not match the split-manifest sample",
                    source="metrics",
                    record_key=_metric_label(row),
                )

        group_key = _comparison_group_key(manifest)
        selected_group = expected_groups[group_key]
        selected_run_id = (
            selected_group["short_run_id"]
            if row["context"] == 2
            else selected_group["long_run_id"]
        )
        if row["run_id"] != selected_run_id:
            raise RecordError(
                "run_id",
                "must use the unique selected run_id for this comparison group and window",
                source="metrics",
                record_key=_metric_label(row),
            )
        group_rows[group_key].append(row)
        referenced_run_ids.add(row["run_id"])

    for group_key, selected_group in expected_groups.items():
        if group_key not in group_rows:
            raise RecordError(
                "run_id",
                f"no metric rows exist for expected comparison group of model {group_key[1]!r}",
                source="metrics",
                record_key=selected_group["long_run_id"],
            )

    unreferenced_run_ids = sorted(set(manifests_by_run_id) - referenced_run_ids)
    if unreferenced_run_ids:
        raise RecordError(
            "run_id",
            "run manifest is not referenced by any metric row",
            source="run manifests",
            record_key=unreferenced_run_ids[0],
        )

    for group_key, rows in group_rows.items():
        dataset = group_key[0]
        samples = expected_by_dataset.get(dataset, [])
        expected_counter: Counter[tuple[Any, ...]] = Counter()
        for sample in samples:
            for horizon in range(1, PREDICTION_LENGTH + 1):
                expected_counter[_expected_row_key(sample, horizon, "clean", 0, 2)] += 1
                expected_counter[_expected_row_key(sample, horizon, "clean", 0, 10)] += 1
                for repeat in range(1, SHUFFLE_REPEATS + 1):
                    expected_counter[_expected_row_key(sample, horizon, "shuffle", repeat, 10)] += 1
                if include_optional:
                    for perturbation in OPTIONAL_PERTURBATIONS:
                        expected_counter[_expected_row_key(sample, horizon, perturbation, 0, 10)] += 1

        actual_counter = Counter(_metric_row_key(row) for row in rows)
        if actual_counter != expected_counter:
            missing = expected_counter - actual_counter
            extra = actual_counter - expected_counter
            if extra:
                first_extra = next(iter(extra))
                raise RecordError(
                    "metrics",
                    "unexpected, duplicate, or out-of-order coverage row: "
                    + _describe_key(first_extra),
                    source="metrics",
                    record_key=str(first_extra[4]),
                )
            first_missing = next(iter(missing))
            raise RecordError(
                "metrics",
                "missing required metric row: " + _describe_key(first_missing),
                source="metrics",
                record_key=str(first_missing[4]),
            )

    return EvaluationSummary(
        sample_count=sum(len(samples) for samples in expected_by_dataset.values()),
        row_count=len(metric_records),
        clean_rows=sum(1 for row in metric_records if row["perturbation"] == "clean"),
        shuffle_rows=sum(1 for row in metric_records if row["perturbation"] == "shuffle"),
        optional_rows=sum(
            1 for row in metric_records if row["perturbation"] in OPTIONAL_PERTURBATIONS
        ),
        run_count=len(referenced_run_ids),
        dataset_count=len(expected_by_dataset),
    )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON number {token!r} is not allowed")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_project(config_path: str | os.PathLike[str], root: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, Path]]:
    config = load_config(config_path)
    paths = validate_config(config, root)
    return config, paths


def _split_path(paths: Mapping[str, Path]) -> Path:
    return paths["derived"] / SPLIT_MANIFEST_FILENAME


def _metrics_path(paths: Mapping[str, Path]) -> Path:
    return paths["runs"] / METRICS_FILENAME


def _write_new_text(path: Path, text: str, *, source: str) -> None:
    if os.path.lexists(path):
        raise RecordError("path", "refusing to overwrite an existing file", source=source)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    except FileExistsError:
        raise RecordError("path", "refusing to overwrite an existing file", source=source) from None
    except OSError:
        raise RecordError("path", "could not write the record file", source=source) from None


def _read_text(path: Path) -> str:
    source = str(path)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise RecordError("path", "file does not exist", source=source) from None
    except IsADirectoryError:
        raise RecordError("path", "is a directory, not a file", source=source) from None
    except PermissionError:
        raise RecordError("path", "cannot be read due to permissions", source=source) from None
    except UnicodeDecodeError:
        raise RecordError("path", "must be UTF-8 encoded", source=source) from None
    except OSError:
        raise RecordError("path", "could not be read", source=source) from None


def _load_json_document(text: str, *, source: str) -> dict[str, Any]:
    try:
        value = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise RecordError(
            "record",
            "invalid JSON document",
            source=source,
            line=error.lineno,
        ) from None
    except ValueError:
        raise RecordError(
            "record",
            "NaN and infinity are not allowed in JSON",
            source=source,
        ) from None
    if not isinstance(value, dict):
        raise RecordError("record", "JSON document must be an object", source=source)
    return value


# ---------------------------------------------------------------------------
# Public I/O
# ---------------------------------------------------------------------------


def read_split_manifest(
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Read and validate ``<derived>/split.jsonl`` in file order."""

    _, paths = _load_project(config_path, root)
    path = _split_path(paths)
    source = str(path)
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    raise RecordError(
                        "record",
                        "blank lines are not allowed in a JSONL manifest",
                        source=source,
                        line=line_number,
                    )
                try:
                    record = json.loads(line, parse_constant=_reject_json_constant)
                except json.JSONDecodeError:
                    raise RecordError(
                        "record",
                        "invalid JSON line",
                        source=source,
                        line=line_number,
                    ) from None
                except ValueError:
                    raise RecordError(
                        "record",
                        "NaN and infinity are not allowed in JSON",
                        source=source,
                        line=line_number,
                    ) from None
                _validate_split_record(record, source=source, line=line_number)
                records.append(record)
    except RecordError:
        raise
    except FileNotFoundError:
        raise RecordError("path", "file does not exist", source=source) from None
    except IsADirectoryError:
        raise RecordError("path", "is a directory, not a file", source=source) from None
    except PermissionError:
        raise RecordError("path", "cannot be read due to permissions", source=source) from None
    except UnicodeDecodeError:
        raise RecordError("path", "must be UTF-8 encoded", source=source) from None
    except OSError:
        raise RecordError("path", "could not be read", source=source) from None
    _check_split_manifest_rows(records, source=source)
    return records


def write_split_manifest(
    rows: Iterable[Mapping[str, Any]],
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> Path:
    """Validate rows and create ``<derived>/split.jsonl`` without overwriting."""

    records = _as_record_list(rows, "split manifest")
    for record in records:
        _validate_split_record(record)
    _check_split_manifest_rows(records)
    lines: list[str] = []
    for record in records:
        lines.append(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
    _, paths = _load_project(config_path, root)
    path = _split_path(paths)
    _write_new_text(path, "".join(lines), source=str(path))
    return path


def read_run_manifest(
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
    run_id: str,
) -> dict[str, Any]:
    """Read and validate ``<runs>/<run_id>/run.json``."""

    _require_run_id(run_id)
    _, paths = _load_project(config_path, root)
    path = paths["runs"] / run_id / RUN_MANIFEST_FILENAME
    source = str(path)
    document = _load_json_document(_read_text(path), source=source)
    _validate_run_record(document, source=source)
    if document["run_id"] != run_id:
        raise RecordError(
            "run_id",
            "manifest run_id does not match its directory name",
            source=source,
            record_key=str(document["run_id"]),
        )
    return document


def write_run_manifest(
    manifest: Mapping[str, Any],
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> Path:
    """Validate and save a run manifest under validated ``runs/<run_id>``.

    Existing run directories are never overwritten.  The manifest's
    ``config_sha256`` and ``data_sha256`` must match the current TOML bytes and
    split-manifest bytes, respectively.
    """

    _validate_run_record(manifest)
    run_id = manifest["run_id"]
    config = load_config(config_path)
    config_bytes_path = Path(config_path)
    try:
        config_digest = _sha256_file(config_bytes_path)
    except OSError:
        raise RecordError(
            "path",
            "could not hash the config file",
            source=str(config_bytes_path),
        ) from None
    if manifest["config_sha256"] != config_digest:
        raise RecordError(
            "config_sha256",
            "does not match the SHA-256 of the current config bytes",
            source=str(config_bytes_path),
            record_key=run_id,
        )
    paths = validate_config(config, root)
    split_path = _split_path(paths)
    try:
        data_digest = _sha256_file(split_path)
    except OSError:
        raise RecordError(
            "data_sha256",
            "cannot be verified because the split manifest is missing or unreadable",
            source=str(split_path),
            record_key=run_id,
        ) from None
    if manifest["data_sha256"] != data_digest:
        raise RecordError(
            "data_sha256",
            "does not match the SHA-256 of the current split manifest bytes",
            source=str(split_path),
            record_key=run_id,
        )

    target_dir = paths["runs"] / run_id
    if os.path.lexists(target_dir):
        raise RecordError(
            "run_id",
            "run directory already exists; refusing to overwrite it",
            source=str(target_dir),
            record_key=run_id,
        )
    payload = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    target_file = target_dir / RUN_MANIFEST_FILENAME
    try:
        paths["runs"].mkdir(parents=True, exist_ok=True)
        target_dir.mkdir()
    except FileExistsError:
        raise RecordError(
            "run_id",
            "run directory already exists; refusing to overwrite it",
            source=str(target_dir),
            record_key=run_id,
        ) from None
    except OSError:
        raise RecordError(
            "run_id",
            "could not create the run directory",
            source=str(target_dir),
            record_key=run_id,
        ) from None
    try:
        handle = target_file.open("x", encoding="utf-8", newline="\n")
    except FileExistsError:
        raise RecordError(
            "path",
            "run manifest file already exists; refusing to overwrite it",
            source=str(target_file),
            record_key=run_id,
        ) from None
    except OSError:
        try:
            target_dir.rmdir()
        except OSError:
            pass
        raise RecordError(
            "path",
            "could not write the run manifest",
            source=str(target_file),
            record_key=run_id,
        ) from None
    try:
        with handle:
            handle.write(payload)
    except OSError:
        try:
            target_file.unlink(missing_ok=True)
            target_dir.rmdir()
        except OSError:
            pass
        raise RecordError(
            "path",
            "could not write the run manifest",
            source=str(target_file),
            record_key=run_id,
        ) from None
    return target_file


def read_metrics(
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> list[dict[str, Any]]:
    """Read and validate the combined ``<runs>/metrics.csv`` table."""

    _, paths = _load_project(config_path, root)
    path = _metrics_path(paths)
    source = str(path)
    required = set(METRICS_REQUIRED_FIELDS)
    records: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            if fieldnames is None:
                raise RecordError("header", "CSV header is missing", source=source)
            if len(fieldnames) != len(set(fieldnames)):
                raise RecordError("header", "CSV header contains duplicate column names", source=source, line=1)
            missing_columns = [field for field in METRICS_REQUIRED_FIELDS if field not in fieldnames]
            if missing_columns:
                raise RecordError(
                    missing_columns[0],
                    "required CSV column is missing",
                    source=source,
                    line=1,
                )
            extra_columns = sorted(field for field in fieldnames if field not in required)
            for row in reader:
                line_number = reader.line_num
                if None in row:
                    raise RecordError(
                        "record",
                        "CSV row has more cells than the header",
                        source=source,
                        line=line_number,
                    )
                record: dict[str, Any] = {}
                for field in METRICS_REQUIRED_FIELDS:
                    raw = row.get(field)
                    cell = "" if raw is None else raw
                    record[field] = _parse_metrics_field(field, cell, source=source, line=line_number)
                for field in extra_columns:
                    raw = row.get(field)
                    if raw is None or raw == "":
                        continue
                    try:
                        value = json.loads(raw, parse_constant=_reject_json_constant)
                    except (json.JSONDecodeError, ValueError):
                        raise RecordError(
                            field,
                            "CSV extra-column cell must be valid JSON",
                            source=source,
                            line=line_number,
                        ) from None
                    record[field] = value
                _validate_metrics_record(record, source=source, line=line_number)
                records.append(record)
    except RecordError:
        raise
    except FileNotFoundError:
        raise RecordError("path", "file does not exist", source=source) from None
    except IsADirectoryError:
        raise RecordError("path", "is a directory, not a file", source=source) from None
    except PermissionError:
        raise RecordError("path", "cannot be read due to permissions", source=source) from None
    except UnicodeDecodeError:
        raise RecordError("path", "must be UTF-8 encoded", source=source) from None
    except csv.Error:
        raise RecordError("record", "invalid CSV data", source=source) from None
    except OSError:
        raise RecordError("path", "could not be read", source=source) from None
    _check_metrics_rows(records, source=source)
    return records


def _parse_metrics_field(field: str, cell: str, *, source: str, line: int) -> Any:
    if field == "target_ids":
        if cell == "":
            raise RecordError("target_ids", "must not be empty", source=source, line=line)
        try:
            return json.loads(cell, parse_constant=_reject_json_constant)
        except json.JSONDecodeError:
            raise RecordError("target_ids", "must be a JSON array", source=source, line=line) from None
        except ValueError:
            raise RecordError("target_ids", "must not contain NaN or infinity", source=source, line=line) from None
    if field == "permutation":
        if cell == "":
            return None
        try:
            return json.loads(cell, parse_constant=_reject_json_constant)
        except json.JSONDecodeError:
            raise RecordError("permutation", "must be a JSON array or empty", source=source, line=line) from None
        except ValueError:
            raise RecordError("permutation", "must not contain NaN or infinity", source=source, line=line) from None
    if field in _METRICS_STRING_FIELDS:
        return cell
    if field == "perturbation_seed":
        if cell == "":
            return None
        return _parse_integer_cell(cell, field, source=source, line=line)
    if field in _METRICS_INT_FIELDS:
        return _parse_integer_cell(cell, field, source=source, line=line)
    if field in _METRICS_NUMBER_FIELDS:
        return _parse_number_cell(cell, field, source=source, line=line)
    raise RecordError(field, "unsupported metrics column", source=source, line=line)


def _parse_integer_cell(cell: str, field: str, *, source: str, line: int) -> int:
    text = cell.strip()
    if not _INTEGER_RE.fullmatch(text):
        raise RecordError(field, "must be an integer CSV cell", source=source, line=line)
    try:
        return int(text)
    except ValueError:
        raise RecordError(field, "must be an integer CSV cell", source=source, line=line) from None


def _parse_number_cell(cell: str, field: str, *, source: str, line: int) -> int | float:
    text = cell.strip()
    if not text:
        raise RecordError(field, "must not be empty", source=source, line=line)
    if _INTEGER_RE.fullmatch(text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        raise RecordError(field, "must be a number CSV cell", source=source, line=line) from None


def _format_metrics_number(value: int | float) -> str:
    if type(value) is int:
        return str(value)
    return repr(float(value))


def _format_json_cell(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def write_metrics(
    rows: Iterable[Mapping[str, Any]],
    config_path: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> Path:
    """Validate rows and create the combined ``<runs>/metrics.csv`` table."""

    records = _as_record_list(rows, "metrics")
    for record in records:
        _validate_metrics_record(record)
    _check_metrics_rows(records)
    extra_fields = sorted(
        {
            field
            for record in records
            for field in record
            if field not in METRICS_REQUIRED_FIELDS
        }
    )
    header = list(METRICS_REQUIRED_FIELDS) + extra_fields
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for record in records:
        cells: list[str] = []
        for field in METRICS_REQUIRED_FIELDS:
            value = record[field]
            if field in _METRICS_LIST_FIELDS:
                cells.append("" if value is None else _format_json_cell(value))
            elif field == "perturbation_seed":
                cells.append("" if value is None else str(value))
            elif field in _METRICS_NUMBER_FIELDS:
                cells.append(_format_metrics_number(value))
            elif field in _METRICS_INT_FIELDS:
                cells.append(str(value))
            elif field in _METRICS_STRING_FIELDS:
                cells.append(value)
            else:
                cells.append(str(value))
        for field in extra_fields:
            if field not in record:
                cells.append("")
            else:
                cells.append(_format_json_cell(record[field]))
        writer.writerow(cells)
    _, paths = _load_project(config_path, root)
    path = _metrics_path(paths)
    _write_new_text(path, buffer.getvalue(), source=str(path))
    return path


__all__ = [
    "ALLOWED_SPLITS",
    "BatchArray",
    "EVALUATION_SPLITS",
    "EvaluationSummary",
    "METRICS_FILENAME",
    "METRICS_REQUIRED_FIELDS",
    "PERTURBATIONS",
    "PREDICTION_LENGTH",
    "REQUIRED_CONTEXTS",
    "RUN_MANIFEST_FILENAME",
    "RUN_RECORD_TYPES",
    "RUN_REQUIRED_FIELDS",
    "RecordError",
    "SCHEMA_VERSION",
    "SHUFFLE_REPEATS",
    "SPLIT_MANIFEST_FILENAME",
    "SPLIT_REQUIRED_FIELDS",
    "TRAIN_SEED",
    "read_metrics",
    "read_run_manifest",
    "read_split_manifest",
    "validate_batch",
    "validate_evaluation",
    "validate_metrics",
    "validate_run_manifest",
    "validate_split_manifest",
    "write_metrics",
    "write_run_manifest",
    "write_split_manifest",
]
