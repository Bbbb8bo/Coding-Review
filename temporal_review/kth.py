"""KTH v1 subject partitions, derived video windows, A4 rows, and verification.

This is KTH data access and an explicitly derived video-prediction engineering
protocol.  It is not the original KTH action-recognition evaluation and it does
not train, evaluate, or implement a model.  The sealed test subjects are never
decoded, extracted into frames, or written to A4.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from array import array
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import kth_io, mnist_io
from .kth_io import (
    KthFileAnnotation,
    KthIOError,
    KthSegment,
    KthSequenceTable,
    SyntheticFixtureDecoder,
    SyntheticVideoSpec,
)
from .records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from .rendering import sha256_float32
from .synthetic import PixelHashes, pixel_hashes, validate_unique_content

SOURCE_PAGE = kth_io.OFFICIAL_PAGE
TABLE_URL = kth_io.OFFICIAL_TABLE_URL
DATASET = "kth_actions_derived_v1"
PROTOCOL = "KTH-engineering-v1"
GENERATOR_VERSION = "KTH-v1"
PREPROCESSING_VERSION = "KTH-v1-gray-area-64x48-pad8"
GENERATOR_SEED = 0
SOURCE_WIDTH = kth_io.SOURCE_WIDTH
SOURCE_HEIGHT = kth_io.SOURCE_HEIGHT
SOURCE_FPS = kth_io.SOURCE_FPS
WINDOW_FRAMES = 20
HISTORY_FRAMES = 10
TARGET_FRAMES = 10
ORIGIN_OFFSET = 9
STRIDE = 20
OUTPUT_WIDTH = 64
OUTPUT_HEIGHT = 64
RESIZED_WIDTH = 64
RESIZED_HEIGHT = 48
PAD_TOP = 8
PAD_BOTTOM = 8
FRAME_PIXELS = OUTPUT_WIDTH * OUTPUT_HEIGHT
OFFICIAL_TRAIN = kth_io.OFFICIAL_SPLIT_PEOPLE["train"]
OFFICIAL_DEV = kth_io.OFFICIAL_SPLIT_PEOPLE["dev"]
OFFICIAL_TEST = kth_io.OFFICIAL_SPLIT_PEOPLE["test"]
OFFICIAL_SPLITS = {
    "train": OFFICIAL_TRAIN,
    "dev": OFFICIAL_DEV,
    "test": OFFICIAL_TEST,
}
OFFICIAL_PERSON_TO_SPLIT = dict(kth_io.OFFICIAL_PERSON_TO_SPLIT)
OFFICIAL_PEOPLE = tuple(sorted(set(OFFICIAL_TRAIN + OFFICIAL_DEV + OFFICIAL_TEST)))
SPLIT_ORDER = {"train": 0, "dev": 1, "test": 2}
ACTION_ORDER = {action: index for index, action in enumerate(kth_io.KTH_ACTIONS)}


class KthError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


@dataclass(frozen=True)
class SubjectPartition:
    train: tuple[str, ...]
    dev: tuple[str, ...]
    test: tuple[str, ...]
    person_to_split: Mapping[str, str]
    config_path: Path
    config_sha256: str
    license: str
    citation: str
    source_page: str
    table_url: str


def trusted_person_to_split(partition: SubjectPartition) -> Mapping[str, str]:
    """Return the immutable trusted mapping, rejecting a forged/mutated partition."""

    if not isinstance(partition, SubjectPartition):
        raise KthError("people", "partition must be a SubjectPartition")
    if tuple(partition.train) != OFFICIAL_TRAIN or tuple(partition.dev) != OFFICIAL_DEV or tuple(partition.test) != OFFICIAL_TEST:
        raise KthError("people", "partition does not match the trusted official 8/8/9 subjects")
    if len(partition.train) != 8 or len(partition.dev) != 8 or len(partition.test) != 9:
        raise KthError("people", "partition must contain exactly 25 official people")
    if dict(partition.person_to_split) != OFFICIAL_PERSON_TO_SPLIT:
        raise KthError("people", "person_to_split differs from the trusted official mapping")
    return OFFICIAL_PERSON_TO_SPLIT


def _validate_table_header(table: KthSequenceTable) -> None:
    try:
        kth_io.validate_official_table_header(table)
    except KthIOError as error:
        raise KthError(error.field, error.message) from None


def load_subject_config(
    config_path: str | os.PathLike[str],
    *,
    table: KthSequenceTable | None = None,
) -> SubjectPartition:
    path = Path(config_path)
    raw = path.read_bytes()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise KthError("subjects", "subject configuration is not valid UTF-8 JSON") from None
    if not isinstance(payload, Mapping) or payload.get("schema") != "kth-subjects-v1":
        raise KthError("subjects", "expected kth-subjects-v1 schema")
    splits = payload.get("splits")
    if not isinstance(splits, Mapping):
        raise KthError("subjects", "splits must be an object")
    normalized: dict[str, tuple[str, ...]] = {}
    all_people: list[str] = []
    for split, expected in (
        ("train", OFFICIAL_TRAIN),
        ("dev", OFFICIAL_DEV),
        ("test", OFFICIAL_TEST),
    ):
        values = splits.get(split)
        if not isinstance(values, list) or any(
            not isinstance(value, str) or len(value) != 2 or not value.isdigit()
            for value in values
        ):
            raise KthError("subjects", f"{split} must be a list of two-digit person ids")
        people = tuple(values)
        if len(people) != len(expected) or people != expected:
            raise KthError(
                "subjects",
                f"{split} must be exactly {expected}; wrong ownership or missing/duplicate person",
            )
        normalized[split] = people
        all_people.extend(people)
    if len(all_people) != 25 or len(set(all_people)) != 25:
        raise KthError("subjects", "all 25 official people must appear exactly once")
    person_to_split = {
        person: split for split, people in normalized.items() for person in people
    }
    if table is not None:
        try:
            kth_io.read_official_table_for_splits(table, split_people=normalized)
        except KthIOError as error:
            raise KthError(error.field, error.message) from None
    return SubjectPartition(
        train=normalized["train"],
        dev=normalized["dev"],
        test=normalized["test"],
        person_to_split=person_to_split,
        config_path=path,
        config_sha256=hashlib.sha256(raw).hexdigest(),
        license=str(payload.get("license", "")),
        citation=str(payload.get("citation", "")),
        source_page=str(payload.get("source_page", "")),
        table_url=str(payload.get("sequence_table_url", "")),
    )


def _source_id(split: str, annotation: KthFileAnnotation) -> str:
    return (
        f"kth-{split}-person{annotation.person}_"
        f"{annotation.action}_{annotation.scenario}"
    )


@dataclass(frozen=True)
class KthSource:
    annotation: KthFileAnnotation
    split: str
    source_file_sha256: str
    source_file_bytes: int | None
    source_kind: str
    synthetic_fixture: bool
    path: Path | None = None
    fixture_spec: SyntheticVideoSpec | None = None

    @property
    def source_key(self) -> str:
        return self.annotation.source_key

    @property
    def filename(self) -> str:
        return self.annotation.video_filename

    @property
    def person(self) -> str:
        return self.annotation.person

    @property
    def action(self) -> str:
        return self.annotation.action

    @property
    def scenario(self) -> str:
        return self.annotation.scenario

    @property
    def subject_id(self) -> str:
        return f"person{self.person}"

    @property
    def group_id(self) -> str:
        return f"kth-{self.split}-person{self.person}"

    @property
    def source_id(self) -> str:
        return _source_id(self.split, self.annotation)

    @property
    def decoder_path(self) -> Path:
        if self.path is not None:
            return self.path
        return Path(self.filename)


@dataclass(frozen=True)
class KthCatalog:
    sources: tuple[KthSource, ...]
    table: KthSequenceTable
    partition: SubjectPartition
    source_kind: str
    selection: Mapping[str, Any]
    missing: tuple[Mapping[str, Any], ...]
    issues: tuple[Mapping[str, Any], ...]
    sealed_test_metadata: Mapping[str, Any]


def _sort_key(source: KthSource) -> tuple[Any, ...]:
    return (
        SPLIT_ORDER[source.split],
        source.person,
        ACTION_ORDER.get(source.action, 99),
        source.scenario,
        source.source_key,
    )


def _validate_annotation_source(
    source: KthSource,
    partition: SubjectPartition,
) -> None:
    annotation = source.annotation
    trusted = trusted_person_to_split(partition)
    expected_split = trusted.get(annotation.person)
    if expected_split is None:
        raise KthError("people", f"unknown official person {annotation.person}")
    if source.split != expected_split:
        raise KthError(
            "split",
            f"source split {source.split!r} contradicts official person split "
            f"{expected_split!r}",
        )
    if expected_split not in ("train", "dev"):
        raise KthError(
            "people",
            f"person{annotation.person} is sealed test; refusing to decode/open video",
        )
    if source.filename != annotation.video_filename:
        raise KthError("source", "source filename does not match annotation")
    if (source.person, source.action, source.scenario) != (
        annotation.person,
        annotation.action,
        annotation.scenario,
    ):
        raise KthError("source", "source person/action/scenario mismatch")


@dataclass(frozen=True)
class TrustedSourceRecord:
    source_key: str
    filename: str
    member_name: str
    bytes: int
    sha256: str
    split: str
    extracted: bool
    reused: bool


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def _single_artifact(
    artifacts: Sequence[Mapping[str, Any]],
    *,
    kind: str,
    action: str | None = None,
) -> Mapping[str, Any] | None:
    matched = [
        artifact
        for artifact in artifacts
        if artifact.get("kind") == kind
        and (action is None or artifact.get("action") == action)
    ]
    if len(matched) > 1:
        raise KthError(
            "acquisition",
            f"acquisition has multiple {kind} artifacts"
            + (f" for action {action}" if action is not None else ""),
        )
    return matched[0] if matched else None


def _load_trusted_source_records(
    raw_root: str | os.PathLike[str],
    table: KthSequenceTable,
    partition: SubjectPartition,
) -> dict[str, TrustedSourceRecord]:
    """Read the raw acquisition record and validate its source identity chain."""

    raw = Path(raw_root)
    trusted = trusted_person_to_split(partition)
    _validate_table_header(table)
    acquisition = load_acquisition(raw)
    if acquisition is None:
        raise KthError(
            "acquisition",
            "trusted raw/kth_acquisition.json is required; source identity cannot be inferred from filenames",
        )
    artifacts = acquisition.get("artifacts")
    if not isinstance(artifacts, list):
        raise KthError("acquisition", "artifacts must be a list")
    if any(not isinstance(artifact, Mapping) for artifact in artifacts):
        raise KthError("acquisition", "every artifact must be an object")
    table_artifact = _single_artifact(artifacts, kind="sequence_table")
    if table_artifact is None:
        raise KthError("acquisition", "sequence-table acquisition record is missing")
    if table_artifact.get("sha256") != table.sha256:
        raise KthError(
            "acquisition",
            "current 00sequences.txt SHA-256 differs from the trusted acquisition record",
        )
    table_bytes = table.source_path.stat().st_size
    if table_artifact.get("bytes") != table_bytes:
        raise KthError(
            "acquisition",
            "current 00sequences.txt length differs from the trusted acquisition record",
        )
    action_artifacts: dict[str, Mapping[str, Any]] = {}
    for artifact in artifacts:
        if artifact.get("kind") != "action_archive":
            continue
        action = artifact.get("action")
        if action not in kth_io.KTH_ACTIONS:
            raise KthError("acquisition", f"invalid action archive record {action!r}")
        if action in action_artifacts:
            raise KthError("acquisition", f"multiple action archive records for {action}")
        if not _is_sha256(artifact.get("sha256")):
            raise KthError("acquisition", f"invalid archive SHA-256 for {action}")
        if type(artifact.get("bytes")) is not int or artifact["bytes"] <= 0:
            raise KthError("acquisition", f"invalid archive length for {action}")
        action_artifacts[action] = artifact
    extractions = acquisition.get("extractions")
    if not isinstance(extractions, list):
        raise KthError("acquisition", "extractions must be a list")
    records: dict[str, TrustedSourceRecord] = {}
    seen_actions: set[str] = set()
    for extraction in extractions:
        if not isinstance(extraction, Mapping):
            raise KthError("acquisition", "every extraction record must be an object")
        action = extraction.get("action")
        if action not in kth_io.KTH_ACTIONS:
            raise KthError("acquisition", f"invalid extraction action {action!r}")
        if action in seen_actions:
            raise KthError("acquisition", f"duplicate extraction record for {action}")
        seen_actions.add(action)
        archive_artifact = action_artifacts.get(action)
        if archive_artifact is None:
            raise KthError(
                "acquisition",
                f"extraction for {action} has no archive-digest-bound acquisition record",
            )
        if extraction.get("archive_sha256") != archive_artifact.get("sha256"):
            raise KthError(
                "acquisition",
                f"extraction {action} is not bound to the original archive SHA-256",
            )
        if extraction.get("archive_bytes") != archive_artifact.get("bytes"):
            raise KthError(
                "acquisition",
                f"extraction {action} archive length differs from the acquisition record",
            )
        selected = extraction.get("selected_source_keys")
        if selected is not None:
            try:
                selected_keys = kth_io.normalize_source_keys(selected)
            except KthIOError as error:
                raise KthError(error.field, error.message) from None
            for key in selected_keys or ():
                annotation = table.files.get(key)
                if annotation is None:
                    raise KthError(
                        "acquisition",
                        f"extracted selection {key!r} is not in the official sequence table",
                    )
                if annotation.action != action:
                    raise KthError(
                        "acquisition",
                        f"extracted selection {key!r} conflicts with action {action}",
                    )
            selected_set = set(selected_keys or ())
        else:
            selected_set = None
        extracted_records = extraction.get("extracted")
        if not isinstance(extracted_records, list):
            raise KthError("acquisition", f"extraction {action} has no extracted member list")
        for record in extracted_records:
            if not isinstance(record, Mapping):
                raise KthError("acquisition", "every extracted member record must be an object")
            source_key = record.get("source_key")
            if not isinstance(source_key, str):
                raise KthError("acquisition", "extracted member has no string source_key")
            annotation = table.files.get(source_key)
            if annotation is None:
                raise KthError(
                    "acquisition",
                    f"extracted member {source_key!r} is not in the official sequence table",
                )
            if annotation.action != action:
                raise KthError(
                    "acquisition",
                    f"extracted member {source_key!r} conflicts with action {action}",
                )
            member_name = record.get("member_name")
            if not isinstance(member_name, str):
                raise KthError("acquisition", f"{source_key} has no member_name")
            try:
                member_person, member_action, member_scenario = kth_io.parse_member_name(member_name)
            except KthIOError as error:
                raise KthError(error.field, error.message) from None
            if (member_person, member_action, member_scenario) != (
                annotation.person,
                annotation.action,
                annotation.scenario,
            ):
                raise KthError(
                    "acquisition",
                    f"member_name {member_name!r} is bound to a different person/action/scenario than {source_key}",
                )
            if record.get("filename") != annotation.video_filename:
                raise KthError(
                    "acquisition",
                    f"extracted filename for {source_key} differs from the official table",
                )
            split = trusted.get(annotation.person)
            if split is None:
                raise KthError("acquisition", f"{source_key} has an unknown official person")
            if record.get("split") != split:
                raise KthError(
                    "acquisition",
                    f"extracted split for {source_key} contradicts the trusted official partition",
                )
            extracted_flag = record.get("extracted", False)
            reused_flag = record.get("reused", False)
            if type(extracted_flag) is not bool or type(reused_flag) is not bool:
                raise KthError("acquisition", f"{source_key} extraction flags must be booleans")
            record_bytes = record.get("bytes")
            record_sha = record.get("sha256")
            if split == "test":
                if extracted_flag or reused_flag or record_bytes != 0 or record_sha != "":
                    raise KthError(
                        "acquisition",
                        f"sealed test member {source_key} must remain metadata-only",
                    )
                continue
            if split not in ("train", "dev"):
                raise KthError("acquisition", f"{source_key} has no train/dev split")
            if selected_set is not None and source_key not in selected_set:
                raise KthError(
                    "acquisition",
                    f"train/dev member {source_key} is absent from the extraction selection",
                )
            if not (extracted_flag or reused_flag):
                raise KthError(
                    "acquisition",
                    f"train/dev member {source_key} has neither extracted nor reused evidence",
                )
            if type(record_bytes) is not int or record_bytes <= 0:
                raise KthError("acquisition", f"{source_key} has invalid extracted length")
            if not _is_sha256(record_sha):
                raise KthError("acquisition", f"{source_key} has invalid extracted SHA-256")
            if source_key in records:
                raise KthError("acquisition", f"duplicate trusted member record {source_key}")
            records[source_key] = TrustedSourceRecord(
                source_key=source_key,
                filename=annotation.video_filename,
                member_name=member_name,
                bytes=record_bytes,
                sha256=record_sha,
                split=split,
                extracted=extracted_flag,
                reused=reused_flag,
            )
    return records


def _expected_action_inventory(
    table: KthSequenceTable,
    partition: SubjectPartition,
    actions: Sequence[str],
) -> list[str]:
    trusted = trusted_person_to_split(partition)
    selected_actions = set(actions)
    return sorted(
        key
        for key, annotation in table.files.items()
        if trusted.get(annotation.person) in ("train", "dev")
        and annotation.action in selected_actions
    )


def _coverage_for_catalog(catalog: KthCatalog) -> dict[str, Any]:
    selection = catalog.selection
    actions = list(selection.get("actions") or [])
    expected = _expected_action_inventory(catalog.table, catalog.partition, actions)
    available = sorted(source.source_key for source in catalog.sources)
    expected_set = set(expected)
    available_set = set(available)
    action_missing = sorted(expected_set - available_set)
    requested_raw = selection.get("source_keys")
    if requested_raw is not None:
        requested = sorted(str(key) for key in requested_raw)
        requested_missing = sorted(set(requested) - available_set)
        mode = "explicit_source_keys"
        requested_complete = not requested_missing and bool(requested)
    else:
        requested = None
        requested_missing = []
        mode = "action_inventory"
        requested_complete = None
    return {
        "mode": mode,
        "selected_actions": sorted(actions),
        "expected_action_inventory_source_keys": expected,
        "available_action_inventory_source_keys": available,
        "missing_action_inventory_source_keys": action_missing,
        "action_inventory_complete": not action_missing and bool(expected),
        "requested_source_keys": requested,
        "missing_requested_source_keys": requested_missing,
        "requested_source_keys_complete": requested_complete,
        "verification_scope": (
            "explicit_requested_source_keys"
            if mode == "explicit_source_keys"
            else "selected_action_inventory"
        ),
    }


def _selection_complete(coverage: Mapping[str, Any]) -> bool:
    if coverage["mode"] == "explicit_source_keys":
        return bool(coverage["requested_source_keys_complete"])
    return bool(coverage["action_inventory_complete"])


def _verified_source_from_record(
    raw: Path,
    source_key: str,
    annotation: KthFileAnnotation,
    trusted_record: TrustedSourceRecord,
    partition: SubjectPartition,
    *,
    require_current_file: bool,
) -> KthSource | None:
    trusted_split = trusted_person_to_split(partition)
    split = trusted_split.get(annotation.person)
    if split is None:
        raise KthError("people", f"unknown official person {annotation.person}")
    if trusted_record.split != split:
        raise KthError(
            "acquisition",
            f"trusted record split for {source_key} contradicts the official partition",
        )
    if (
        trusted_record.filename != annotation.video_filename
        or trusted_record.member_name.split("/")[-1] != annotation.video_filename
        or trusted_record.source_key != source_key
    ):
        raise KthError("acquisition", f"trusted source identity mismatch for {source_key}")
    path = raw / "videos" / annotation.video_filename
    if not path.is_file():
        if require_current_file:
            raise KthError(
                "source_identity",
                f"trusted source {source_key} is missing its current extracted file {path.name}",
            )
        return None
    current_bytes = path.stat().st_size
    current_sha = kth_io.sha256_file(path)
    if current_bytes != trusted_record.bytes or current_sha != trusted_record.sha256:
        raise KthError(
            "source_identity",
            f"current file {path.name} does not match the trusted acquisition member "
            f"for {source_key} (length/SHA-256)",
        )
    source = KthSource(
        annotation=annotation,
        split=split,
        source_file_sha256=current_sha,
        source_file_bytes=current_bytes,
        source_kind="real_kth",
        synthetic_fixture=False,
        path=path,
    )
    _validate_annotation_source(source, partition)
    return source


def build_real_catalog(
    raw_root: str | os.PathLike[str],
    table: KthSequenceTable,
    partition: SubjectPartition,
    *,
    actions: Sequence[str] | None = None,
    source_keys: Sequence[str] | None = None,
) -> KthCatalog:
    raw = Path(raw_root)
    trusted = trusted_person_to_split(partition)
    _validate_table_header(table)
    try:
        selection_actions = kth_io.normalize_action_selection(actions)
        requested_keys = kth_io.normalize_source_keys(source_keys)
    except KthIOError as error:
        raise KthError(error.field, error.message) from None
    selected_keys = set(requested_keys) if requested_keys is not None else None
    trusted_records = _load_trusted_source_records(raw, table, partition)
    video_dir = raw / "videos"
    sources: list[KthSource] = []
    missing: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    if requested_keys is not None:
        for key in requested_keys:
            annotation = table.files.get(key)
            if annotation is None:
                raise KthError(
                    "source_keys",
                    f"explicit source key {key!r} is not in the official sequence table",
                )
            if annotation.action not in selection_actions:
                raise KthError(
                    "source_keys",
                    f"explicit source key {key!r} conflicts with the selected actions",
                )
            split = trusted.get(annotation.person)
            if split is None:
                raise KthError("people", f"source key {key!r} has unknown person {annotation.person}")
            if split not in ("train", "dev"):
                raise KthError(
                    "people",
                    f"explicit source key {key!r} resolves to sealed test person "
                    f"{annotation.person}",
                )
            if annotation.missing_media:
                raise KthError(
                    "source_keys",
                    f"explicit source key {key!r} has no official media",
                )
            trusted_record = trusted_records.get(key)
            if trusted_record is None:
                raise KthError(
                    "source_identity",
                    f"explicit source key {key!r} has no trusted acquisition member record",
                )
            source = _verified_source_from_record(
                raw,
                key,
                annotation,
                trusted_record,
                partition,
                require_current_file=True,
            )
            if source is None:
                raise KthError(
                    "source_identity",
                    f"explicit source key {key!r} has no usable extracted video",
                )
            sources.append(source)
        if sorted(source.source_key for source in sources) != sorted(requested_keys):
            raise KthError(
                "source_keys",
                "explicit requested source-key set does not match the verified available set",
            )
    else:
        for key, annotation in sorted(table.files.items()):
            split = trusted.get(annotation.person)
            if split is None:
                continue
            if split not in ("train", "dev"):
                continue
            if annotation.action not in selection_actions:
                continue
            if annotation.missing_media:
                missing.append(
                    {"kind": "missing_media", "source_key": key, "split": split}
                )
                continue
            trusted_record = trusted_records.get(key)
            if trusted_record is None:
                missing.append(
                    {
                        "kind": "missing_trusted_source",
                        "source_key": key,
                        "split": split,
                        "filename": annotation.video_filename,
                    }
                )
                continue
            source = _verified_source_from_record(
                raw,
                key,
                annotation,
                trusted_record,
                partition,
                require_current_file=False,
            )
            if source is None:
                missing.append(
                    {
                        "kind": "missing_video",
                        "source_key": key,
                        "split": split,
                        "filename": annotation.video_filename,
                    }
                )
                continue
            sources.append(source)
    known_filenames = {annotation.video_filename for annotation in table.files.values()}
    if video_dir.is_dir():
        for path in sorted(video_dir.iterdir()):
            if not path.is_file():
                continue
            try:
                person, _action, _scenario = kth_io.parse_member_name(path.name)
            except KthIOError:
                issues.append({"kind": "unmatched_video_file", "filename": path.name})
                continue
            if trusted.get(person) == "test":
                # Metadata only: never hash or decode a sealed-test video file.
                issues.append({"kind": "sealed_test_file_present", "filename": path.name})
            elif path.name not in known_filenames:
                issues.append({"kind": "unmatched_video_file", "filename": path.name})
    sources.sort(key=_sort_key)
    return KthCatalog(
        sources=tuple(sources),
        table=table,
        partition=partition,
        source_kind="real_kth",
        selection={
            "source_kind": "real_kth",
            "actions": list(selection_actions),
            "source_keys": sorted(selected_keys) if selected_keys is not None else None,
        },
        missing=tuple(missing),
        issues=tuple(issues),
        sealed_test_metadata=sealed_test_metadata(table, partition),
    )


def _fixture_source_sha(source_key: str, spec: SyntheticVideoSpec) -> str:
    descriptor = json.dumps(
        {
            "schema": "kth-synthetic-video-v1",
            "source_key": source_key,
            "frame_count": spec.frame_count,
            "seed": spec.seed,
            "fps": spec.fps,
            "width": spec.width,
            "height": spec.height,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(descriptor).hexdigest()


def load_fixture_manifest(
    manifest_path: str | os.PathLike[str],
    partition: SubjectPartition,
    *,
    table: KthSequenceTable | None = None,
) -> tuple[KthCatalog, SyntheticFixtureDecoder]:
    path = Path(manifest_path)
    trusted = trusted_person_to_split(partition)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("schema") != "kth-synthetic-fixture-v1":
        raise KthError("fixture", "expected kth-synthetic-fixture-v1 manifest")
    if table is None:
        table_name = payload.get("table")
        if not isinstance(table_name, str):
            raise KthError("fixture", "fixture manifest requires a table path")
        table = kth_io.parse_sequence_table(
            path.parent / table_name,
            require_complete=False,
        )
    _validate_table_header(table)
    videos = payload.get("videos")
    if not isinstance(videos, list) or not videos:
        raise KthError("fixture", "fixture manifest requires a non-empty videos list")
    sources: list[KthSource] = []
    specs: dict[str, SyntheticVideoSpec] = {}
    for entry in videos:
        if not isinstance(entry, Mapping):
            raise KthError("fixture", "video entry must be an object")
        key = entry.get("source_key")
        if not isinstance(key, str) or key not in table.files:
            raise KthError("fixture", f"unknown fixture source_key {key!r}")
        annotation = table.files[key]
        split = trusted.get(annotation.person)
        if split is None:
            raise KthError("people", f"fixture person{annotation.person} is not in the official partition")
        if split not in ("train", "dev"):
            raise KthError(
                "people",
                f"fixture person{annotation.person} is sealed test; refusing to decode",
            )
        frame_count = entry.get("frame_count")
        if type(frame_count) is not int or frame_count < 1:
            raise KthError("fixture", "frame_count must be a positive integer")
        spec = SyntheticVideoSpec(
            frame_count=frame_count,
            seed=int(entry.get("seed", 0)),
            fps=float(entry.get("fps", SOURCE_FPS)),
            width=int(entry.get("width", SOURCE_WIDTH)),
            height=int(entry.get("height", SOURCE_HEIGHT)),
        )
        source = KthSource(
            annotation=annotation,
            split=split,
            source_file_sha256=_fixture_source_sha(key, spec),
            source_file_bytes=spec.frame_count * spec.width * spec.height,
            source_kind="synthetic_fixture",
            synthetic_fixture=True,
            fixture_spec=spec,
        )
        _validate_annotation_source(source, partition)
        sources.append(source)
        specs[annotation.video_filename] = spec
    sources.sort(key=_sort_key)
    return (
        KthCatalog(
            sources=tuple(sources),
            table=table,
            partition=partition,
            source_kind="synthetic_fixture",
            selection={
                "source_kind": "synthetic_fixture",
                "actions": sorted({source.action for source in sources}),
                "source_keys": sorted({source.source_key for source in sources}),
                "fixture_manifest_sha256": kth_io.sha256_file(path),
            },
            missing=tuple(),
            issues=tuple(),
            sealed_test_metadata=sealed_test_metadata(table, partition),
        ),
        SyntheticFixtureDecoder(specs),
    )


def sealed_test_metadata(
    table: KthSequenceTable,
    partition: SubjectPartition,
) -> dict[str, Any]:
    """Metadata only: no test video is opened, decoded, or extracted."""

    trusted = trusted_person_to_split(partition)
    _validate_table_header(table)
    files: list[dict[str, Any]] = []
    for key, annotation in sorted(table.files.items()):
        if trusted.get(annotation.person) != "test":
            continue
        files.append(
            {
                "source_key": key,
                "filename": annotation.video_filename,
                "person": annotation.person,
                "action": annotation.action,
                "scenario": annotation.scenario,
                "missing_media": annotation.missing_media,
                "segments": [
                    {
                        "segment_index": segment.segment_index,
                        "start_1": segment.start_1,
                        "end_1": segment.end_1,
                        "start_0": segment.start_0,
                        "end_0_exclusive": segment.end_0_exclusive,
                    }
                    for segment in annotation.segments
                ],
            }
        )
    return {
        "policy": "sealed test subjects: metadata only; no video decode, frame extraction, A4 rows, or evaluation",
        "persons": list(OFFICIAL_TEST),
        "files": files,
    }


def window_starts_for_segment(
    segment: KthSegment,
    *,
    decoded_frame_count: int | None = None,
) -> tuple[tuple[int, ...], str | None, int]:
    """Return 0-based absolute starts, a skip reason, and leftover frames."""

    if segment.reversed:
        return tuple(), "reversed_segment", 0
    if decoded_frame_count is not None and segment.end_0_exclusive > decoded_frame_count:
        return tuple(), "segment_out_of_range", 0
    length = segment.end_0_exclusive - segment.start_0
    if length < WINDOW_FRAMES:
        return tuple(), "segment_shorter_than_20", length
    starts = tuple(
        range(
            segment.start_0,
            segment.end_0_exclusive - WINDOW_FRAMES + 1,
            STRIDE,
        )
    )
    leftover = length - WINDOW_FRAMES * len(starts)
    return starts, None, leftover


def _axis_weights(source_size: int, target_size: int) -> tuple[tuple[tuple[int, float], ...], ...]:
    scale = source_size / target_size
    result: list[tuple[tuple[int, float], ...]] = []
    for output_index in range(target_size):
        start = output_index * scale
        end = (output_index + 1) * scale
        weights: list[tuple[int, float]] = []
        source_index = math.floor(start)
        while source_index < math.ceil(end):
            left = max(start, source_index)
            right = min(end, source_index + 1)
            if right > left:
                weights.append((source_index, (right - left) / scale))
            source_index += 1
        if not weights:
            raise KthError("resize", "empty area-resize weight row")
        result.append(tuple(weights))
    return tuple(result)


_X_WEIGHTS = _axis_weights(SOURCE_WIDTH, RESIZED_WIDTH)
_Y_WEIGHTS = _axis_weights(SOURCE_HEIGHT, RESIZED_HEIGHT)


def preprocess_gray_frame(frame: bytes) -> array:
    if not isinstance(frame, (bytes, bytearray)) or len(frame) != SOURCE_WIDTH * SOURCE_HEIGHT:
        raise KthError("frame", "native grayscale frame must be 160x120 bytes")
    resized = [0.0] * (RESIZED_WIDTH * RESIZED_HEIGHT)
    for output_y, y_weights in enumerate(_Y_WEIGHTS):
        for output_x, x_weights in enumerate(_X_WEIGHTS):
            total = 0.0
            for source_y, wy in y_weights:
                row_offset = source_y * SOURCE_WIDTH
                for source_x, wx in x_weights:
                    total += frame[row_offset + source_x] * wy * wx
            resized[output_y * RESIZED_WIDTH + output_x] = total / 255.0
    output = array("f", [0.0]) * FRAME_PIXELS
    for row in range(RESIZED_HEIGHT):
        destination = (row + PAD_TOP) * OUTPUT_WIDTH
        output[destination : destination + RESIZED_WIDTH] = array(
            "f", resized[row * RESIZED_WIDTH : (row + 1) * RESIZED_WIDTH]
        )
    return output


@dataclass(frozen=True)
class KthSample:
    dataset: str
    split: str
    subject_id: str
    group_id: str
    source_id: str
    sample_id: str
    origin: int
    frame_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    fps: float
    generator_seed: int
    frames: array
    parameters: Mapping[str, Any]
    source_file_sha256: str
    segment_sha256: str
    synthetic_fixture: bool

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (WINDOW_FRAMES, 1, OUTPUT_HEIGHT, OUTPUT_WIDTH)

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def long_history(self) -> array:
        return self.frames[:HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def short_history(self) -> array:
        return self.frames[
            (HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS
        ]

    @property
    def target(self) -> array:
        return self.frames[HISTORY_FRAMES * FRAME_PIXELS :]

    def frame(self, index: int) -> array:
        if type(index) is not int or not 0 <= index < WINDOW_FRAMES:
            raise KthError("frame_index", "must be an integer in the window")
        start = index * FRAME_PIXELS
        return self.frames[start : start + FRAME_PIXELS]

    def pixel_hashes(self) -> PixelHashes:
        return pixel_hashes(self.frames)


def _build_sample(
    *,
    source: KthSource,
    segment: KthSegment,
    start_0: int,
    segment_hash: str,
    decoded_frame_count: int,
    info: kth_io.KthVideoInfo,
    preprocessed: Sequence[array],
    table: KthSequenceTable,
    partition: SubjectPartition,
    segment_leftover: int,
) -> KthSample:
    frames = array("f")
    for absolute_frame in range(start_0, start_0 + WINDOW_FRAMES):
        frames.extend(preprocessed[absolute_frame])
    sample_id = (
        f"{source.source_id}-seg{segment.segment_index:02d}-"
        f"s{start_0:06d}"
    )
    parameters = {
        "protocol": PROTOCOL,
        "dataset_role": "derived_video_prediction_engineering",
        "source_kind": source.source_kind,
        "synthetic_fixture": source.synthetic_fixture,
        "source_page": SOURCE_PAGE,
        "official_table_url": TABLE_URL,
        "official_table_sha256": table.sha256,
        "subjects_config_sha256": partition.config_sha256,
        "license": kth_io.KTH_LICENSE,
        "citation": kth_io.KTH_CITATION,
        "person": source.person,
        "action": source.action,
        "scenario": source.scenario,
        "source_key": source.source_key,
        "source_file": source.filename,
        "source_file_sha256": source.source_file_sha256,
        "source_file_bytes": source.source_file_bytes,
        "source_frame_count": decoded_frame_count,
        "fps": info.fps,
        "source_width": info.width,
        "source_height": info.height,
        "segment_index": segment.segment_index,
        "segment_start_1based": segment.start_1,
        "segment_end_1based": segment.end_1,
        "segment_start_0based": segment.start_0,
        "segment_end_0based_exclusive": segment.end_0_exclusive,
        "segment_sha256": segment_hash,
        "segment_leftover_frames": segment_leftover,
        "window_start_0based": start_0,
        "window_end_0based_exclusive": start_0 + WINDOW_FRAMES,
        "frame_indices_absolute": list(range(start_0, start_0 + WINDOW_FRAMES)),
        "origin": start_0 + ORIGIN_OFFSET,
        "long_frame_ids": list(range(start_0, start_0 + HISTORY_FRAMES)),
        "short_frame_ids": list(range(start_0 + HISTORY_FRAMES - 2, start_0 + HISTORY_FRAMES)),
        "target_frame_ids": list(
            range(start_0 + HISTORY_FRAMES, start_0 + WINDOW_FRAMES)
        ),
        "decoder": info.decoder,
        "decoder_version": info.decoder_version,
        "preprocessing_version": PREPROCESSING_VERSION,
        "preprocessing": {
            "source_normalization": "ffmpeg gray uint8",
            "resize": "area weights, fixed kth-gray-area-v1, 160x120 -> 64x48",
            "pad": "8 zero rows top and bottom",
            "output": "[20,1,64,64] float32 in [0,1]",
            "interpolation": "area overlap weights; no frame interpolation",
        },
        "test_subject_sealed": False,
    }
    return KthSample(
        dataset=DATASET,
        split=source.split,
        subject_id=source.subject_id,
        group_id=source.group_id,
        source_id=source.source_id,
        sample_id=sample_id,
        origin=start_0 + ORIGIN_OFFSET,
        frame_ids=tuple(range(start_0, start_0 + HISTORY_FRAMES)),
        target_ids=tuple(range(start_0 + HISTORY_FRAMES, start_0 + WINDOW_FRAMES)),
        fps=SOURCE_FPS,
        generator_seed=GENERATOR_SEED,
        frames=frames,
        parameters=parameters,
        source_file_sha256=source.source_file_sha256,
        segment_sha256=segment_hash,
        synthetic_fixture=source.synthetic_fixture,
    )


def iter_samples(
    catalog: KthCatalog,
    decoder: Any,
    *,
    limit: int | None = None,
    issues: list[dict[str, Any]] | None = None,
) -> Iterator[KthSample]:
    if limit is not None and (type(limit) is not int or limit < 0):
        raise KthError("limit", "must be a non-negative integer or None")
    if issues is None:
        issues = []
    emitted = 0
    for source in sorted(catalog.sources, key=_sort_key):
        _validate_annotation_source(source, catalog.partition)
        if source.split == "test":
            raise KthError("people", "test source must never be decoded")
        if source.source_kind == "synthetic_fixture" and source.fixture_spec is not None:
            expected_path = Path(source.filename)
        else:
            expected_path = source.decoder_path
        info, native_frames = decoder.decode(expected_path)
        if abs(info.fps - SOURCE_FPS) > 1e-6:
            raise KthError("fps", f"{source.source_key} fps {info.fps} is not 25")
        if info.width != SOURCE_WIDTH or info.height != SOURCE_HEIGHT:
            raise KthError(
                "size",
                f"{source.source_key} is {info.width}x{info.height}, expected 160x120",
            )
        if info.frame_count != len(native_frames):
            raise KthError("frame_count", "decoder metadata/frame count mismatch")
        for frame in native_frames:
            if not isinstance(frame, (bytes, bytearray)) or len(frame) != SOURCE_WIDTH * SOURCE_HEIGHT:
                raise KthError("frame", "bad native grayscale frame")
        preprocessed = [preprocess_gray_frame(frame) for frame in native_frames]
        annotation = source.annotation
        for segment in annotation.segments:
            starts, reason, leftover = window_starts_for_segment(
                segment,
                decoded_frame_count=info.frame_count,
            )
            if reason is not None:
                issues.append(
                    {
                        "kind": reason,
                        "source_key": source.source_key,
                        "segment_index": segment.segment_index,
                        "frame_count": info.frame_count,
                    }
                )
                continue
            segment_frames = preprocessed[segment.start_0 : segment.end_0_exclusive]
            segment_values = array("f")
            for frame in segment_frames:
                segment_values.extend(frame)
            segment_hash = sha256_float32(segment_values)
            for start in starts:
                if limit is not None and emitted >= limit:
                    return
                sample = _build_sample(
                    source=source,
                    segment=segment,
                    start_0=start,
                    segment_hash=segment_hash,
                    decoded_frame_count=info.frame_count,
                    info=info,
                    preprocessed=preprocessed,
                    table=catalog.table,
                    partition=catalog.partition,
                    segment_leftover=leftover,
                )
                emitted += 1
                yield sample


def generate_samples(
    catalog: KthCatalog,
    decoder: Any,
    *,
    limit: int | None = None,
) -> tuple[list[KthSample], list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    samples = list(iter_samples(catalog, decoder, limit=limit, issues=issues))
    return samples, issues


def split_row_for_sample(sample: KthSample) -> dict[str, Any]:
    hashes = sample.pixel_hashes()
    return {
        "dataset": sample.dataset,
        "split": sample.split,
        "source_id": sample.source_id,
        "subject_id": sample.subject_id,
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


def _strict_mismatch(
    expected: Any,
    actual: Any,
    path: str = "",
) -> tuple[str, str] | None:
    label = path or "<row>"
    if type(expected) is not type(actual):
        return label, f"type {type(expected).__name__} != {type(actual).__name__}"
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            missing = sorted(set(expected) - set(actual), key=repr)
            extra = sorted(set(actual) - set(expected), key=repr)
            return label, f"missing={missing} extra={extra}"
        for key in sorted(expected, key=repr):
            child = f"{path}.{key}" if path else str(key)
            mismatch = _strict_mismatch(expected[key], actual[key], child)
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return label, f"length {len(expected)} != {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual)):
            mismatch = _strict_mismatch(left, right, f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
        return None
    if expected != actual:
        return label, f"expected {expected!r}, found {actual!r}"
    return None


def _verify_expected_row(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    sample_id: str,
) -> None:
    mismatch = _strict_mismatch(expected, actual)
    if mismatch is not None:
        field, detail = mismatch
        raise KthError(field, f"sample {sample_id} field {field}: {detail}")


def _split_statistics(samples: Sequence[KthSample], split: str) -> dict[str, Any]:
    selected = [sample for sample in samples if sample.split == split]
    actions: dict[str, int] = defaultdict(int)
    scenarios: dict[str, int] = defaultdict(int)
    segments: set[tuple[str, int]] = set()
    for sample in selected:
        parameters = sample.parameters
        actions[parameters["action"]] += 1
        scenarios[parameters["scenario"]] += 1
        segments.add((parameters["source_key"], parameters["segment_index"]))
    return {
        "persons": sorted({sample.parameters["person"] for sample in selected}),
        "videos": len({sample.source_id for sample in selected}),
        "segments": len(segments),
        "windows": len(selected),
        "actions": dict(sorted(actions.items())),
        "scenarios": dict(sorted(scenarios.items())),
    }


def _intersections(samples: Sequence[KthSample]) -> dict[str, Any]:
    train = [sample for sample in samples if sample.split == "train"]
    dev = [sample for sample in samples if sample.split == "dev"]

    def digest_set(items: Sequence[KthSample], key) -> set[str]:
        return {key(sample) for sample in items}

    train_people = {sample.parameters["person"] for sample in train}
    dev_people = {sample.parameters["person"] for sample in dev}
    train_sources = {sample.source_file_sha256 for sample in train}
    dev_sources = {sample.source_file_sha256 for sample in dev}
    train_windows = {sample.pixel_hashes().source_sha256 for sample in train}
    dev_windows = {sample.pixel_hashes().source_sha256 for sample in dev}
    train_segments = {sample.segment_sha256 for sample in train}
    dev_segments = {sample.segment_sha256 for sample in dev}
    return {
        "person_intersection": len(train_people & dev_people),
        "source_file_sha256_intersection": len(train_sources & dev_sources),
        "full_window_sha256_intersection": len(train_windows & dev_windows),
        "full_segment_sha256_intersection": len(train_segments & dev_segments),
        "train_person_count": len(train_people),
        "dev_person_count": len(dev_people),
        "train_source_file_count": len(train_sources),
        "dev_source_file_count": len(dev_sources),
        "train_full_window_count": len(train_windows),
        "dev_full_window_count": len(dev_windows),
        "train_full_segment_count": len(train_segments),
        "dev_full_segment_count": len(dev_segments),
    }


def build_report(
    catalog: KthCatalog,
    samples: Sequence[KthSample],
    issues: Sequence[Mapping[str, Any]],
    *,
    selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    selected = dict(catalog.selection if selection is None else selection)
    return {
        "schema": "kth-v1-report",
        "protocol": PROTOCOL,
        "derived_protocol_note": (
            "Video-prediction windows are a derived engineering protocol; "
            "this is not the original KTH action-recognition evaluation."
        ),
        "dataset": DATASET,
        "source_kind": catalog.source_kind,
        "synthetic_fixture": catalog.source_kind == "synthetic_fixture",
        "official_page": SOURCE_PAGE,
        "official_table_url": TABLE_URL,
        "official_table_sha256": catalog.table.sha256,
        "subjects_config_sha256": catalog.partition.config_sha256,
        "license": catalog.partition.license,
        "citation": catalog.partition.citation,
        "selection": selected,
        "per_split": {
            "train": _split_statistics(samples, "train"),
            "dev": _split_statistics(samples, "dev"),
        },
        "coverage": _coverage_for_catalog(catalog),
        "intersections": _intersections(samples),
        "table_report": catalog.table.issue_report(),
        "missing_sources": list(catalog.missing),
        "issues": list(issues) + list(catalog.issues),
        "sealed_test_metadata": dict(catalog.sealed_test_metadata),
        "preprocessing_version": PREPROCESSING_VERSION,
        "generator_version": GENERATOR_VERSION,
        "test_subject_a4_rows": 0,
    }


def write_evidence(
    catalog: KthCatalog,
    samples: Sequence[KthSample],
    issues: Sequence[Mapping[str, Any]],
    *,
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    fixture_manifest: str | os.PathLike[str] | None = None,
    limit: int | None = None,
    acquisition: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists():
        raise KthError("output", f"refusing to overwrite {output}")
    output.mkdir(parents=True, exist_ok=False)
    selection = dict(catalog.selection)
    if limit is not None:
        selection["limit"] = limit
    rows = [split_row_for_sample(sample) for sample in samples]
    validate_unique_content(rows)
    validate_split_manifest(rows)
    if any(row["split"] not in ("train", "dev") for row in rows):
        raise KthError("split", "only train/dev KTH rows may enter A4")
    write_split_manifest(rows, config_path, output)
    sequences_dir = output / "sequences"
    sequences_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev"):
        split_samples = [sample for sample in samples if sample.split == split]
        values = array("f")
        for sample in split_samples:
            values.extend(sample.frames)
        mnist_io.write_npy_float32(
            sequences_dir / f"{split}_sequences.npy",
            values,
            shape=(len(split_samples), WINDOW_FRAMES, 1, OUTPUT_HEIGHT, OUTPUT_WIDTH),
        )
    report = build_report(catalog, samples, issues, selection=selection)
    (output / "kth_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "kth_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "sealed_test_metadata.json").write_text(
        json.dumps(catalog.sealed_test_metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    source_manifest = {
        "schema": "kth-v1-source-manifest",
        "source_kind": catalog.source_kind,
        "sources": [
            {
                "source_key": source.source_key,
                "filename": source.filename,
                "person": source.person,
                "action": source.action,
                "scenario": source.scenario,
                "split": source.split,
                "source_file_sha256": source.source_file_sha256,
                "source_file_bytes": source.source_file_bytes,
                "synthetic_fixture": source.synthetic_fixture,
            }
            for source in sorted(catalog.sources, key=_sort_key)
        ],
        "missing": list(catalog.missing),
        "issues": list(catalog.issues),
    }
    (output / "source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if acquisition is not None:
        (output / "raw_acquisition.json").write_text(
            json.dumps(acquisition, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if fixture_manifest is not None:
        fixture_path = Path(fixture_manifest)
        fixture_payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        table_name = fixture_payload.get("table")
        if isinstance(table_name, str):
            source_table = fixture_path.parent / table_name
            if source_table.is_file():
                destination_name = Path(table_name).name
                fixture_payload["table"] = destination_name
                (output / destination_name).write_bytes(source_table.read_bytes())
        (output / "fixture_manifest.json").write_text(
            json.dumps(fixture_payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    return report


def _read_sequences(
    root: Path,
    split: str,
    expected_count: int,
) -> array:
    path = root / "sequences" / f"{split}_sequences.npy"
    values, shape = mnist_io.read_npy_float32(path)
    expected_shape = (expected_count, WINDOW_FRAMES, 1, OUTPUT_HEIGHT, OUTPUT_WIDTH)
    if shape != expected_shape:
        raise KthError("shape", f"{path.name} shape {shape} != {expected_shape}")
    return values


def verify_evidence(
    *,
    raw_root: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    subjects_path: str | os.PathLike[str],
    table_path: str | os.PathLike[str] | None = None,
    fixture_manifest: str | os.PathLike[str] | None = None,
    decoder: Any | None = None,
) -> dict[str, Any]:
    root = Path(output_dir)
    selection_path = root / "kth_selection.json"
    if not selection_path.is_file():
        raise KthError("selection", "kth_selection.json is required")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if not isinstance(selection, Mapping):
        raise KthError("selection", "selection must be an object")
    source_kind = selection.get("source_kind")
    if source_kind not in ("real_kth", "synthetic_fixture"):
        raise KthError("selection", "invalid source_kind")
    partition_seed_table = None
    if source_kind == "synthetic_fixture":
        if fixture_manifest is None:
            candidate = root / "fixture_manifest.json"
            if candidate.is_file():
                fixture_manifest = candidate
        if fixture_manifest is None:
            raise KthError("fixture", "synthetic verification requires fixture manifest")
        fixture_path = Path(fixture_manifest)
        fixture_payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        table_name = fixture_payload.get("table")
        if not isinstance(table_name, str):
            raise KthError("fixture", "fixture manifest has no table")
        table = kth_io.parse_sequence_table(
            fixture_path.parent / table_name,
            require_complete=False,
        )
    else:
        if table_path is None:
            table_path = Path(raw_root) / "00sequences.txt"
        table = kth_io.parse_sequence_table(table_path)
    partition = load_subject_config(subjects_path, table=table)
    if source_kind == "synthetic_fixture":
        catalog, default_decoder = load_fixture_manifest(
            fixture_manifest,
            partition,
            table=table,
        )
        active_decoder = decoder or default_decoder
    else:
        catalog = build_real_catalog(
            raw_root,
            table,
            partition,
            actions=selection.get("actions"),
            source_keys=selection.get("source_keys"),
        )
        if catalog.source_kind != source_kind:
            raise KthError("selection", "source kind does not match catalog")
        if decoder is None:
            active_decoder = kth_io.ImageioFfmpegDecoder()
        else:
            active_decoder = decoder
    expected_samples, issues = generate_samples(
        catalog,
        active_decoder,
        limit=selection.get("limit"),
    )
    rows = read_split_manifest(config_path, root)
    validate_unique_content(rows)
    validate_split_manifest(rows)
    if any(row["split"] not in ("train", "dev") for row in rows):
        raise KthError("split", "KTH A4 must contain only train/dev")
    expected_by_id = {sample.sample_id: sample for sample in expected_samples}
    actual_by_id = {row["sample_id"]: row for row in rows}
    if len(actual_by_id) != len(rows):
        raise KthError("sample_id", "duplicate A4 sample_id")
    if set(actual_by_id) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(actual_by_id))
        extra = sorted(set(actual_by_id) - set(expected_by_id))
        raise KthError(
            "sample_set",
            f"A4 sample set differs from raw/official expected set; missing={missing[:5]}, extra={extra[:5]}",
        )
    for sample_id, expected_sample in expected_by_id.items():
        row = actual_by_id[sample_id]
        expected_row = split_row_for_sample(expected_sample)
        _verify_expected_row(expected_row, row, sample_id=sample_id)

    expected_train = [sample for sample in expected_samples if sample.split == "train"]
    expected_dev = [sample for sample in expected_samples if sample.split == "dev"]
    train_values = _read_sequences(root, "train", len(expected_train))
    dev_values = _read_sequences(root, "dev", len(expected_dev))
    for split, expected_list, values in (
        ("train", expected_train, train_values),
        ("dev", expected_dev, dev_values),
    ):
        for index, sample in enumerate(expected_list):
            start = index * WINDOW_FRAMES * FRAME_PIXELS
            stored = values[start : start + WINDOW_FRAMES * FRAME_PIXELS]
            if len(stored) != len(sample.frames):
                raise KthError("shape", f"{split}[{index}] sequence is truncated")
            if any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0
                for value in stored
            ):
                raise KthError("pixels", f"{split}[{index}] contains out-of-range pixels")
            if stored != sample.frames:
                raise KthError(
                    "reconstruction",
                    f"{split}[{index}] stored sequence does not rebuild from raw/table/decoder",
                )
    report = build_report(catalog, expected_samples, issues, selection=selection)
    coverage = _coverage_for_catalog(catalog)
    return {
        "success": _selection_complete(coverage),
        "rows": len(rows),
        "train_samples": len(expected_train),
        "dev_samples": len(expected_dev),
        "source_kind": source_kind,
        "coverage": coverage,
        "intersections": report["intersections"],
        "per_split": report["per_split"],
        "table_issue_counts": report["table_report"]["issue_counts"],
        "sealed_test_metadata_only": True,
        "test_subject_a4_rows": 0,
    }


# ---------------------------------------------------------------------------
# Explicit raw acquisition and CLI
# ---------------------------------------------------------------------------

ACQUISITION_SCHEMA = "kth-acquisition-v1"
ACQUISITION_FILENAME = "kth_acquisition.json"


def acquisition_path(raw_root: str | os.PathLike[str]) -> Path:
    return Path(raw_root) / ACQUISITION_FILENAME


def load_acquisition(raw_root: str | os.PathLike[str]) -> dict[str, Any] | None:
    path = acquisition_path(raw_root)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") != ACQUISITION_SCHEMA:
        raise KthError("acquisition", "invalid acquisition manifest")
    return payload


def _base_acquisition() -> dict[str, Any]:
    return {
        "schema": ACQUISITION_SCHEMA,
        "source_page": SOURCE_PAGE,
        "sequence_table_url": TABLE_URL,
        "license": kth_io.KTH_LICENSE,
        "citation": kth_io.KTH_CITATION,
        "artifacts": [],
        "extractions": [],
    }


def _write_acquisition(raw_root: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    path = acquisition_path(raw_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _relative(raw_root: str | os.PathLike[str], path: str | os.PathLike[str]) -> str:
    return Path(path).resolve().relative_to(Path(raw_root).resolve()).as_posix()


def _replace_artifact(payload: dict[str, Any], artifact: dict[str, Any]) -> None:
    key = (artifact["kind"], artifact.get("action"), artifact["relative_path"])
    payload["artifacts"] = [
        item
        for item in payload["artifacts"]
        if (item["kind"], item.get("action"), item["relative_path"]) != key
    ]
    payload["artifacts"].append(artifact)


def fetch_table(raw_root: str | os.PathLike[str], *, ca_bundle: str | None = None) -> dict[str, Any]:
    raw = Path(raw_root)
    destination = raw / "00sequences.txt"
    info = kth_io.fetch_https(
        TABLE_URL,
        destination,
        ca_bundle=ca_bundle,
    )
    table = kth_io.parse_sequence_table(destination, require_complete=True)
    payload = load_acquisition(raw) or _base_acquisition()
    artifact = {
        "kind": "sequence_table",
        "action": None,
        "url": TABLE_URL,
        "relative_path": _relative(raw, destination),
        "bytes": info["bytes"],
        "sha256": info["sha256"],
        "published_sha256": None,
        "downloaded_utc": info.get("downloaded_utc")
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(destination.stat().st_mtime)),
        "integrity": "official HTTPS response, complete HTTP 200, local first-seen SHA-256",
        "official_rows": table.row_count,
        "official_segments": table.segment_count,
    }
    _replace_artifact(payload, artifact)
    _write_acquisition(raw, payload)
    return artifact


def fetch_action(
    raw_root: str | os.PathLike[str],
    action: str,
    *,
    ca_bundle: str | None = None,
) -> dict[str, Any]:
    if action not in kth_io.KTH_ACTIONS:
        raise KthError("action", f"unknown action {action!r}")
    raw = Path(raw_root)
    destination = raw / "archives" / kth_io.KTH_ARCHIVES[action]
    url = kth_io.OFFICIAL_ARCHIVE_BASE + kth_io.KTH_ARCHIVES[action]
    info = kth_io.fetch_https(url, destination, ca_bundle=ca_bundle)
    members, issues = kth_io.validate_archive_members(destination)
    payload = load_acquisition(raw) or _base_acquisition()
    artifact = {
        "kind": "action_archive",
        "action": action,
        "url": url,
        "relative_path": _relative(raw, destination),
        "bytes": info["bytes"],
        "sha256": info["sha256"],
        "published_sha256": None,
        "downloaded_utc": info.get("downloaded_utc")
        or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(destination.stat().st_mtime)),
        "integrity": "official HTTPS response plus complete SHA-256; central-directory names/types validated; selected train/dev members CRC-checked at extraction",
        "member_count": len(members),
        "unknown_members": issues,
    }
    _replace_artifact(payload, artifact)
    _write_acquisition(raw, payload)
    return artifact


def extract_action(
    raw_root: str | os.PathLike[str],
    action: str,
    subjects_path: str | os.PathLike[str],
    *,
    table_path: str | os.PathLike[str] | None = None,
    source_keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    raw = Path(raw_root)
    if action not in kth_io.KTH_ACTIONS:
        raise KthError("action", f"unknown action {action!r}")
    table_file = Path(table_path) if table_path is not None else raw / "00sequences.txt"
    table = kth_io.parse_sequence_table(table_file, require_complete=True)
    partition = load_subject_config(subjects_path, table=table)
    archive = raw / "archives" / kth_io.KTH_ARCHIVES[action]
    payload = load_acquisition(raw) or _base_acquisition()
    archive_artifact = _single_artifact(
        payload.get("artifacts", []),
        kind="action_archive",
        action=action,
    )
    if archive_artifact is None:
        raise KthError(
            "acquisition",
            "archive digest record is required before extraction can be recorded",
        )
    result = kth_io.extract_action_archive(
        archive,
        raw / "videos",
        table,
        person_to_split=partition.person_to_split,
        actions=[action],
        source_keys=source_keys,
        archive_sha256=archive_artifact.get("sha256"),
        archive_bytes=archive_artifact.get("bytes"),
    )
    payload = load_acquisition(raw) or _base_acquisition()
    payload["extractions"] = [
        item
        for item in payload.get("extractions", [])
        if item.get("action") != action
    ]
    payload["extractions"].append(
        {
            "action": action,
            "archive_relative_path": _relative(raw, archive),
            "archive_sha256": result["archive_sha256"],
            "archive_bytes": result["archive_bytes"],
            "selected_source_keys": list(source_keys) if source_keys is not None else None,
            "selected_missing_members": result["selected_missing_members"],
            "extracted": result["extracted"],
            "sealed_test_members": result["sealed_test_members"],
            "sealed_test_note": "metadata only; never extracted, decoded, or written to A4",
            "member_type_path_duplicate_issues": result["issues"],
        }
    )
    _write_acquisition(raw, payload)
    return result


def generate_evidence(
    *,
    output_dir: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    subjects_path: str | os.PathLike[str],
    raw_root: str | os.PathLike[str] | None = None,
    table_path: str | os.PathLike[str] | None = None,
    fixture_manifest: str | os.PathLike[str] | None = None,
    actions: Sequence[str] | None = None,
    source_keys: Sequence[str] | None = None,
    limit: int | None = None,
    decoder: Any | None = None,
) -> dict[str, Any]:
    if fixture_manifest is not None:
        fixture_path = Path(fixture_manifest)
        fixture_payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        table_name = fixture_payload.get("table")
        if not isinstance(table_name, str):
            raise KthError("fixture", "fixture manifest requires a table path")
        table = kth_io.parse_sequence_table(
            fixture_path.parent / table_name,
            require_complete=False,
        )
        partition = load_subject_config(subjects_path, table=table)
        catalog, decoder = load_fixture_manifest(
            fixture_path,
            partition,
            table=table,
        )
        if limit is not None and (type(limit) is not int or limit < 0):
            raise KthError("limit", "must be a non-negative integer")
        samples, issues = generate_samples(catalog, decoder, limit=limit)
        report = write_evidence(
            catalog,
            samples,
            issues,
            output_dir=output_dir,
            config_path=config_path,
            fixture_manifest=fixture_path,
            limit=limit,
        )
        return report
    if raw_root is None:
        raise KthError("raw_root", "real KTH generation requires --raw-root")
    raw = Path(raw_root)
    table_file = Path(table_path) if table_path is not None else raw / "00sequences.txt"
    table = kth_io.parse_sequence_table(table_file, require_complete=True)
    partition = load_subject_config(subjects_path, table=table)
    catalog = build_real_catalog(
        raw,
        table,
        partition,
        actions=actions,
        source_keys=source_keys,
    )
    if decoder is None:
        decoder = kth_io.ImageioFfmpegDecoder()
    if limit is not None and (type(limit) is not int or limit < 0):
        raise KthError("limit", "must be a non-negative integer")
    samples, issues = generate_samples(catalog, decoder, limit=limit)
    acquisition = load_acquisition(raw)
    report = write_evidence(
        catalog,
        samples,
        issues,
        output_dir=output_dir,
        config_path=config_path,
        limit=limit,
        acquisition=acquisition,
    )
    return report


def _action_list(values: Sequence[str] | None) -> list[str] | None:
    if not values:
        return None
    result: list[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                result.append(item)
    return result or None


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m temporal_review.kth",
        description="KTH v1 explicit data access and engineering samples",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    fetch_table_parser = subparsers.add_parser("fetch-table")
    fetch_table_parser.add_argument("--raw-root", required=True)
    fetch_table_parser.add_argument("--ca-bundle")
    fetch_action_parser = subparsers.add_parser("fetch-action")
    fetch_action_parser.add_argument("--raw-root", required=True)
    fetch_action_parser.add_argument("--action", required=True)
    fetch_action_parser.add_argument("--ca-bundle")
    extract_parser = subparsers.add_parser("extract-action")
    extract_parser.add_argument("--raw-root", required=True)
    extract_parser.add_argument("--action", required=True)
    extract_parser.add_argument("--subjects", required=True)
    extract_parser.add_argument("--table")
    extract_parser.add_argument("--source-key", action="append")
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--raw-root")
    generate_parser.add_argument("--output", required=True)
    generate_parser.add_argument("--config", required=True)
    generate_parser.add_argument("--subjects", required=True)
    generate_parser.add_argument("--table")
    generate_parser.add_argument("--fixture-manifest")
    generate_parser.add_argument("--action", action="append")
    generate_parser.add_argument("--source-key", action="append")
    generate_parser.add_argument("--limit", type=int)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--raw-root", required=True)
    verify_parser.add_argument("--output", required=True)
    verify_parser.add_argument("--config", required=True)
    verify_parser.add_argument("--subjects", required=True)
    verify_parser.add_argument("--table")
    verify_parser.add_argument("--fixture-manifest")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-table":
            result = fetch_table(args.raw_root, ca_bundle=args.ca_bundle)
            print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        elif args.command == "fetch-action":
            result = fetch_action(args.raw_root, args.action, ca_bundle=args.ca_bundle)
            print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        elif args.command == "extract-action":
            result = extract_action(
                args.raw_root,
                args.action,
                args.subjects,
                table_path=args.table,
                source_keys=args.source_key,
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "archive_bytes": result["archive_bytes"],
                        "archive_sha256": result["archive_sha256"],
                        "extracted": [
                            item
                            for item in result["extracted"]
                            if item.get("extracted") or item.get("reused")
                        ],
                        "sealed_test_member_count": len(result["sealed_test_members"]),
                    },
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
        elif args.command == "generate":
            report = generate_evidence(
                output_dir=args.output,
                config_path=args.config,
                subjects_path=args.subjects,
                raw_root=args.raw_root,
                table_path=args.table,
                fixture_manifest=args.fixture_manifest,
                actions=_action_list(args.action),
                source_keys=args.source_key,
                limit=args.limit,
            )
            print(
                json.dumps(
                    {
                        "ok": True,
                        "output": args.output,
                        "source_kind": report["source_kind"],
                        "coverage": report.get("coverage"),
                        "per_split": report["per_split"],
                        "intersections": report["intersections"],
                    },
                    indent=2,
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
        elif args.command == "verify":
            result = verify_evidence(
                raw_root=args.raw_root,
                output_dir=args.output,
                config_path=args.config,
                subjects_path=args.subjects,
                table_path=args.table,
                fixture_manifest=args.fixture_manifest,
            )
            print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
            if not result["success"]:
                return 2
        else:
            parser.error("unknown command")
    except (KthError, KthIOError, RecordError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
