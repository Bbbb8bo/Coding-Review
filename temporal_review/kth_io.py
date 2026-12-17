"""KTH I/O, official-table, explicit-fetch, archive, and decoder isolation.

All real-video and network operations are explicit.  The optional imageio-ffmpeg
package is imported only inside the real decoder.  The rest of this module and
the upstream B3-v3 tests work without it.
"""

from __future__ import annotations

import hashlib
import os
import re
import ssl
import tempfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from collections.abc import Mapping as MappingABC
from collections.abc import Sequence as SequenceABC

OFFICIAL_PAGE = "https://www.csc.kth.se/cvap/actions/"
OFFICIAL_TABLE_URL = "https://www.csc.kth.se/cvap/actions/00sequences.txt"
OFFICIAL_ARCHIVE_BASE = "https://www.csc.kth.se/cvap/actions/"
KTH_ACTIONS = (
    "walking",
    "jogging",
    "running",
    "boxing",
    "handwaving",
    "handclapping",
)
KTH_SCENARIOS = ("d1", "d2", "d3", "d4")
KTH_ARCHIVES = {
    "walking": "walking.zip",
    "jogging": "jogging.zip",
    "running": "running.zip",
    "boxing": "boxing.zip",
    "handwaving": "handwaving.zip",
    "handclapping": "handclapping.zip",
}
KTH_LICENSE = (
    "The KTH action database is publicly available for non-commercial use. "
    "The official page requires citation of Schuldt, Laptev and Caputo, "
    "Proc. ICPR 2004."
)
KTH_CITATION = (
    "Christian Schuldt, Ivan Laptev and Barbara Caputo, Recognizing Human "
    "Actions: A Local SVM Approach, Proc. ICPR 2004, Cambridge, UK."
)
OFFICIAL_SPLIT_PEOPLE = {
    "train": ("11", "12", "13", "14", "15", "16", "17", "18"),
    "dev": ("19", "20", "21", "23", "24", "25", "01", "04"),
    "test": ("22", "02", "03", "05", "06", "07", "08", "09", "10"),
}
OFFICIAL_PERSON_TO_SPLIT = {
    person: split
    for split, people in OFFICIAL_SPLIT_PEOPLE.items()
    for person in people
}
DECODER_PACKAGE_VERSION = "0.8.2"
SOURCE_WIDTH = 160
SOURCE_HEIGHT = 120
SOURCE_FPS = 25.0
ACTION_ARCHIVE_CONTENT_LENGTHS = {
    "walking": 242 * 1024 * 1024,
    "jogging": 168 * 1024 * 1024,
    "running": 149 * 1024 * 1024,
    "boxing": 194 * 1024 * 1024,
    "handwaving": 218 * 1024 * 1024,
    "handclapping": 176 * 1024 * 1024,
}
_TABLE_ROW_RE = re.compile(
    r"^(person(?P<person>\d{2})_(?P<action>[a-z]+)_d(?P<scenario>[1-4]))\s+"
    r"(?:frames\s+(?P<segments>.+)|\*missing\*)\s*$"
)
_MEMBER_RE = re.compile(
    r"(?:^|/)?person(?P<person>\d{2})_(?P<action>[a-z]+)_d(?P<scenario>[1-4])"
    r"_uncomp\.avi$"
)


class KthIOError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and re.fullmatch(r"[0-9a-f]{64}", value) is not None
    )


def validate_official_table_header(
    table: "KthSequenceTable",
) -> Mapping[str, tuple[str, ...]]:
    """Require the complete official 8/8/9 subject header, independent of callers."""

    header = table.header_splits
    if not isinstance(header, MappingABC):
        raise KthIOError("table", "sequence table has no subject header")
    if set(header) != set(OFFICIAL_SPLIT_PEOPLE):
        raise KthIOError(
            "table",
            "official subject header must contain exactly train/dev/test",
        )
    for split, expected in OFFICIAL_SPLIT_PEOPLE.items():
        actual = header.get(split)
        if not isinstance(actual, (tuple, list)) or tuple(actual) != expected:
            raise KthIOError(
                "table",
                f"official {split} subject header differs from the trusted partition",
            )
    return {split: tuple(people) for split, people in OFFICIAL_SPLIT_PEOPLE.items()}


def validate_official_person_mapping(
    person_to_split: Mapping[str, str],
) -> dict[str, str]:
    """Require a complete exact 25-person mapping, not just valid labels/counts."""

    if not isinstance(person_to_split, MappingABC):
        raise KthIOError("people", "person_to_split must be a mapping")
    if len(person_to_split) != len(OFFICIAL_PERSON_TO_SPLIT):
        raise KthIOError(
            "people",
            "person_to_split must contain exactly the 25 official people",
        )
    if set(person_to_split) != set(OFFICIAL_PERSON_TO_SPLIT):
        missing = sorted(set(OFFICIAL_PERSON_TO_SPLIT) - set(person_to_split))
        extra = sorted(set(person_to_split) - set(OFFICIAL_PERSON_TO_SPLIT))
        raise KthIOError(
            "people",
            f"person_to_split differs from official people; missing={missing}, extra={extra}",
        )
    for person, expected_split in OFFICIAL_PERSON_TO_SPLIT.items():
        actual_split = person_to_split.get(person)
        if actual_split != expected_split:
            raise KthIOError(
                "people",
                f"person{person} is {actual_split!r} in the mapping but "
                f"{expected_split!r} in the trusted official partition",
            )
    return dict(OFFICIAL_PERSON_TO_SPLIT)


def normalize_source_keys(
    source_keys: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if source_keys is None:
        return None
    if isinstance(source_keys, (str, bytes, bytearray)) or not isinstance(
        source_keys, SequenceABC
    ):
        raise KthIOError("source_keys", "source_keys must be a list or tuple of strings")
    normalized: list[str] = []
    for key in source_keys:
        if not isinstance(key, str) or not key:
            raise KthIOError("source_keys", "every source key must be a non-empty string")
        normalized.append(key)
    if not normalized:
        raise KthIOError("source_keys", "explicit source_keys selection must not be empty")
    if len(set(normalized)) != len(normalized):
        raise KthIOError("source_keys", "source_keys must not contain duplicates")
    return tuple(normalized)


def normalize_action_selection(
    actions: Sequence[str] | None,
) -> tuple[str, ...]:
    if actions is None:
        return tuple(KTH_ACTIONS)
    if isinstance(actions, (str, bytes, bytearray)) or not isinstance(
        actions, SequenceABC
    ):
        raise KthIOError("action", "actions must be a list or tuple of action names")
    normalized: list[str] = []
    for action in actions:
        if not isinstance(action, str) or action not in KTH_ACTIONS:
            raise KthIOError("action", f"unknown KTH action {action!r}")
        normalized.append(action)
    if not normalized:
        raise KthIOError("action", "action selection must not be empty")
    if len(set(normalized)) != len(normalized):
        raise KthIOError("action", "action selection must not contain duplicates")
    return tuple(normalized)


def _parse_header_splits(lines: Sequence[str]) -> dict[str, tuple[str, ...]]:
    labels = {"Training:": "train", "Validation:": "dev", "Test:": "test"}
    result: dict[str, tuple[str, ...]] = {}
    for line in lines:
        text = line.strip()
        for prefix, name in labels.items():
            if text.startswith(prefix):
                tail = text[len(prefix) :].replace("person", "")
                people = tuple(re.findall(r"\b(\d{2})\b", tail))
                if people:
                    result[name] = people
    return result


def parse_sequence_table(
    path: str | os.PathLike[str],
    *,
    require_complete: bool = True,
) -> "KthSequenceTable":
    """Parse the official 00sequences.txt 1-based closed frame table."""

    source = Path(path)
    raw_bytes = source.read_bytes()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise KthIOError("table", "sequence table is not UTF-8") from None
    header_lines = [
        line for line in text.splitlines() if line.strip().startswith(("Training:", "Validation:", "Test:"))
    ]
    header_splits = _parse_header_splits(header_lines)
    files: dict[str, KthFileAnnotation] = {}
    issues: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("Training:", "Validation:", "Test:")):
            continue
        match = _TABLE_ROW_RE.match(line)
        if match is None:
            if stripped.startswith("person"):
                raise KthIOError(
                    "table",
                    f"malformed sequence row at line {line_number}: {line!r}",
                )
            continue
        person = match.group("person")
        action = match.group("action")
        scenario = "d" + match.group("scenario")
        key = f"person{person}_{action}_{scenario}"
        if action not in KTH_ACTIONS or scenario not in KTH_SCENARIOS:
            raise KthIOError("table", f"unknown action/scenario in {key}")
        if key in files:
            raise KthIOError("table", f"duplicate sequence row {key}")
        segment_text = match.group("segments")
        segments: list[KthSegment] = []
        missing_media = segment_text is None
        if segment_text is not None:
            for segment_index, raw_segment in enumerate(segment_text.split(",")):
                raw_segment = raw_segment.strip()
                parsed = re.match(r"^(\d+)-(\d+)$", raw_segment)
                if parsed is None:
                    raise KthIOError(
                        "table",
                        f"invalid segment {raw_segment!r} in {key}",
                    )
                start_1 = int(parsed.group(1))
                end_1 = int(parsed.group(2))
                reversed_segment = start_1 > end_1
                if start_1 < 1:
                    raise KthIOError("table", f"segment start must be >=1 in {key}")
                segment = KthSegment(
                    person=person,
                    action=action,
                    scenario=scenario,
                    source_key=key,
                    segment_index=segment_index,
                    start_1=start_1,
                    end_1=end_1,
                    start_0=start_1 - 1,
                    end_0_exclusive=end_1,
                    raw=raw_segment,
                    reversed=reversed_segment,
                )
                segments.append(segment)
                if reversed_segment:
                    issues.append(
                        {
                            "kind": "reversed_segment",
                            "source_key": key,
                            "segment_index": segment_index,
                            "start_1": start_1,
                            "end_1": end_1,
                        }
                    )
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
                            "previous_end_1": previous.end_1,
                            "start_1": current.start_1,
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
        if missing_media:
            issues.append({"kind": "missing_media", "source_key": key})
        files[key] = KthFileAnnotation(
            source_key=key,
            person=person,
            action=action,
            scenario=scenario,
            video_filename=key + "_uncomp.avi",
            segments=tuple(segments),
            missing_media=missing_media,
            line_number=line_number,
        )
    if require_complete:
        expected = {
            (person, action, scenario)
            for person in [f"{index:02d}" for index in range(1, 26)]
            for action in KTH_ACTIONS
            for scenario in KTH_SCENARIOS
        }
        actual = {
            (annotation.person, annotation.action, annotation.scenario)
            for annotation in files.values()
        }
        missing = sorted(expected - actual)
        if missing:
            raise KthIOError(
                "table",
                f"missing {len(missing)} official person/action/scenario rows; "
                f"first={missing[:5]}",
            )
        if len(files) != 600:
            raise KthIOError("table", f"expected 600 rows, found {len(files)}")
        segment_count = sum(len(item.segments) for item in files.values())
        if segment_count != 2391:
            raise KthIOError(
                "table",
                f"expected 2391 official segments, found {segment_count}",
            )
        if set(header_splits) != set(OFFICIAL_SPLIT_PEOPLE):
            raise KthIOError(
                "table",
                "official subject header must contain exactly train/dev/test",
            )
        for split, expected in OFFICIAL_SPLIT_PEOPLE.items():
            if tuple(header_splits.get(split, ())) != expected:
                raise KthIOError(
                    "table",
                    f"official {split} subject header differs from the trusted partition",
                )
    return KthSequenceTable(
        source_path=source,
        sha256=sha256_bytes(raw_bytes),
        files=files,
        header_splits=header_splits,
        row_count=len(files),
        segment_count=sum(len(item.segments) for item in files.values()),
        missing_media_count=sum(1 for item in files.values() if item.missing_media),
        missing_row_count=600 - len(files) if require_complete else 0,
        issues=tuple(issues),
    )


@dataclass(frozen=True)
class KthSegment:
    person: str
    action: str
    scenario: str
    source_key: str
    segment_index: int
    start_1: int
    end_1: int
    start_0: int
    end_0_exclusive: int
    raw: str
    reversed: bool = False


@dataclass(frozen=True)
class KthFileAnnotation:
    source_key: str
    person: str
    action: str
    scenario: str
    video_filename: str
    segments: tuple[KthSegment, ...]
    missing_media: bool
    line_number: int


@dataclass(frozen=True)
class KthSequenceTable:
    source_path: Path
    sha256: str
    files: Mapping[str, KthFileAnnotation]
    header_splits: Mapping[str, tuple[str, ...]]
    row_count: int
    segment_count: int
    missing_media_count: int
    missing_row_count: int
    issues: tuple[Mapping[str, Any], ...]

    def issue_report(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        for issue in self.issues:
            kind = str(issue.get("kind"))
            by_kind[kind] = by_kind.get(kind, 0) + 1
        return {
            "source_file_sha256": self.sha256,
            "row_count": self.row_count,
            "segment_count": self.segment_count,
            "missing_media_count": self.missing_media_count,
            "missing_row_count": self.missing_row_count,
            "issue_counts": by_kind,
            "issues": list(self.issues),
            "header_splits": {
                split: list(people) for split, people in self.header_splits.items()
            },
        }


def read_official_table_for_splits(
    table: KthSequenceTable,
    *,
    split_people: Mapping[str, Iterable[str]],
) -> Mapping[str, Any]:
    """Validate the table header against an explicit people partition."""

    validate_official_table_header(table)
    expected = {
        name.upper()
        for name in ("train", "dev", "test")
    }
    header = {name.upper() for name in table.header_splits}
    if header != expected:
        raise KthIOError("table", "official subject header must contain train/dev/test")
    for name, people in split_people.items():
        if tuple(table.header_splits.get(name, ())) != tuple(people):
            raise KthIOError(
                "table",
                f"official {name} subject header differs from the configured partition",
            )
    return {name: tuple(people) for name, people in table.header_splits.items()}


# ---------------------------------------------------------------------------
# Explicit fetch and archive access
# ---------------------------------------------------------------------------


def _make_ssl_context(ca_bundle: str | os.PathLike[str] | None) -> ssl.SSLContext:
    if ca_bundle is None:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=str(Path(ca_bundle)))


def fetch_https(
    url: str,
    destination: str | os.PathLike[str],
    *,
    ca_bundle: str | os.PathLike[str] | None = None,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Explicit HTTPS fetch with no overwrite and full-length verification."""

    if not url.lower().startswith("https://"):
        raise KthIOError("url", "only HTTPS official URLs are accepted")
    path = Path(destination)
    if path.exists():
        size = path.stat().st_size
        sha256 = sha256_file(path)
        if expected_bytes is not None and size != expected_bytes:
            raise KthIOError(
                "bytes",
                f"{path} has {size} bytes, expected {expected_bytes}; refusing overwrite",
            )
        if expected_sha256 is not None and sha256 != expected_sha256:
            raise KthIOError(
                "sha256",
                f"{path} SHA-256 differs from the supplied expected digest",
            )
        return {
            "path": str(path),
            "url": url,
            "reused": True,
            "bytes": size,
            "sha256": sha256,
            "downloaded_utc": None,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    if temporary.exists():
        raise KthIOError(
            "resume",
            f"refusing to reuse an untrusted partial file {temporary}",
        )
    context = _make_ssl_context(ca_bundle)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "B4-v1-KTH/1.0"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        status = getattr(response, "status", None)
        if status != 200:
            raise KthIOError(
                "response",
                f"explicit fetch requires complete HTTP 200, got {status!r}",
            )
        content_length = response.headers.get("Content-Length")
        if content_length is None:
            raise KthIOError("headers", "response has no trusted Content-Length")
        content_length = int(content_length)
        if expected_bytes is not None and content_length != expected_bytes:
            raise KthIOError(
                "remote_bytes",
                f"remote length {content_length} differs from expected {expected_bytes}",
            )
        received = 0
        with temporary.open("wb") as handle:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                handle.write(block)
                received += len(block)
    if received != content_length:
        raise KthIOError(
            "download",
            f"received {received} bytes, remote Content-Length is {content_length}",
        )
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with temporary.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            md5.update(block)
            sha.update(block)
    sha256 = sha.hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise KthIOError("sha256", "download SHA-256 does not match the supplied digest")
    if path.exists():
        raise KthIOError("path", "destination appeared during download; refusing overwrite")
    os.replace(temporary, path)
    return {
        "path": str(path),
        "url": url,
        "reused": False,
        "bytes": path.stat().st_size,
        "sha256": sha256,
        "download_seconds": time.monotonic() - started,
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def validate_archive_members(
    archive_path: str | os.PathLike[str],
) -> tuple[list[zipfile.ZipInfo], list[dict[str, Any]]]:
    """Validate central-directory member type, path, and duplicate names."""

    path = Path(archive_path)
    members: list[zipfile.ZipInfo] = []
    issues: list[dict[str, Any]] = []
    seen: set[str] = set()
    seen_folded: set[str] = set()
    try:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = info.filename
                if info.is_dir():
                    continue
                normalized = name.replace("\\", "/")
                if normalized.startswith("/") or ".." in normalized.split("/"):
                    raise KthIOError("archive", f"unsafe member path {name!r}")
                if re.match(r"^[A-Za-z]:", normalized):
                    raise KthIOError("archive", f"absolute drive path in member {name!r}")
                unix_mode = (info.external_attr >> 16) & 0o170000
                if info.create_system == 3 and unix_mode not in (0, 0o100000):
                    raise KthIOError("archive", f"member {name!r} is not a regular file")
                if info.flag_bits & 0x1:
                    raise KthIOError("archive", f"member {name!r} is encrypted")
                if name in seen:
                    raise KthIOError("archive", f"duplicate member {name!r}")
                if normalized.casefold() in seen_folded:
                    raise KthIOError(
                        "archive",
                        f"duplicate case-folded member {name!r}",
                    )
                seen.add(name)
                seen_folded.add(normalized.casefold())
                if _MEMBER_RE.search(normalized) is None:
                    issues.append({"kind": "unknown_member", "name": name})
                    continue
                members.append(info)
    except (OSError, zipfile.BadZipFile) as error:
        raise KthIOError("archive", f"cannot read archive {path}: {error}") from None
    return members, issues


def parse_member_name(name: str) -> tuple[str, str, str]:
    normalized = name.replace("\\", "/")
    match = _MEMBER_RE.search(normalized)
    if match is None:
        raise KthIOError("archive", f"not a KTH AVI member name: {name!r}")
    return (
        match.group("person"),
        match.group("action"),
        "d" + match.group("scenario"),
    )


@dataclass(frozen=True)
class ExtractedMember:
    source_key: str
    filename: str
    member_name: str
    bytes: int
    sha256: str
    split: str | None
    extracted: bool
    reused: bool = False


def extract_action_archive(
    archive_path: str | os.PathLike[str],
    video_dir: str | os.PathLike[str],
    table: KthSequenceTable,
    *,
    person_to_split: Mapping[str, str],
    actions: Sequence[str] | None = None,
    source_keys: Sequence[str] | None = None,
    archive_sha256: str | None = None,
    archive_bytes: int | None = None,
) -> dict[str, Any]:
    """Validate archive metadata and extract only selected train/dev AVI members.

    ``archive_sha256``/``archive_bytes`` may be supplied from the explicit
    acquisition record.  This function deliberately does not hash the whole
    archive by default: a real KTH archive also contains sealed test members,
    and their compressed bytes must not be read merely to obtain a digest.
    """

    # Trusted ownership is enforced before opening the archive's central directory
    # or any member.  A valid count alone is not sufficient.
    trusted_mapping = validate_official_person_mapping(person_to_split)
    validate_official_table_header(table)
    if archive_sha256 is not None and not _is_sha256_hex(archive_sha256):
        raise KthIOError("archive_sha256", "archive SHA-256 must be 64 lowercase hex characters")
    if archive_bytes is not None and (type(archive_bytes) is not int or archive_bytes <= 0):
        raise KthIOError("archive_bytes", "archive length must be a positive integer")
    allowed_actions = set(normalize_action_selection(actions))
    normalized_source_keys = normalize_source_keys(source_keys)
    selected_keys = set(normalized_source_keys) if normalized_source_keys is not None else None
    if normalized_source_keys is not None:
        for key in normalized_source_keys:
            annotation = table.files.get(key)
            if annotation is None:
                raise KthIOError(
                    "source_keys",
                    f"selected source key {key!r} is not in the official sequence table",
                )
            if annotation.action not in allowed_actions:
                raise KthIOError(
                    "source_keys",
                    f"selected source key {key!r} conflicts with the selected actions",
                )
            if annotation.person not in trusted_mapping:
                raise KthIOError("people", f"selected source key has unknown person {annotation.person}")
    members, issues = validate_archive_members(archive_path)
    destination_dir = Path(video_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    by_key: dict[str, zipfile.ZipInfo] = {}
    for info in members:
        person, action, scenario = parse_member_name(info.filename)
        key = f"person{person}_{action}_{scenario}"
        if person not in trusted_mapping:
            raise KthIOError("people", f"archive member has unknown person {person}")
        if key in by_key:
            raise KthIOError("archive", f"duplicate KTH source member for {key}")
        annotation = table.files.get(key)
        if annotation is None:
            raise KthIOError("archive", f"member {key} is not in the sequence table")
        if (
            annotation.person != person
            or annotation.action != action
            or annotation.scenario != scenario
        ):
            raise KthIOError("archive", f"member metadata mismatch for {key}")
        by_key[key] = info
    selected_missing = (
        sorted(selected_keys - set(by_key)) if selected_keys is not None else []
    )
    if selected_missing:
        raise KthIOError(
            "source_keys",
            f"selected source keys are absent from the archive: {selected_missing}",
        )
    extracted: list[ExtractedMember] = []
    with zipfile.ZipFile(archive_path) as archive:
        for key, info in sorted(by_key.items()):
            person, action, scenario = parse_member_name(info.filename)
            split = trusted_mapping.get(person)
            if split == "test":
                # Sealed test: record metadata only; never open or extract this member.
                extracted.append(
                    ExtractedMember(
                        source_key=key,
                        filename=key + "_uncomp.avi",
                        member_name=info.filename,
                        bytes=0,
                        sha256="",
                        split="test",
                        extracted=False,
                    )
                )
                continue
            if split not in ("train", "dev"):
                raise KthIOError("people", f"member {key} has no official split")
            if action not in allowed_actions:
                continue
            if selected_keys is not None and key not in selected_keys:
                continue
            annotation = table.files[key]
            if annotation.missing_media:
                continue
            destination = destination_dir / (key + "_uncomp.avi")
            if destination.exists():
                existing_sha = hashlib.sha256()
                with destination.open("rb") as existing:
                    while True:
                        block = existing.read(1024 * 1024)
                        if not block:
                            break
                        existing_sha.update(block)
                member_sha = hashlib.sha256()
                member_size = 0
                with archive.open(info, "r") as source:
                    while True:
                        block = source.read(1024 * 1024)
                        if not block:
                            break
                        member_sha.update(block)
                        member_size += len(block)
                if (
                    member_size == destination.stat().st_size
                    and member_sha.hexdigest() == existing_sha.hexdigest()
                ):
                    extracted.append(
                        ExtractedMember(
                            source_key=key,
                            filename=destination.name,
                            member_name=info.filename,
                            bytes=member_size,
                            sha256=member_sha.hexdigest(),
                            split=split,
                            extracted=False,
                            reused=True,
                        )
                    )
                    continue
                raise KthIOError(
                    "path",
                    f"refusing to overwrite existing extracted video {destination}",
                )
            temporary = destination.with_name(destination.name + ".part")
            sha = hashlib.sha256()
            size = 0
            with archive.open(info, "r") as source, temporary.open("xb") as target:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    target.write(block)
                    sha.update(block)
                    size += len(block)
            if size == 0:
                temporary.unlink()
                raise KthIOError("archive", f"empty member for {key}")
            os.replace(temporary, destination)
            extracted.append(
                ExtractedMember(
                    source_key=key,
                    filename=destination.name,
                    member_name=info.filename,
                    bytes=size,
                    sha256=sha.hexdigest(),
                    split=split,
                    extracted=True,
                )
            )
    return {
        "archive": str(archive_path),
        "archive_sha256": archive_sha256,
        "archive_bytes": (
            Path(archive_path).stat().st_size if archive_bytes is None else archive_bytes
        ),
        "member_count": len(by_key) + len(issues),
        "selected_missing_members": selected_missing,
        "issues": issues,
        "extracted": [
            {
                "source_key": item.source_key,
                "filename": item.filename,
                "member_name": item.member_name,
                "bytes": item.bytes,
                "sha256": item.sha256,
                "split": item.split,
                "extracted": item.extracted,
                "reused": item.reused,
            }
            for item in extracted
        ],
        "sealed_test_members": [
            {
                "source_key": item.source_key,
                "filename": item.filename,
                "member_name": item.member_name,
                "split": "test",
                "extracted": False,
                "reused": False,
            }
            for item in extracted
            if item.split == "test"
        ],
    }


# ---------------------------------------------------------------------------
# Decoder isolation and fixture decoder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KthVideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int
    decoder: str
    decoder_version: str


class ImageioFfmpegDecoder:
    """Optional real KTH AVI decoder using an isolated pinned imageio-ffmpeg."""

    name = "imageio-ffmpeg"
    version = "imageio-ffmpeg==" + DECODER_PACKAGE_VERSION

    @staticmethod
    def _module():
        try:
            import imageio_ffmpeg  # type: ignore
        except ImportError as error:
            raise KthIOError(
                "decoder",
                "real KTH decoding requires the optional isolated dependency "
                "imageio-ffmpeg==0.8.2",
            ) from None
        if getattr(imageio_ffmpeg, "__version__", None) != DECODER_PACKAGE_VERSION:
            raise KthIOError(
                "decoder",
                "imageio-ffmpeg version differs from the pinned "
                f"{DECODER_PACKAGE_VERSION}",
            )
        return imageio_ffmpeg

    def decode(self, path: str | os.PathLike[str]) -> tuple[KthVideoInfo, tuple[bytes, ...]]:
        imageio_ffmpeg = self._module()
        generator = imageio_ffmpeg.read_frames(
            str(path),
            pix_fmt="gray",
            bits_per_pixel=8,
        )
        meta = next(generator)
        fps = float(meta["fps"])
        width, height = (int(value) for value in meta["size"])
        frames: list[bytes] = []
        for frame in generator:
            if len(frame) != width * height:
                raise KthIOError("frame", "decoded frame length does not match metadata")
            frames.append(bytes(frame))
        ffmpeg_version = str(meta.get("ffmpeg_version", "unknown"))
        info = KthVideoInfo(
            fps=fps,
            width=width,
            height=height,
            frame_count=len(frames),
            decoder=self.name,
            decoder_version=f"{self.version}; ffmpeg {ffmpeg_version}",
        )
        return info, tuple(frames)


@dataclass(frozen=True)
class SyntheticVideoSpec:
    frame_count: int
    seed: int = 0
    fps: float = SOURCE_FPS
    width: int = SOURCE_WIDTH
    height: int = SOURCE_HEIGHT


class SyntheticFixtureDecoder:
    """Deterministic offline decode fixture; never presents itself as real KTH."""

    name = "synthetic_fixture_decoder"
    version = "synthetic-kth-fixture-v1"

    def __init__(self, specs: Mapping[str, SyntheticVideoSpec]) -> None:
        self.specs = dict(specs)
        self.calls: list[str] = []

    def decode(self, path: str | os.PathLike[str]) -> tuple[KthVideoInfo, tuple[bytes, ...]]:
        key = Path(path).name
        self.calls.append(key)
        spec = self.specs.get(key)
        if spec is None:
            raise KthIOError("decoder", f"no synthetic fixture video for {key}")
        frames = []
        for frame_index in range(spec.frame_count):
            data = bytearray(spec.width * spec.height)
            for y in range(spec.height):
                for x in range(spec.width):
                    data[y * spec.width + x] = (
                        spec.seed
                        + frame_index * 7
                        + y * 3
                        + x * 5
                    ) % 256
            frames.append(bytes(data))
        return (
            KthVideoInfo(
                fps=spec.fps,
                width=spec.width,
                height=spec.height,
                frame_count=spec.frame_count,
                decoder=self.name,
                decoder_version=self.version,
            ),
            tuple(frames),
        )
