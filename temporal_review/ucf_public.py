"""UCF101 train/select input contract for the frozen prediction protocol.

The module deliberately has no default path and no evaluation role. A caller
must pass the already audited metadata manifest and explicitly request cache
construction. Frames are decoded in memory from one pinned RAR member, then
stored only in a newly created train or selection cache directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import ucf_engineering as engineering
from .public_loader import pixel_hash


TRAIN_COUNT = 1390
SELECTION_COUNT = 298
ACTION_COUNT = 101
ROLES = ("train", "selection")
EXPECTED_MANIFEST_SHA256 = "ca281b51ceea2f8b76625c3271fbfd4539e95ef76da62e523305c7f0bc01e4de"


def _need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(value: Any, field: str) -> str:
    _need(isinstance(value, str) and len(value) == 64 and
          all(char in "0123456789abcdef" for char in value), field)
    return value


def load_manifest(path: str | os.PathLike[str], *, expected_sha256: str | None = None) -> dict[str, Any]:
    """Load and strictly validate a train/select-only metadata manifest."""
    source = Path(path)
    _need(source.is_file() and not source.is_symlink(), "manifest path")
    if expected_sha256 is not None:
        _need(expected_sha256 == EXPECTED_MANIFEST_SHA256 and
              sha_file(source) == expected_sha256, "manifest digest")
    payload = json.loads(source.read_bytes())
    _need(isinstance(payload, dict), "manifest object")
    required = {
        "schema", "dataset", "protocol_sha256", "archive_sha256",
        "archive_bytes", "roster_sha256", "coverage_sha256",
        "identity_sha256", "identity_segment_sha256", "actions", "counts",
        "rows",
    }
    _need(set(payload) == required, "manifest fields")
    _need(payload["schema"] == "ucf101_train_select_manifest_v1", "manifest schema")
    _need(payload["dataset"] == "UCF101", "manifest dataset")
    for key in ("protocol_sha256", "archive_sha256", "roster_sha256",
                "coverage_sha256", "identity_sha256"):
        _digest(payload[key], key)
    _need(type(payload["archive_bytes"]) is int and payload["archive_bytes"] > 0,
          "archive bytes")
    _need(isinstance(payload["identity_segment_sha256"], list) and
          len(payload["identity_segment_sha256"]) == 3 and
          all(isinstance(value, str) and len(value) == 64
              for value in payload["identity_segment_sha256"]), "segments")
    actions = payload["actions"]
    _need(isinstance(actions, list) and len(actions) == ACTION_COUNT and
          actions == sorted(actions) and len(set(actions)) == ACTION_COUNT and
          all(isinstance(value, str) and value for value in actions), "actions")
    counts = payload["counts"]
    _need(isinstance(counts, dict) and set(counts) == set(ROLES), "counts")
    for role, maximum in (("train", 14), ("selection", 3)):
        values = counts[role]
        _need(isinstance(values, list) and len(values) == ACTION_COUNT and
              all(type(value) is int and 1 <= value <= maximum for value in values),
              f"{role} counts")
    rows = payload["rows"]
    _need(isinstance(rows, list) and len(rows) == TRAIN_COUNT + SELECTION_COUNT,
          "rows")
    seen = set()
    positions = {role: 0 for role in ROLES}
    action_counts = {role: {action: 0 for action in actions} for role in ROLES}
    for row in rows:
        _need(isinstance(row, dict), "row object")
        expected = {
            "sample_id", "name", "dataset", "action", "group", "role", "unit",
            "position", "member", "fps", "lo", "avi_sha256",
            "clip_sha256_uint8", "history_sha256_uint8", "tail_sha256_uint8",
            "future_sha256_uint8",
        }
        _need(set(row) == expected, "row fields")
        name = row["name"]
        _need(name == row["sample_id"] and isinstance(name, str) and name not in seen,
              "sample identity")
        seen.add(name)
        role = row["role"]
        _need(role in ROLES and row["dataset"] == "UCF101" and
              row["unit"] == row["action"] and row["action"] in actions,
              "row scope")
        _need(row["fps"] in ("25/1", "30000/1001") and
              type(row["lo"]) is int and 0 <= row["lo"] <= 2000,
              "row timeline")
        _need(type(row["group"]) is int and 1 <= row["group"] <= 25 and
              type(row["position"]) is int and row["position"] == positions[role],
              "row position")
        positions[role] += 1
        action_counts[role][row["action"]] += 1
        member = row["member"]
        _need(isinstance(member, dict) and set(member) == {
            "offset", "header_size", "packed", "unpacked", "method", "crc"
        }, "member")
        _need(all(type(member[key]) is int for key in
                  ("offset", "header_size", "packed", "unpacked", "method")),
              "member integers")
        _digest(row["avi_sha256"], "avi digest")
        _need(re.fullmatch(r"[0-9a-f]{8}", member["crc"]) is not None,
              "member crc")
        for key in ("clip_sha256_uint8", "history_sha256_uint8",
                    "tail_sha256_uint8", "future_sha256_uint8"):
            _digest(row[key], key)
    _need(positions == {"train": TRAIN_COUNT, "selection": SELECTION_COUNT},
          "role counts")
    for role in ROLES:
        _need(action_counts[role] == dict(zip(actions, counts[role])),
              f"{role} action counts")
    return payload


def _member(row: dict[str, Any]) -> engineering.Member:
    member = row["member"]
    return engineering.Member(
        row["name"], member["offset"], member["header_size"], member["packed"],
        member["unpacked"], member["crc"], member["method"],
    )


def _decode_one(stream, archive_size: int, row: dict[str, Any], library: str | os.PathLike[str],
                ffmpeg: str | os.PathLike[str], deadline: float) -> np.ndarray:
    item = _member(row)
    avi = engineering.extract(stream, item, frozenset({item}), archive_size,
                              library, deadline)
    try:
        history, future, seal = engineering.process(avi, ffmpeg, deadline)
    finally:
        del avi
    expected = {
        "avi_sha": row["avi_sha256"],
        "clip_sha": row["clip_sha256_uint8"],
        "hist_sha": row["history_sha256_uint8"],
        "tail_sha": row["tail_sha256_uint8"],
        "future_sha": row["future_sha256_uint8"],
    }
    for key, value in expected.items():
        _need(seal[key] == value, f"{row['name']} {key}")
    clip = np.concatenate((history, future), axis=0)
    _need(clip.shape == (20, 1, 64, 64) and clip.dtype == np.uint8,
          "decoded clip")
    return np.ascontiguousarray(clip, dtype=np.float32) / np.float32(255)


def cache_role(manifest: dict[str, Any], archive: str | os.PathLike[str], role: str,
               destination: str | os.PathLike[str], library: str | os.PathLike[str],
               ffmpeg: str | os.PathLike[str], *, limit_seconds: float = 3600) -> Path:
    """Decode one role into a new cache, never touching selection or evaluation data."""
    _need(role in ROLES, "role")
    source_input = Path(archive)
    _need(source_input.is_file() and not source_input.is_symlink(), "archive path")
    source = source_input.resolve(strict=True)
    _need(source.is_file() and not source.is_symlink() and
          source.stat().st_size == manifest["archive_bytes"],
          "archive identity")
    _need(sha_file(source) == manifest["archive_sha256"], "archive digest")
    out = Path(destination).resolve()
    _need(not out.exists(), "cache already exists")
    rows = [row for row in manifest["rows"] if row["role"] == role]
    expected = TRAIN_COUNT if role == "train" else SELECTION_COUNT
    _need(len(rows) == expected, "cache row count")
    out.mkdir(parents=True)
    begin = time.monotonic()
    frames: list[np.ndarray] = []
    cached_rows: list[dict[str, Any]] = []
    try:
        with source.open("rb", buffering=0) as stream:
            stat = os.fstat(stream.fileno())
            before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                      stat.st_ctime_ns)
            for position, row in enumerate(rows):
                _need(row["position"] == position, "cache order")
                _need(time.monotonic() < begin + limit_seconds, "cache deadline")
                frame = _decode_one(stream, source.stat().st_size, row, library, ffmpeg,
                                    begin + limit_seconds)
                cached = dict(row)
                cached["source_sha256"] = pixel_hash(frame)
                cached["protected_tail_sha256"] = pixel_hash(frame[8:10])
                cached["target_sha256"] = pixel_hash(frame[10:])
                frames.append(frame)
                cached_rows.append(cached)
            stat = os.fstat(stream.fileno())
            after = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                     stat.st_ctime_ns)
        source_stat = source.stat()
        _need(before == after == (source_stat.st_dev, source_stat.st_ino,
                                  source_stat.st_size, source_stat.st_mtime_ns,
                                  source_stat.st_ctime_ns),
              "archive mutated")
        array = np.stack(frames, axis=0).astype(np.float32, copy=False)
        with (out / "frames.npy").open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        with (out / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in cached_rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":")) + "\n")
        meta = {
            "schema": "ucf101_train_select_cache_v1", "role": role,
            "rows": len(cached_rows), "shape": list(array.shape),
            "dtype": "float32", "manifest": _sha_bytes(canonical(manifest)),
            "frames_sha256": sha_file(out / "frames.npy"),
            "rows_sha256": sha_file(out / "rows.jsonl"),
            "elapsed_s": time.monotonic() - begin,
        }
        (out / "metadata.json").write_bytes(canonical(meta) + b"\n")
        return out
    except BaseException:
        # Keep the partial directory and its original error for audit. A caller
        # must remove it explicitly before requesting another authorized pass.
        raise


def load_cache(path: str | os.PathLike[str], manifest: dict[str, Any], role: str):
    """Load a completed cache and verify every row/pixel binding."""
    root_input = Path(path)
    _need(root_input.is_dir() and not root_input.is_symlink(), "cache path")
    root = root_input.resolve(strict=True)
    def cache_file(name: str) -> Path:
        candidate = root / name
        _need(candidate.is_file() and not candidate.is_symlink() and
              candidate.resolve().parent == root, f"cache file {name}")
        return candidate
    _need(role in ROLES, "cache role")
    metadata = json.loads(cache_file("metadata.json").read_bytes())
    _need(set(metadata) == {"schema", "role", "rows", "shape", "dtype", "manifest",
                            "frames_sha256", "rows_sha256", "elapsed_s"} and
          metadata["schema"] == "ucf101_train_select_cache_v1" and
          metadata["role"] == role and metadata["manifest"] ==
          _sha_bytes(canonical(manifest)), "cache metadata")
    rows_path = cache_file("rows.jsonl")
    frames_path = cache_file("frames.npy")
    rows = [json.loads(line) for line in rows_path.read_bytes().splitlines()]
    array = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    expected = TRAIN_COUNT if role == "train" else SELECTION_COUNT
    _need(metadata["rows"] == expected and metadata["shape"] == [expected, 20, 1, 64, 64]
          and metadata["dtype"] == "float32" and
          array.shape == (expected, 20, 1, 64, 64) and array.dtype == np.dtype("float32"),
          "cache layout")
    _need(len(rows) == expected and metadata["frames_sha256"] == sha_file(frames_path)
          and metadata["rows_sha256"] == sha_file(rows_path),
          "cache files")
    manifest_rows = [row for row in manifest["rows"] if row["role"] == role]
    _need(len(manifest_rows) == expected, "manifest role rows")
    base_fields = set(manifest_rows[0])
    try:
        for position, row in enumerate(rows):
            expected_row = manifest_rows[position]
            _need(set(row) == base_fields | {"source_sha256", "protected_tail_sha256",
                                             "target_sha256"} and
                  all(row[key] == expected_row[key] for key in base_fields) and
                  row["position"] == position and row["role"] == role and
                  row["dataset"] == "UCF101" and
                  all(isinstance(row[key], str) and len(row[key]) == 64 for key in
                      ("source_sha256", "protected_tail_sha256", "target_sha256")) and
                  pixel_hash(np.asarray(array[position])) == row["source_sha256"] and
                  pixel_hash(np.asarray(array[position, 8:10])) == row["protected_tail_sha256"] and
                  pixel_hash(np.asarray(array[position, 10:])) == row["target_sha256"] and
                  _uint8_hash(np.asarray(array[position])) == expected_row["clip_sha256_uint8"] and
                  _uint8_hash(np.asarray(array[position, :10])) == expected_row["history_sha256_uint8"] and
                  _uint8_hash(np.asarray(array[position, 8:10])) == expected_row["tail_sha256_uint8"] and
                  _uint8_hash(np.asarray(array[position, 10:])) == expected_row["future_sha256_uint8"],
                  "cache pixel binding")
    except BaseException:
        mapping = getattr(array, "_mmap", None)
        if mapping is not None:
            mapping.close()
        raise
    return rows, array


def _uint8_hash(values: np.ndarray) -> str:
    """Recompute a manifest's original uint8 digest from a float32 cache."""
    _need(isinstance(values, np.ndarray) and values.dtype == np.float32 and
          np.isfinite(values).all() and 0 <= values.min() <= values.max() <= 1,
          "cache values")
    quantized = np.rint(values * np.float32(255)).astype(np.uint8)
    _need(np.array_equal(values, quantized.astype(np.float32) / np.float32(255)),
          "cache quantization")
    return hashlib.sha256(np.ascontiguousarray(quantized).tobytes()).hexdigest()


def order_for_updates(count: int, seed: int, updates: int, batch_size: int = 8) -> np.ndarray:
    _need(type(count) is int and count > 0 and type(seed) is int and seed >= 0,
          "order arguments")
    _need(type(updates) is int and updates > 0 and type(batch_size) is int and batch_size > 0,
          "order arguments")
    generator = np.random.Generator(np.random.PCG64(seed))
    chunks = [generator.permutation(count) for _ in range((updates * batch_size + count - 1) // count)]
    result = np.concatenate(chunks)[:updates * batch_size]
    return result.astype(np.int64, copy=False)


__all__ = ["ACTION_COUNT", "EXPECTED_MANIFEST_SHA256", "ROLES", "SELECTION_COUNT", "TRAIN_COUNT",
           "cache_role", "load_cache", "load_manifest", "order_for_updates",
           "sha_file"]
