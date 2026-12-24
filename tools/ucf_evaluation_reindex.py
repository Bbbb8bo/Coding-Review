"""Rebind the frozen UCF101 evaluation roster to the host decoder.

The roster, archive identity and member metadata remain frozen.  Only the
pixel digests are derived again with the decoder used on the evaluation host.
This keeps evaluation frames on the same decoder contract as the train/select
caches without opening the test split or changing the sample roster.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from temporal_review import ucf_engineering as engineering
from temporal_review import ucf_public as public
from temporal_review.ucf_evaluation import load_manifest


SCHEMA = "g4l_evaluation_decoder_reindex_v1"
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS")


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def sha_file(path: str | os.PathLike[str]) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def normalize_threads() -> dict[str, str]:
    result: dict[str, str] = {}
    for key in THREAD_KEYS:
        value = os.environ.get(key, "1")
        if not value.isdigit() or int(value) < 1:
            value = "1"
        os.environ[key] = value
        result[key] = value
    return result


def tool_fingerprint(ffmpeg: str | os.PathLike[str],
                     library: str | os.PathLike[str],
                     thread_env: dict[str, str]) -> dict[str, Any]:
    ffmpeg_path = Path(ffmpeg).resolve(strict=True)
    version = subprocess.run([str(ffmpeg_path), "-version"], check=True,
                             capture_output=True, text=True,
                             timeout=30).stdout.splitlines()
    need(version, "ffmpeg version")
    return {
        "ffmpeg": str(ffmpeg_path),
        "ffmpeg_sha256": sha_file(ffmpeg_path),
        "ffmpeg_version": version[0],
        "libarchive": str(Path(library).resolve(strict=True)),
        "thread_env": thread_env,
    }


def _write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _decode_row(stream, archive_size: int, row: dict[str, Any], library: Path,
                ffmpeg: Path, deadline: float) -> tuple[np.ndarray, dict[str, Any], bool]:
    item = public._member(row)
    avi = engineering.extract(stream, item, frozenset({item}), archive_size,
                              library, deadline)
    try:
        history, future, seal = engineering.process(avi, ffmpeg, deadline)
    finally:
        del avi
    need(seal["avi_sha"] == row["avi_sha256"], f"{row['name']} avi_sha")
    need(seal["lo"] == row["lo"], f"{row['name']} lo")
    need(f"{seal['rate']}/{seal['scale']}" == row["fps"], f"{row['name']} fps")
    clip = np.concatenate((history, future), axis=0)
    need(clip.shape == (20, 1, 64, 64) and clip.dtype == np.uint8,
         f"{row['name']} decoded clip")
    frame = np.ascontiguousarray(clip, dtype=np.float32) / np.float32(255)
    rebound = dict(row)
    rebound.update({
        "clip_sha256_uint8": seal["clip_sha"],
        "history_sha256_uint8": seal["hist_sha"],
        "tail_sha256_uint8": seal["tail_sha"],
        "future_sha256_uint8": seal["future_sha"],
    })
    cached = dict(rebound)
    cached["source_sha256"] = public.pixel_hash(frame)
    cached["protected_tail_sha256"] = public.pixel_hash(frame[8:10])
    cached["target_sha256"] = public.pixel_hash(frame[10:])
    old_keys = ("clip_sha256_uint8", "history_sha256_uint8",
                "tail_sha256_uint8", "future_sha256_uint8")
    return frame, cached, any(row[key] != rebound[key] for key in old_keys)


def reindex_evaluation(*, legacy_manifest: str | os.PathLike[str],
                       expected_legacy_sha256: str,
                       archive: str | os.PathLike[str],
                       destination: str | os.PathLike[str],
                       library: str | os.PathLike[str] | None = None,
                       ffmpeg: str | os.PathLike[str] | None = None,
                       limit_seconds: float = 3600) -> dict[str, Any]:
    """Decode all frozen evaluation rows once and write a decoder-bound cache."""
    manifest_path = Path(legacy_manifest).resolve(strict=True)
    legacy = load_manifest(manifest_path, expected_sha256=expected_legacy_sha256)
    source = Path(archive).resolve(strict=True)
    need(source.is_file() and not source.is_symlink(), "archive path")
    need(source.stat().st_size == legacy["archive_bytes"] and
         sha_file(source) == legacy["archive_sha256"], "archive identity")
    out = Path(destination).resolve()
    need(not out.exists(), "reindex output already exists")
    out.mkdir(parents=True)
    cache = out / "cache"
    cache.mkdir()

    library_path = engineering.resolve_archive_library(library)
    ffmpeg_path = engineering.resolve_ffmpeg(ffmpeg)
    thread_env = normalize_threads()
    tools = tool_fingerprint(ffmpeg_path, library_path, thread_env)
    started = time.monotonic()
    deadline = started + float(limit_seconds)
    frames: list[np.ndarray] = []
    cached_rows: list[dict[str, Any]] = []
    rebound_rows: list[dict[str, Any]] = []
    mismatch_names: list[str] = []
    with source.open("rb", buffering=0) as stream:
        for position, row in enumerate(legacy["rows"]):
            need(time.monotonic() < deadline, "evaluation reindex deadline")
            need(row["position"] == position, "evaluation row order")
            frame, cached, mismatch = _decode_row(
                stream, source.stat().st_size, row, library_path, ffmpeg_path, deadline)
            frames.append(frame)
            cached_rows.append(cached)
            rebound = dict(row)
            rebound.update({key: cached[key] for key in (
                "clip_sha256_uint8", "history_sha256_uint8",
                "tail_sha256_uint8", "future_sha256_uint8")})
            rebound_rows.append(rebound)
            if mismatch:
                mismatch_names.append(row["name"])

    rebound_manifest = copy.deepcopy(legacy)
    rebound_manifest["rows"] = rebound_rows
    rebound_source = dict(rebound_manifest.get("source", {}))
    rebound_source.update({
        "decoder_reindex_schema": SCHEMA,
        "derived_from_manifest_sha256": expected_legacy_sha256,
        "decoder": tools,
        "mismatch_rows": len(mismatch_names),
    })
    rebound_manifest["source"] = rebound_source
    manifest_path_out = out / "evaluation-manifest-v2.json"
    manifest_bytes = canonical(rebound_manifest) + b"\n"
    with manifest_path_out.open("xb") as stream:
        stream.write(manifest_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    manifest_canonical_sha = hashlib.sha256(canonical(rebound_manifest)).hexdigest()

    array = np.stack(frames, axis=0).astype(np.float32, copy=False)
    with (cache / "frames.npy").open("xb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    with (cache / "rows.jsonl").open("xb") as stream:
        for row in cached_rows:
            stream.write((json.dumps(row, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False) + "\n").encode())
        stream.flush()
        os.fsync(stream.fileno())
    metadata = {
        "schema": "ucf101_evaluation_cache_v1",
        "role": "evaluation",
        "rows": len(cached_rows),
        "shape": list(array.shape),
        "dtype": "float32",
        "manifest_sha256": manifest_canonical_sha,
        "frames_sha256": sha_file(cache / "frames.npy"),
        "rows_sha256": sha_file(cache / "rows.jsonl"),
        "elapsed_s": time.monotonic() - started,
    }
    _write_json(cache / "metadata.json", metadata)
    record = {
        "schema": SCHEMA,
        "status": "ok",
        "legacy_manifest_sha256": expected_legacy_sha256,
        "manifest_path": str(manifest_path_out),
        "manifest_sha256": sha_file(manifest_path_out),
        "manifest_canonical_sha256": manifest_canonical_sha,
        "archive_sha256": legacy["archive_sha256"],
        "row_count": len(rebound_rows),
        "mismatch_rows": len(mismatch_names),
        "mismatch_examples": mismatch_names[:5],
        "tools": tools,
        "cache": str(cache),
        "cache_file_sha256": {name: sha_file(cache / name)
                              for name in ("frames.npy", "rows.jsonl", "metadata.json")},
        "elapsed_s": time.monotonic() - started,
    }
    _write_json(out / "reindex.json", record)
    return record


__all__ = ["SCHEMA", "reindex_evaluation"]
