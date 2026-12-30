"""Build a hash-audited KTH cache for a caller-selected subject roster.

This utility streams AVI members from the official KTH archive.  It never
extracts the whole archive and writes only the selected 20-frame windows.
The caller must provide a frozen subject list.  It is intended for an
independent assess roster and records archive, source-file, pixel and row
hashes so overlap can be checked before scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_review.kth_io import parse_sequence_table

W, H = 160, 120
ACTIONS = ("boxing", "handclapping", "handwaving", "jogging", "running", "walking")
SCENARIOS = ("d1", "d2", "d3", "d4")


def require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def pixel_hash(array: np.ndarray) -> str:
    values = np.ascontiguousarray(array, dtype="<f4")
    return sha_bytes(values.tobytes())


def resize_weights(source: int, target: int) -> np.ndarray:
    weights = np.zeros((target, source), dtype=np.float64)
    scale = source / target
    for j in range(target):
        start, end = j * scale, (j + 1) * scale
        for i in range(math.floor(start), math.ceil(end)):
            weights[j, i] = max(0.0, min(end, i + 1) - max(start, i)) / scale
    return weights


WX, WY = resize_weights(W, 64), resize_weights(H, 48)


def preprocess(raw: bytes) -> np.ndarray:
    require(len(raw) % (W * H) == 0, "raw frame bytes")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W).astype(np.float64)
    resized = np.einsum("nyx,ay,bx->nab", frames, WY, WX, optimize=True) / 255.0
    output = np.zeros((len(frames), 1, 64, 64), dtype=np.float32)
    output[:, :, 8:56, :] = resized[:, None].astype(np.float32)
    return output


def decode(avi: Path, ffmpeg: Path) -> np.ndarray:
    result = subprocess.run(
        [str(ffmpeg), "-v", "error", "-i", str(avi), "-f", "rawvideo",
         "-pix_fmt", "gray", "-vsync", "0", "pipe:1"],
        check=True, capture_output=True,
    )
    return preprocess(result.stdout)


def parse_people(value: str) -> tuple[str, ...]:
    people = tuple(sorted({part.strip().zfill(2) for part in value.split(",") if part.strip()}))
    require(people and all(part.isdigit() and 1 <= int(part) <= 25 for part in people), "people")
    return people


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--people", required=True, help="comma-separated subject IDs, for example 01,04,19,21")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, default=Path("/usr/bin/ffmpeg"))
    parser.add_argument("--limit-seconds", type=float, default=3600.0)
    parser.add_argument("--start-offset", type=int, default=0)
    args = parser.parse_args()
    begin = time.monotonic()
    archive = args.archive.resolve(strict=True)
    table_path = args.table.resolve(strict=True)
    output = args.output.resolve()
    people = parse_people(args.people)
    require(not output.exists(), "output exists")
    require(archive.stat().st_size > 100_000_000, "archive size")
    require(args.ffmpeg.is_file(), "ffmpeg")
    table = parse_sequence_table(table_path, require_complete=True)
    output.mkdir(parents=True)
    cache = output / "cache"
    cache.mkdir()
    rows: list[dict] = []
    sources: list[dict] = []
    exclusions: list[dict] = []
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=os.environ.get("CODING_REVIEW_TMP") or None) as temp:
        for person in people:
            for action in ACTIONS:
                for scenario in SCENARIOS:
                    require(time.monotonic() - begin <= args.limit_seconds, "deadline")
                    key = f"person{person}_{action}_{scenario}"
                    member = f"{action}/{key}_uncomp.avi"
                    require(member in z.namelist(), member)
                    raw = z.read(member)
                    source_path = Path(temp) / f"{key}.avi"
                    source_path.write_bytes(raw)
                    source_sha = sha_bytes(raw)
                    native = decode(source_path, args.ffmpeg)
                    require(key in table.files, key)
                    sources.append({"source_key": key, "member": member,
                                    "bytes": len(raw), "sha256": source_sha,
                                    "native_frames": int(len(native))})
                    for segment in table.files[key].segments:
                        usable_end = min(int(segment.end_0_exclusive), int(len(native)))
                        if usable_end < int(segment.end_0_exclusive):
                            exclusions.append({"source_key": key, "segment_index": int(segment.segment_index), "declared_end": int(segment.end_0_exclusive), "native_frames": int(len(native)), "reason": "segment_exceeds_decoded_frames"})
                        for start in range(int(segment.start_0) + int(args.start_offset), usable_end - 20 + 1, 20):
                            clip = native[start:start + 20]
                            require(len(clip) == 20, f"clip length {key} seg={segment.segment_index} start={start} native={len(native)} end={segment.end_0_exclusive}")
                            sample_id = f"kth-untouched-{key}-seg{segment.segment_index:02d}-s{start:06d}"
                            row = {
                                "sample_id": sample_id, "dataset": "KTH", "split": "assess",
                                "role": "untouched_assess", "unit": f"person{person}",
                                "action": action, "source_key": key, "scenario": scenario,
                                "segment_index": int(segment.segment_index), "origin": 9,
                                "frame_ids": list(range(start, start + 10)),
                                "target_ids": list(range(start + 10, start + 20)),
                                "position": len(rows), "source_file_sha256": source_sha,
                                "source_sha256": pixel_hash(clip),
                                "protected_tail_sha256": pixel_hash(clip[8:10]),
                                "target_sha256": pixel_hash(clip[10:]),
                            }
                            rows.append(row)
                            row["_frames"] = clip
    require(rows, "empty roster")
    frames = np.stack([row.pop("_frames") for row in rows]).astype(np.float32, copy=False)
    np.save(cache / "frames.npy", frames, allow_pickle=False)
    rows_path = cache / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    metadata = {
        "schema": "kth-untouched-cache-v1", "status": "ok", "role": "untouched_assess",
        "people": list(people), "start_offset": int(args.start_offset), "actions": list(ACTIONS), "scenarios": list(SCENARIOS),
        "row_count": len(rows), "shape": list(frames.shape), "dtype": str(frames.dtype),
        "archive_sha256": sha_file(archive), "table_sha256": sha_file(table_path),
        "frames_sha256": sha_file(cache / "frames.npy"), "rows_sha256": sha_file(rows_path),
        "source_count": len(sources), "sources": sources, "exclusions": exclusions,
        "exclusion_count": len(exclusions), "elapsed_s": time.monotonic() - begin,
    }
    (cache / "metadata.json").write_text(json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    summary = {k: metadata[k] for k in ("schema", "status", "role", "people", "row_count", "shape", "archive_sha256", "table_sha256", "frames_sha256", "rows_sha256", "source_count", "exclusion_count", "elapsed_s")}
    (output / "cache-manifest.json").write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
