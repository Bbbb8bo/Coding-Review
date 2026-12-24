"""Read-only UCF101 evaluation cache and checkpoint scoring.

The module has an explicit evaluation role and no test role. It accepts only
the separately frozen evaluation manifest, validates every decoded pixel
binding, and scores already trained checkpoints without changing weights.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import ucf_public as public
from .flow_residual import FlowResidual
from .public_models import state_hash
from .ucf_training import flow_cache


EVALUATION_COUNT = 694
ACTION_COUNT = 101
BATCH_SIZE = 8
HORIZON = 10
WINDOWS = (2, 10)
SCHEMA = "ucf101_evaluation_manifest_v1"
CACHE_SCHEMA = "ucf101_evaluation_cache_v1"
METRICS_SCHEMA = "ucf101_evaluation_metrics_v1"


def _need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _digest(value: Any, field: str) -> str:
    _need(isinstance(value, str) and len(value) == 64 and
          all(char in "0123456789abcdef" for char in value), field)
    return value


def sha_file(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _uint8_hash(values: np.ndarray) -> str:
    return public._uint8_hash(values)


def _validate_row(row: dict[str, Any], actions: list[str], position: int) -> None:
    _need(isinstance(row, dict), "evaluation row")
    expected = {
        "sample_id", "name", "dataset", "action", "group", "role", "unit",
        "position", "member", "fps", "lo", "avi_sha256",
        "clip_sha256_uint8", "history_sha256_uint8", "tail_sha256_uint8",
        "future_sha256_uint8",
    }
    _need(set(row) == expected, "evaluation row fields")
    _need(isinstance(row["name"], str) and row["sample_id"] == row["name"] and
          type(row["position"]) is int and row["position"] == position,
          "evaluation row identity")
    _need(row["dataset"] == "UCF101" and row["role"] == "evaluation" and
          row["unit"] == row["action"] and row["action"] in actions,
          "evaluation row scope")
    _need(type(row["group"]) is int and 1 <= row["group"] <= 25 and
          row["fps"] in ("25/1", "30000/1001") and
          type(row["lo"]) is int and row["lo"] >= 0, "evaluation timeline")
    for key in ("avi_sha256", "clip_sha256_uint8", "history_sha256_uint8",
                "tail_sha256_uint8", "future_sha256_uint8"):
        _digest(row[key], key)
    member = row["member"]
    _need(isinstance(member, dict) and set(member) == {
        "offset", "header_size", "packed", "unpacked", "method", "crc"
    }, "evaluation member fields")
    _need(all(type(member[key]) is int and member[key] >= 0 for key in
              ("offset", "header_size", "packed", "unpacked", "method")) and
          isinstance(member["crc"], str) and
          re.fullmatch(r"[0-9a-f]{8}", member["crc"]) is not None,
          "evaluation member values")


def load_manifest(path: str | Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
    source = Path(path)
    _need(source.is_file() and not source.is_symlink(), "evaluation manifest path")
    if expected_sha256 is not None:
        _need(sha_file(source) == expected_sha256, "evaluation manifest digest")
    payload = json.loads(source.read_bytes())
    required = {
        "schema", "dataset", "protocol_sha256", "archive_sha256", "archive_bytes",
        "roster_sha256", "coverage_sha256", "identity_sha256",
        "identity_segment_sha256", "eligibility_sha256", "actions", "counts",
        "action_counts", "source", "rows",
    }
    _need(set(payload) == required and payload["schema"] == SCHEMA and
          payload["dataset"] == "UCF101", "evaluation manifest fields")
    for key in ("protocol_sha256", "archive_sha256", "roster_sha256",
                "coverage_sha256", "identity_sha256", "eligibility_sha256"):
        _digest(payload[key], key)
    _need(type(payload["archive_bytes"]) is int and payload["archive_bytes"] > 0,
          "evaluation archive bytes")
    actions = payload["actions"]
    _need(isinstance(actions, list) and len(actions) == ACTION_COUNT and
          actions == sorted(actions) and len(set(actions)) == ACTION_COUNT,
          "evaluation actions")
    _need(payload["counts"] == {"evaluation": EVALUATION_COUNT} and
          isinstance(payload["action_counts"], dict) and
          set(payload["action_counts"]) == set(actions), "evaluation counts")
    rows = payload["rows"]
    _need(isinstance(rows, list) and len(rows) == EVALUATION_COUNT,
          "evaluation rows")
    seen: set[str] = set()
    observed = {action: 0 for action in actions}
    for position, row in enumerate(rows):
        _validate_row(row, actions, position)
        _need(row["name"] not in seen, "evaluation duplicate")
        seen.add(row["name"])
        observed[row["action"]] += 1
    _need(observed == payload["action_counts"] and
          all(value >= 3 for value in observed.values()),
          "evaluation action coverage")
    return payload


def _cache_row(row: dict[str, Any], frame: np.ndarray) -> dict[str, Any]:
    cached = dict(row)
    cached["source_sha256"] = public.pixel_hash(frame)
    cached["protected_tail_sha256"] = public.pixel_hash(frame[8:10])
    cached["target_sha256"] = public.pixel_hash(frame[10:])
    return cached


def cache_evaluation(manifest: dict[str, Any], archive: str | Path,
                     destination: str | Path, library: str | Path,
                     ffmpeg: str | Path, *, limit_seconds: float = 3600) -> Path:
    _need(manifest["schema"] == SCHEMA, "evaluation manifest")
    source_input = Path(archive)
    _need(source_input.is_file() and not source_input.is_symlink(), "archive path")
    source = source_input.resolve(strict=True)
    _need(source.stat().st_size == manifest["archive_bytes"] and
          sha_file(source) == manifest["archive_sha256"], "archive identity")
    out = Path(destination).resolve()
    _need(not out.exists(), "evaluation cache already exists")
    out.mkdir(parents=True)
    begin = time.monotonic()
    frames: list[np.ndarray] = []
    cached_rows: list[dict[str, Any]] = []
    try:
        with source.open("rb", buffering=0) as stream:
            stat = os.fstat(stream.fileno())
            before = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                      stat.st_ctime_ns)
            for position, row in enumerate(manifest["rows"]):
                _need(time.monotonic() < begin + limit_seconds, "evaluation cache deadline")
                frame = public._decode_one(stream, source.stat().st_size, row,
                                           library, ffmpeg, begin + limit_seconds)
                frames.append(frame)
                cached_rows.append(_cache_row(row, frame))
            stat = os.fstat(stream.fileno())
            after = (stat.st_dev, stat.st_ino, stat.st_size,
                     stat.st_mtime_ns, stat.st_ctime_ns)
        source_stat = source.stat()
        _need(before == after == (source_stat.st_dev, source_stat.st_ino,
                                  source_stat.st_size, source_stat.st_mtime_ns,
                                  source_stat.st_ctime_ns), "archive mutated")
        array = np.stack(frames, axis=0).astype(np.float32, copy=False)
        with (out / "frames.npy").open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        with (out / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in cached_rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                        separators=(",", ":")) + "\n")
        metadata = {
            "schema": CACHE_SCHEMA,
            "role": "evaluation",
            "rows": EVALUATION_COUNT,
            "shape": list(array.shape),
            "dtype": "float32",
            "manifest_sha256": hashlib.sha256(canonical(manifest)).hexdigest(),
            "frames_sha256": sha_file(out / "frames.npy"),
            "rows_sha256": sha_file(out / "rows.jsonl"),
            "elapsed_s": time.monotonic() - begin,
        }
        (out / "metadata.json").write_bytes(canonical(metadata) + b"\n")
        return out
    except BaseException:
        raise


def load_cache(path: str | Path, manifest: dict[str, Any]):
    root = Path(path)
    _need(root.is_dir() and not root.is_symlink(), "evaluation cache path")
    root = root.resolve(strict=True)

    def cache_file(name: str) -> Path:
        candidate = root / name
        _need(candidate.is_file() and not candidate.is_symlink() and
              candidate.resolve().parent == root, f"evaluation cache file {name}")
        return candidate

    metadata_path = cache_file("metadata.json")
    rows_path, frames_path = cache_file("rows.jsonl"), cache_file("frames.npy")
    metadata = json.loads(metadata_path.read_bytes())
    _need(set(metadata) == {"schema", "role", "rows", "shape", "dtype",
                            "manifest_sha256", "frames_sha256", "rows_sha256",
                            "elapsed_s"} and metadata["schema"] == CACHE_SCHEMA and
          metadata["role"] == "evaluation" and
          metadata["manifest_sha256"] == hashlib.sha256(canonical(manifest)).hexdigest(),
          "evaluation cache metadata")
    _need(type(metadata["rows"]) is int and type(metadata["elapsed_s"]) in (int, float) and
          np.isfinite(metadata["elapsed_s"]) and metadata["elapsed_s"] >= 0,
          "evaluation cache metadata values")
    rows = [json.loads(line) for line in rows_path.read_bytes().splitlines()]
    array = np.load(frames_path, mmap_mode="r", allow_pickle=False)
    _need(metadata["rows"] == EVALUATION_COUNT and
          metadata["shape"] == [EVALUATION_COUNT, 20, 1, 64, 64] and
          metadata["dtype"] == "float32" and
          array.shape == (EVALUATION_COUNT, 20, 1, 64, 64) and
          array.dtype == np.dtype("float32") and len(rows) == EVALUATION_COUNT,
          "evaluation cache layout")
    _need(metadata["frames_sha256"] == sha_file(frames_path) and
          metadata["rows_sha256"] == sha_file(rows_path), "evaluation cache hashes")
    for position, (row, expected) in enumerate(zip(rows, manifest["rows"], strict=True)):
        _need(isinstance(row, dict), "evaluation cache row")
        _need(set(row) == set(expected) | {"source_sha256", "protected_tail_sha256",
                                           "target_sha256"} and
              all(row[key] == expected[key] for key in expected) and
              row["position"] == position and
              public.pixel_hash(np.asarray(array[position])) == row["source_sha256"] and
              public.pixel_hash(np.asarray(array[position, 8:10])) == row["protected_tail_sha256"] and
              public.pixel_hash(np.asarray(array[position, 10:])) == row["target_sha256"] and
              _uint8_hash(np.asarray(array[position])) == expected["clip_sha256_uint8"] and
              _uint8_hash(np.asarray(array[position, :10])) == expected["history_sha256_uint8"] and
              _uint8_hash(np.asarray(array[position, 8:10])) == expected["tail_sha256_uint8"] and
              _uint8_hash(np.asarray(array[position, 10:])) == expected["future_sha256_uint8"],
              "evaluation cache pixel binding")
    return rows, array


def load_checkpoint(path: str | Path, *, seed: int, window: int,
                    manifest_sha256: str, config_sha256: str) -> tuple[FlowResidual, dict[str, Any]]:
    source = Path(path)
    _need(source.is_file() and not source.is_symlink(), "checkpoint path")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    _need(isinstance(payload, dict) and payload.get("schema") ==
          "ucf101_flow_residual_checkpoint_v1",
          "checkpoint schema")
    spec = payload.get("spec")
    _need(isinstance(spec, dict) and spec.get("seed") == seed and
          spec.get("window") == window and spec.get("dataset") == "UCF101" and
          spec.get("manifest_sha256") == manifest_sha256 and
          spec.get("config_sha256") == config_sha256, "checkpoint identity")
    model = FlowResidual(window, seed, dataset="UCF101",
                         manifest_sha256=manifest_sha256,
                         config_sha256=config_sha256)
    _need(type(payload.get("step")) is int and payload["step"] >= 0 and
          isinstance(payload.get("weights"), dict) and
          isinstance(payload.get("model_sha256"), str), "checkpoint payload")
    model.load_state_dict(payload["weights"], strict=True)
    _need(state_hash(model) == payload.get("model_sha256"), "checkpoint model hash")
    return model, payload


def _action_metrics(rows: list[dict[str, Any]], values: np.ndarray) -> tuple[list[dict[str, Any]], float]:
    groups: dict[str, list[float]] = {}
    for row, value in zip(rows, values.tolist(), strict=True):
        groups.setdefault(row["action"], []).append(float(value))
    _need(len(groups) == ACTION_COUNT, "evaluation action coverage")
    actions = [dict(action=action, count=len(items), mse=float(statistics.mean(items)))
               for action, items in sorted(groups.items())]
    return actions, float(statistics.mean(item["mse"] for item in actions))


@torch.no_grad()
def evaluate_checkpoint(model: FlowResidual, rows: list[dict[str, Any]],
                        frames: np.ndarray, *, device: str,
                        checkpoint: dict[str, Any], checkpoint_kind: str,
                        checkpoint_path: str) -> dict[str, Any]:
    _need(len(rows) == EVALUATION_COUNT and frames.shape ==
          (EVALUATION_COUNT, 20, 1, 64, 64), "evaluation input")
    dev = torch.device(device)
    _need(dev.type in ("cpu", "cuda") and (dev.type != "cuda" or torch.cuda.is_available()),
          "evaluation device")
    model = model.to(dev).eval()
    offsets = flow_cache(frames)
    values: list[np.ndarray] = []
    maes: list[np.ndarray] = []
    for start in range(0, len(rows), BATCH_SIZE):
        ids = np.arange(start, min(start + BATCH_SIZE, len(rows)), dtype=np.int64)
        x = torch.from_numpy(np.ascontiguousarray(frames[ids, 10-model.window:10])).to(dev)
        flow = torch.from_numpy(np.ascontiguousarray(offsets[ids])).to(dev)
        target = torch.from_numpy(np.ascontiguousarray(frames[ids, 10:])).to(dev)
        pred = model.predict(x, flow)
        values.append((pred - target).square().mean(dim=(1, 2, 3, 4)).cpu().numpy())
        maes.append((pred - target).abs().mean(dim=(1, 2, 3, 4)).cpu().numpy())
    mse = np.concatenate(values).astype(np.float64, copy=False)
    mae = np.concatenate(maes).astype(np.float64, copy=False)
    _need(len(mse) == EVALUATION_COUNT and np.isfinite(mse).all() and
          np.isfinite(mae).all(), "evaluation metrics")
    action_rows, score = _action_metrics(rows, mse)
    return {
        "schema": METRICS_SCHEMA,
        "split": "evaluation",
        "dataset": "UCF101",
        "window": model.window,
        "seed": model.spec.seed,
        "checkpoint_kind": checkpoint_kind,
        "checkpoint_path": checkpoint_path,
        "checkpoint_step": checkpoint["step"],
        "checkpoint_model_sha256": checkpoint["model_sha256"],
        "sample_count": EVALUATION_COUNT,
        "action_count": ACTION_COUNT,
        "action_balanced_mse": score,
        "sample_mse_mean": float(mse.mean()),
        "sample_mae_mean": float(mae.mean()),
        "samples": [
            {"position": row["position"], "sample_id": row["sample_id"],
             "action": row["action"], "mse": float(m), "mae": float(a)}
            for row, m, a in zip(rows, mse.tolist(), mae.tolist(), strict=True)
        ],
        "actions": action_rows,
    }


__all__ = ["ACTION_COUNT", "BATCH_SIZE", "CACHE_SCHEMA", "EVALUATION_COUNT",
           "METRICS_SCHEMA", "SCHEMA", "cache_evaluation", "evaluate_checkpoint",
           "load_cache", "load_checkpoint", "load_manifest", "sha_file"]
