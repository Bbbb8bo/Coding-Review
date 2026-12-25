"""Frozen UCF101 independent evaluation entry points.

The ``smoke`` mode uses synthetic arrays only. ``cache`` explicitly opens the
694-row evaluation roster and writes a new read-only cache. ``score`` evaluates
one already trained checkpoint against that cache. There is no test argument,
training mode, automatic retry, or checkpoint selection based on evaluation
metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temporal_review import ucf_engineering as engineering
from temporal_review.flow_residual import FlowResidual
from temporal_review.ucf_evaluation import (CACHE_SCHEMA, EVALUATION_COUNT,
                                             SCHEMA, cache_evaluation,
                                             evaluate_checkpoint, load_cache,
                                             load_checkpoint, load_manifest,
                                             sha_file)
from temporal_review.ucf_training import flow_cache


CONFIG = ROOT / "configs" / "ucf_g4l_evaluation_v1.json"
MANIFEST = ROOT / "manifest" / "ucf101-evaluation-manifest-v1.json"
CHECKPOINT_MANIFEST = ROOT / "manifest" / "ucf101-evaluation-checkpoints-v1.json"
CONFIG_SHA256 = "63a998c990c6bb405b8a80999285626211b8ecb25406b3d1c776a538ab742337"
TRAIN_CONFIG_SHA256 = "5533b61996400e5969bc08fd434c561df04ac64273173847cbd900e6507be4ea"
MANIFEST_SHA256 = "a72eb1891c634f3502af1d2cf2b3e5833fbcf7e5727cb214d67e098758a8f5c8"
CHECKPOINT_MANIFEST_SHA256 = "629b1b11f9baa98dc44a2f7ac2537a0e39158ff3aa6757cf66dcb101fcfb5ef7"
EVIDENCE_ZIP_SHA256S = {
    "db49d4c0f92f8f87785507e08e05fe66aca0c59a56a8fcc9d0c55522462288a1",
    "838c68c990e41fe957e8b0f45ff5acdec6352b8c3302e42a8da8b25595b14437",
}


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def read_config(path: str | Path = CONFIG) -> dict:
    source = Path(path).resolve(strict=True)
    need(source == CONFIG.resolve(), "config path")
    need(sha_file(source) == CONFIG_SHA256, "config digest")
    payload = json.loads(source.read_bytes())
    required = {
        "aggregation", "actions", "batch_size", "dataset", "evaluation_access",
        "evaluation_count", "manifest_schema", "prediction_horizon",
        "primary_checkpoint_rule", "primary_step", "protocol_sha256", "seeds",
        "secondary_checkpoint_rule", "secondary_steps", "test_access",
        "train_config_sha256", "train_manifest_sha256", "windows",
    }
    need(set(payload) == required and payload["dataset"] == "UCF101" and
         payload["evaluation_access"] is True and payload["test_access"] is False and
         payload["evaluation_count"] == EVALUATION_COUNT and payload["actions"] == 101 and
         payload["manifest_schema"] == SCHEMA and payload["batch_size"] == 8 and
         payload["prediction_horizon"] == 10 and payload["primary_step"] == 3000 and
         payload["seeds"] == [2024, 2025, 2026] and payload["windows"] == [2, 10],
         "config values")
    need(payload["train_config_sha256"] == TRAIN_CONFIG_SHA256, "training config binding")
    need(payload["secondary_steps"] == {
        "2024": {"2": 2250, "10": 2550},
        "2025": {"2": 2550, "10": 2850},
        "2026": {"2": 1650, "10": 150},
    }, "secondary steps")
    return payload


def _manifest(path: str | Path, cfg: dict) -> tuple[Path, dict]:
    source = Path(path).resolve(strict=True)
    if source == MANIFEST.resolve():
        payload = load_manifest(source, expected_sha256=MANIFEST_SHA256)
    else:
        payload = load_manifest(source)
        lineage = payload.get("source", {})
        need(isinstance(lineage, dict) and
             lineage.get("decoder_reindex_schema") ==
             "g4l_evaluation_decoder_reindex_v1" and
             lineage.get("derived_from_manifest_sha256") == MANIFEST_SHA256,
             "evaluation decoder manifest lineage")
    need(payload["protocol_sha256"] == cfg["protocol_sha256"], "protocol binding")
    return source, payload


def smoke() -> None:
    rng = np.random.default_rng(7214)
    raw = rng.integers(0, 256, (8, 20, 1, 64, 64), dtype=np.uint8)
    frames = raw.astype(np.float32) / np.float32(255)
    offsets = flow_cache(frames)
    checks = []
    for window in (2, 10):
        model = FlowResidual(window, 2024, dataset="UCF101",
                             manifest_sha256=MANIFEST_SHA256,
                             config_sha256=CONFIG_SHA256)
        observed = torch.from_numpy(frames[:, 10-window:10])
        flow = torch.from_numpy(offsets)
        with torch.no_grad():
            prediction = model.predict(observed, flow)
        checks.append({"window": window, "shape": list(prediction.shape),
                       "finite": bool(torch.isfinite(prediction).all()),
                       "range": [float(prediction.min()), float(prediction.max())]})
    print(json.dumps({"status": "ok", "scope": "synthetic_smoke_only",
                      "real_samples": 0, "checks": checks},
                     sort_keys=True, allow_nan=False))


def prepare(args: argparse.Namespace) -> None:
    """Extract and hash only the twelve frozen checkpoints from prior evidence."""
    sources = [Path(value).resolve(strict=True) for value in args.evidence_zip]
    need(len(sources) == 2 and all(path.is_file() and not path.is_symlink() for path in sources),
         "evidence zip paths")
    source_hashes = {sha_file(path) for path in sources}
    need(source_hashes == EVIDENCE_ZIP_SHA256S, "evidence zip digest")
    checkpoint_manifest_path = Path(args.checkpoint_manifest).resolve(strict=True)
    need(checkpoint_manifest_path == CHECKPOINT_MANIFEST.resolve() and
         sha_file(checkpoint_manifest_path) == CHECKPOINT_MANIFEST_SHA256,
         "checkpoint manifest digest")
    frozen = json.loads(checkpoint_manifest_path.read_bytes())
    need(frozen.get("schema") == "ucf101_evaluation_checkpoint_manifest_v1" and
         set(frozen.get("evidence_zip_sha256", [])) == EVIDENCE_ZIP_SHA256S and
         len(frozen.get("cases", [])) == 12, "checkpoint manifest")
    destination = Path(args.output).resolve()
    need(not destination.exists(), "checkpoint output already exists")
    destination.mkdir(parents=True)
    extracted = []
    try:
        archives = [zipfile.ZipFile(path) for path in sources]
        try:
            names = [set(archive.namelist()) for archive in archives]
            for case in frozen["cases"]:
                member = case["member"]
                index = next((i for i, items in enumerate(names) if member in items), None)
                need(index is not None and member.startswith("runs/"), "checkpoint member")
                data = archives[index].read(member)
                digest = hashlib.sha256(data).hexdigest()
                need(digest == case["sha256"], "checkpoint digest")
                name = (f"seed{case['seed']}-window{case['window']}-"
                        f"{case['kind']}.pt")
                path = destination / name
                with path.open("xb") as stream:
                    stream.write(data)
                    stream.flush()
                    os.fsync(stream.fileno())
                extracted.append({**case, "path": name, "bytes": len(data)})
        finally:
            for archive in archives:
                archive.close()
        record = {
            "schema": "ucf101_evaluation_checkpoint_selection_v1",
            "evidence_zip_sha256": sorted(EVIDENCE_ZIP_SHA256S),
            "checkpoint_manifest_sha256": CHECKPOINT_MANIFEST_SHA256,
            "cases": extracted,
        }
        with (destination / "checkpoint-selection.json").open("x", encoding="utf-8",
                                                               newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        raise
    print(json.dumps({"status": "ok", "checkpoints": len(extracted),
                      "output": str(destination),
                      "evidence_zip_sha256": sorted(EVIDENCE_ZIP_SHA256S)}, sort_keys=True))


def cache(args: argparse.Namespace) -> None:
    cfg = read_config(args.config)
    manifest_path, manifest = _manifest(args.manifest, cfg)
    library = engineering.resolve_archive_library(args.library)
    ffmpeg = engineering.resolve_ffmpeg(args.ffmpeg)
    output = cache_evaluation(manifest, args.archive, args.output, library, ffmpeg,
                              limit_seconds=args.limit_seconds)
    print(json.dumps({"status": "ok", "role": "evaluation", "cache": str(output),
                      "rows": EVALUATION_COUNT,
                      "manifest_sha256": sha_file(manifest_path),
                      "config_sha256": CONFIG_SHA256}, sort_keys=True))


def reindex(args: argparse.Namespace) -> None:
    """Rebind the frozen evaluation roster to this host's decoder once."""
    cfg = read_config(args.config)
    from tools.ucf_evaluation_reindex import reindex_evaluation
    record = reindex_evaluation(
        legacy_manifest=MANIFEST,
        expected_legacy_sha256=MANIFEST_SHA256,
        archive=args.archive,
        destination=args.output,
        library=args.library,
        ffmpeg=args.ffmpeg,
        limit_seconds=args.limit_seconds,
    )
    print(json.dumps({"status": "ok", "schema": record["schema"],
                      "rows": record["row_count"],
                      "mismatch_rows": record["mismatch_rows"],
                      "manifest": record["manifest_path"],
                      "cache": record["cache"],
                      "config_sha256": CONFIG_SHA256,
                      "protocol_sha256": cfg["protocol_sha256"]},
                     sort_keys=True, allow_nan=False))


def _expected_step(cfg: dict, seed: int, window: int, kind: str) -> int:
    if kind == "endpoint":
        return cfg["primary_step"]
    return cfg["secondary_steps"][str(seed)][str(window)]


def score(args: argparse.Namespace) -> None:
    cfg = read_config(args.config)
    manifest_path, manifest = _manifest(args.manifest, cfg)
    need(args.seed in cfg["seeds"] and args.window in cfg["windows"], "frozen case")
    rows, frames = load_cache(args.cache, manifest)
    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    model, checkpoint = load_checkpoint(
        checkpoint_path, seed=args.seed, window=args.window,
        manifest_sha256=cfg["train_manifest_sha256"],
        config_sha256=cfg["train_config_sha256"])
    expected_step = _expected_step(cfg, args.seed, args.window, args.kind)
    need(checkpoint.get("step") == expected_step, "checkpoint step")
    result = evaluate_checkpoint(
        model, rows, frames, device=args.device, checkpoint=checkpoint,
        checkpoint_kind=args.kind, checkpoint_path=str(checkpoint_path))
    result.update({
        "evaluation_manifest_sha256": sha_file(manifest_path),
        "evaluation_cache_schema": CACHE_SCHEMA,
        "evaluation_cache_frames_sha256": sha_file(Path(args.cache) / "frames.npy"),
        "evaluation_cache_rows_sha256": sha_file(Path(args.cache) / "rows.jsonl"),
        "config_sha256": CONFIG_SHA256,
        "checkpoint_sha256": sha_file(checkpoint_path),
        "device": args.device,
    })
    output = Path(args.output).resolve()
    need(not output.exists(), "metrics output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"status": "ok", "metrics": str(output),
                      "seed": args.seed, "window": args.window,
                      "kind": args.kind, "step": expected_step,
                      "action_balanced_mse": result["action_balanced_mse"]},
                     sort_keys=True, allow_nan=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG))
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("smoke", help="synthetic-only engineering check")
    p_prepare = sub.add_parser("prepare", help="extract the frozen checkpoints from prior evidence")
    p_prepare.add_argument("--evidence-zip", action="append", required=True)
    p_prepare.add_argument("--checkpoint-manifest", default=str(CHECKPOINT_MANIFEST))
    p_prepare.add_argument("--output", required=True)
    p_cache = sub.add_parser("cache", help="build the frozen evaluation cache")
    p_cache.add_argument("--manifest", default=str(MANIFEST))
    p_cache.add_argument("--archive", required=True)
    p_cache.add_argument("--output", required=True)
    p_cache.add_argument("--library")
    p_cache.add_argument("--ffmpeg")
    p_cache.add_argument("--limit-seconds", type=float, default=7200)
    p_reindex = sub.add_parser("reindex", help="rebind evaluation pixels to the host decoder")
    p_reindex.add_argument("--archive", required=True)
    p_reindex.add_argument("--output", required=True)
    p_reindex.add_argument("--library")
    p_reindex.add_argument("--ffmpeg")
    p_reindex.add_argument("--limit-seconds", type=float, default=3600)
    p_score = sub.add_parser("score", help="score one frozen checkpoint")
    p_score.add_argument("--manifest", default=str(MANIFEST))
    p_score.add_argument("--cache", required=True)
    p_score.add_argument("--checkpoint", required=True)
    p_score.add_argument("--seed", type=int, required=True)
    p_score.add_argument("--window", type=int, choices=(2, 10), required=True)
    p_score.add_argument("--kind", choices=("endpoint", "selection_best"), required=True)
    p_score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_score.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.mode == "smoke":
        read_config(args.config)
        smoke()
    elif args.mode == "prepare":
        read_config(args.config)
        prepare(args)
    elif args.mode == "cache":
        cache(args)
    elif args.mode == "reindex":
        reindex(args)
    else:
        score(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "failed", "error": type(error).__name__,
                          "message": str(error)}, sort_keys=True), file=sys.stderr)
        raise
