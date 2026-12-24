"""Explicit UCF101 G4L entry points.

The worker has three deliberately separate modes. ``--smoke`` uses generated
arrays only. ``--cache`` may read one allowlisted train or selection member
from the audited RAR. ``--train`` reads completed train/select caches and never
has an evaluation or test argument. There is no automatic download or retry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temporal_review import ucf_engineering as engineering
from temporal_review.flow_residual import FlowResidual, optimizer, step
from temporal_review.ucf_public import (EXPECTED_MANIFEST_SHA256, cache_role,
                                        load_cache, load_manifest, order_for_updates,
                                        sha_file)
from temporal_review.ucf_training import ALLOWED_UPDATES, flow_cache, train_case


CONFIG = ROOT / "configs" / "ucf_g4l_v1.json"
CONFIG_SHA256 = "5533b61996400e5969bc08fd434c561df04ac64273173847cbd900e6507be4ea"


def need(ok, field):
    if not ok:
        raise ValueError(field)


def read_config(path=CONFIG):
    path = Path(path).resolve(strict=True)
    need(path == CONFIG.resolve(), "config path")
    need(sha_file(path) == CONFIG_SHA256, "config digest")
    payload = json.loads(path.read_bytes())
    need(set(payload) == {"aggregation", "batch_size", "dataset", "evaluation_access",
                          "flow", "interval", "manifest_schema", "objective",
                          "prediction_horizon", "protocol_sha256", "seeds",
                          "selection_count", "train_count", "updates", "windows"},
         "config fields")
    need(payload["dataset"] == "UCF101" and payload["evaluation_access"] is False and
         payload["windows"] == [2, 10] and payload["seeds"] == [2024, 2025, 2026] and
         payload["updates"] == 3000 and payload["interval"] == 150 and
         payload["batch_size"] == 8 and payload["train_count"] == 1390 and
         payload["selection_count"] == 298, "config values")
    return payload


def smoke():
    rng = np.random.default_rng(9137)
    raw = rng.integers(0, 256, (8, 20, 1, 64, 64), dtype=np.uint8)
    frames = raw.astype(np.float32) / np.float32(255)
    offsets = flow_cache(frames)
    device = torch.device("cpu")
    checks = []
    for window in (2, 10):
        model = FlowResidual(window, 2024, dataset="UCF101",
                             manifest_sha256="a" * 64, config_sha256=CONFIG_SHA256)
        opt = optimizer(model)
        x = torch.from_numpy(frames[:, 10-window:10])
        f = torch.from_numpy(offsets)
        y = torch.from_numpy(frames[:, 10:])
        first = step(model, opt, x, f, y, inspect=True)
        checks.append({"window": window, "head_gradient": first["head"],
                       "body_gradient": first["body"],
                       "initial_identity": bool(torch.equal(
                           FlowResidual(window, 2024, dataset="UCF101",
                                        manifest_sha256="a" * 64,
                                        config_sha256=CONFIG_SHA256)(x, f), f))})
    print(json.dumps({"status": "ok", "scope": "synthetic_smoke_only",
                      "real_samples": 0, "checkpoints": 0, "checks": checks},
                     sort_keys=True, allow_nan=False))


def cache(args):
    cfg = read_config(args.config)
    manifest_input = Path(args.manifest)
    need(manifest_input.is_file() and not manifest_input.is_symlink(), "manifest path")
    manifest_path = manifest_input.resolve(strict=True)
    manifest = load_manifest(manifest_path, expected_sha256=EXPECTED_MANIFEST_SHA256)
    need(manifest["protocol_sha256"] == cfg["protocol_sha256"], "protocol binding")
    need(args.role in ("train", "selection"), "role")
    library = engineering.resolve_archive_library(args.library)
    ffmpeg = engineering.resolve_ffmpeg(args.ffmpeg)
    out = cache_role(manifest, args.archive, args.role, args.output, library, ffmpeg,
                     limit_seconds=args.limit_seconds)
    print(json.dumps({"status": "ok", "role": args.role, "cache": str(out),
                      "manifest_sha256": sha_file(manifest_path),
                      "config_sha256": CONFIG_SHA256}, sort_keys=True))


def train(args):
    cfg = read_config(args.config)
    manifest_input = Path(args.manifest)
    need(manifest_input.is_file() and not manifest_input.is_symlink(), "manifest path")
    manifest_path = manifest_input.resolve(strict=True)
    manifest = load_manifest(manifest_path, expected_sha256=EXPECTED_MANIFEST_SHA256)
    need(manifest["protocol_sha256"] == cfg["protocol_sha256"], "protocol binding")
    need(args.seed in cfg["seeds"] and args.window in cfg["windows"], "frozen case")
    train_rows, train_frames = load_cache(args.train_cache, manifest, "train")
    select_rows, select_frames = load_cache(args.selection_cache, manifest, "selection")
    result = train_case(train_rows, train_frames, select_rows, select_frames,
                        seed=args.seed, window=args.window, updates=args.updates,
                        interval=cfg["interval"], device=args.device,
                        manifest_sha256=sha_file(manifest_path),
                        config_sha256=CONFIG_SHA256, output=args.output)
    print(json.dumps({"status": "ok", "run": result["schema"],
                      "seed": args.seed, "window": args.window,
                      "updates": args.updates, "output": str(Path(args.output).resolve())},
                     sort_keys=True, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(CONFIG))
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("smoke", help="synthetic-only engineering check")
    p_cache = sub.add_parser("cache", help="build one audited train/select cache")
    p_cache.add_argument("--manifest", required=True)
    p_cache.add_argument("--archive", required=True)
    p_cache.add_argument("--role", choices=("train", "selection"), required=True)
    p_cache.add_argument("--output", required=True)
    p_cache.add_argument("--library")
    p_cache.add_argument("--ffmpeg")
    p_cache.add_argument("--limit-seconds", type=float, default=3600)
    p_train = sub.add_parser("train", help="train one frozen train/select case")
    p_train.add_argument("--manifest", required=True)
    p_train.add_argument("--train-cache", required=True)
    p_train.add_argument("--selection-cache", required=True)
    p_train.add_argument("--seed", type=int, required=True)
    p_train.add_argument("--window", type=int, choices=(2, 10), required=True)
    p_train.add_argument("--updates", type=int, choices=ALLOWED_UPDATES, default=3000)
    p_train.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p_train.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.mode == "smoke":
        smoke()
    elif args.mode == "cache":
        cache(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
