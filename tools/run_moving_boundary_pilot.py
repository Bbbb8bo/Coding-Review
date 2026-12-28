"""Run a small, auditable Moving-MNIST boundary-by-speed pilot.

The pilot reads only the MNIST training IDX files supplied on the command
line. It creates matched source pairs and motion states, renders the four
linear/bounce by 1x/2x conditions, and optionally trains the existing audited
SimVPv2-gSTA adapter on each training condition. No author-test or public
assessment path is accepted by this entry point.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_review import mnist_io
from temporal_review.moving_mnist import SourceImage
from temporal_review.moving_mnist_boundary import (
    BOUNDARIES,
    SPEEDS,
    BoundaryScene,
    render_scene,
    trajectory,
)
from temporal_review.public_loader import pixel_hash


FAMILY = "simvp_v2_gsta_adapter_v1"
BATCH_SIZE = 8


PROTOCOL = "G5-moving-boundary-speed-pilot-v1"
CONDITIONS = tuple(f"{boundary}-{speed}x" for boundary in BOUNDARIES for speed in SPEEDS)


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_pair(images: mnist_io.IdxImages, labels: mnist_io.IdxLabels, index: int) -> tuple[SourceImage, SourceImage]:
    indices = (index * 2, index * 2 + 1)
    result = []
    for raw_index in indices:
        raw = images.image(raw_index)
        result.append(SourceImage(
            digest_bytes(raw), labels.label(raw_index), raw_index, (raw_index,),
            (labels.label(raw_index),), "train", raw,
        ))
    return tuple(result)  # type: ignore[return-value]


def matched_scene(sources: tuple[SourceImage, SourceImage], *, scene_id: str, seed: int, boundary: str, speed: int) -> BoundaryScene:
    rng = random.Random(seed)
    values = (-6, -3, -2, -1, 1, 2, 3, 6)
    for _ in range(10000):
        starts = tuple((rng.randrange(40, 105), rng.randrange(40, 105)) for _ in range(2))
        velocities = tuple((rng.choice(values), rng.choice(values)) for _ in range(2))
        try:
            tracks = tuple(trajectory(start, velocity, boundary=boundary, speed=speed)
                           for start, velocity in zip(starts, velocities, strict=True))
        except ValueError:
            continue
        if tracks[0] != tracks[1]:
            return BoundaryScene(scene_id, boundary, speed, sources, starts, velocities, tracks)
    raise ValueError("could not construct matched scene")


def build_condition(condition: str, *, role: str, count: int, source_offset: int, images, labels, seed: int) -> tuple[list[dict], np.ndarray]:
    boundary, speed_text = condition.rsplit("-", 1)
    speed = int(speed_text[:-1])
    rows: list[dict] = []
    clips: list[np.ndarray] = []
    for index in range(count):
        pair = source_pair(images, labels, source_offset + index)
        scene = matched_scene(pair, scene_id=f"{condition}-{index:04d}", seed=seed + index, boundary=boundary, speed=speed)
        clip = render_scene(scene)
        clips.append(clip)
        rows.append({
            "sample_id": f"{condition}-{role}-{index:04d}",
            "position": index,
            "unit": f"unit-{index % 4}",
            "boundary": boundary,
            "speed": speed,
            "source_sha256": pixel_hash(clip),
            "protected_tail_sha256": pixel_hash(clip[8:10]),
            "target_sha256": pixel_hash(clip[10:]),
        })
    return rows, np.stack(clips).astype(np.float32, copy=False)


def train_order(size: int, updates: int) -> list[int]:
    if size < BATCH_SIZE or size % BATCH_SIZE:
        raise ValueError("train count must be a positive multiple of batch size")
    return [(step * BATCH_SIZE + j) % size for step in range(updates) for j in range(BATCH_SIZE)]


def draw_probe_permutations(seed: int) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    identity = tuple(range(8))
    chosen: set[tuple[int, ...]] = set()
    while len(chosen) < 5:
        value = tuple(int(x) for x in rng.permutation(8))
        if value != identity:
            chosen.add(value)
    return [list(value) for value in sorted(chosen)]


def unit_mean(values: np.ndarray, rows: list[dict]) -> float:
    groups: dict[str, list[float]] = {}
    for value, row in zip(values, rows, strict=True):
        groups.setdefault(str(row["unit"]), []).append(float(value))
    return float(np.mean([np.mean(items) for items in groups.values()]))


def copy_mse(rows: list[dict], pixels: np.ndarray) -> float:
    target = pixels[:, 10:20]
    copied = np.repeat(pixels[:, 9:10], 10, axis=1)
    values = (copied - target).astype(np.float64).square().mean((1, 2, 3, 4))
    return unit_mean(values, rows)


def shuffle_signal(model, rows: list[dict], pixels: np.ndarray, device: "torch.device", permutations: list[list[int]]) -> tuple[float, float]:
    """Return unit-averaged shuffle damage and copy MSE for a long model."""
    import torch
    from temporal_review.public_batch import split_windows
    from temporal_review.standard_training import _score
    values: list[float] = []
    batch = 8
    target_copy = copy_mse(rows, pixels)
    with torch.no_grad():
        for start in range(0, len(rows), batch):
            data = torch.from_numpy(np.asarray(pixels[start : start + batch], dtype=np.float32, order="C"))
            _, x10, _, target = split_windows(data, [row["sample_id"] for row in rows[start : start + batch]])
            variants = [x10[:, :8][:, perm].clone() for perm in permutations]
            stacked = torch.cat([torch.cat((prefix, x10[:, 8:10]), dim=1) for prefix in variants], dim=0)
            prediction = model(stacked.to(device))
            target_rep = target.to(device).repeat(len(permutations), 1, 1, 1, 1)
            per_clip = (prediction.double() - target_rep.double()).square().mean((1, 2, 3, 4))
            values.extend(per_clip.reshape(len(permutations), len(data)).mean(0).cpu().tolist())
    clean = _score(model, (rows, pixels), device)[1]
    return float(unit_mean(np.asarray(values, dtype=np.float64), rows) - clean), target_copy


def run(args: argparse.Namespace) -> dict:
    if args.updates <= 0 or args.updates % args.interval:
        raise ValueError("updates must be a positive multiple of interval")
    if args.interval <= 0:
        raise ValueError("interval")
    images, labels = mnist_io.load_mnist_train(args.images, args.labels, expected_count=60000)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "protocol": PROTOCOL, "seed": args.seed, "train_count": args.train_count,
        "select_count": args.select_count, "test_count": args.test_count,
        "updates": args.updates, "conditions": list(CONDITIONS),
        "model_family": FAMILY, "windows": [2, 10], "batch_size": BATCH_SIZE,
        "interval": args.interval,
    }
    config_sha256 = digest_bytes(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
    conditions: dict[str, dict[str, tuple[list[dict], np.ndarray]]] = {}
    for index, condition in enumerate(CONDITIONS):
        train = build_condition(condition, role="train", count=args.train_count, source_offset=index * 64,
                                images=images, labels=labels, seed=args.seed + 1000 * index)
        select = build_condition(condition, role="select", count=args.select_count, source_offset=1024 + index * 64,
                                 images=images, labels=labels, seed=args.seed + 2000 * index)
        test = build_condition(condition, role="test", count=args.test_count, source_offset=2048 + index * 64,
                               images=images, labels=labels, seed=args.seed + 3000 * index)
        conditions[condition] = {"train": train, "select": select, "test": test}
    manifest_sha256 = digest_bytes(json.dumps({k: [len(v["train"][0]), len(v["select"][0]), len(v["test"][0])] for k, v in conditions.items()}, sort_keys=True).encode())
    if args.mode == "geometry":
        return {"status": "ok", "mode": "geometry", "protocol": PROTOCOL,
                "config_sha256": config_sha256, "manifest_sha256": manifest_sha256,
                "conditions": {k: {role: len(v[role][0]) for role in ("train", "select", "test")} for k, v in conditions.items()}}

    import torch
    from temporal_review.standard_training import StandardPredictor, StandardSpec, _score, train_case
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda unavailable")
    results: list[dict] = []
    policies: list[dict] = []
    started = time.perf_counter()
    for train_condition in CONDITIONS:
        train_rows, train_pixels = conditions[train_condition]["train"]
        select_rows, select_pixels = conditions[train_condition]["select"]
        order = train_order(len(train_rows), args.updates)
        fitted: dict[int, tuple[object, float]] = {}
        for window in (2, 10):
            run_dir = output / f"train-{train_condition}-window{window}"
            spec = StandardSpec(FAMILY, window, args.seed, "MovingMNIST", manifest_sha256, config_sha256)
            train_record = train_case(spec, (train_rows, train_pixels), (select_rows, select_pixels), order,
                                      run_dir, device, interval=args.interval, checkpoint_mode="compact")
            checkpoint = torch.load(run_dir / f"{args.updates:04d}.pt", map_location="cpu", weights_only=False)
            model = StandardPredictor(spec).to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            select_mse = _score(model, (select_rows, select_pixels), device)[1]
            fitted[window] = (model, select_mse)
            for test_condition in CONDITIONS:
                errors, mse = _score(model, conditions[test_condition]["test"], device)
                results.append({"train_condition": train_condition, "test_condition": test_condition,
                                "window": window, "seed": args.seed, "mse": mse,
                                "per_clip_mse_mean": float(errors.mean()),
                                "checkpoint_sha256": digest_bytes((run_dir / f"{args.updates:04d}.pt").read_bytes())})
        long_model, long_select = fitted[10]
        shuffle_s, select_copy = shuffle_signal(long_model, select_rows, select_pixels, device,
                                                draw_probe_permutations(args.seed + 20261229))
        direct_choice = 2 if fitted[2][1] <= fitted[10][1] else 10
        shuffle_choice = 10 if shuffle_s > 0.05 * select_copy else 2
        test_by_condition = {
            test_condition: {row["window"]: float(row["mse"])
                             for row in results if row["train_condition"] == train_condition
                             and row["test_condition"] == test_condition}
            for test_condition in CONDITIONS
        }
        policy_rows = []
        for test_condition, values in test_by_condition.items():
            oracle = min(values[2], values[10])
            policy_rows.append({
                "test_condition": test_condition,
                "oracle_mse": oracle,
                "direct_mse": values[direct_choice],
                "shuffle_mse": values[shuffle_choice],
                "direct_regret": values[direct_choice] - oracle,
                "shuffle_regret": values[shuffle_choice] - oracle,
            })
        policies.append({
            "train_condition": train_condition,
            "select_mse_window2": fitted[2][1],
            "select_mse_window10": fitted[10][1],
            "select_copy_mse": select_copy,
            "shuffle_S": shuffle_s,
            "shuffle_S_over_copy": shuffle_s / select_copy,
            "direct_choice": direct_choice,
            "shuffle_choice": shuffle_choice,
            "test_policy_rows": policy_rows,
        })
    report = {"status": "ok", "mode": "train", "protocol": PROTOCOL,
              "config": config, "config_sha256": config_sha256, "manifest_sha256": manifest_sha256,
              "results": results, "policies": policies, "elapsed_s": time.perf_counter() - started}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("geometry", "train"), default="geometry")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--train-count", type=int, default=16)
    parser.add_argument("--select-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=8)
    parser.add_argument("--updates", type=int, default=150)
    parser.add_argument("--interval", type=int, default=150)
    args = parser.parse_args()
    print(json.dumps(run(args), sort_keys=True))


if __name__ == "__main__":
    main()
