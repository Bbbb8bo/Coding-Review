"""Fresh permutation audit for the standard SimVPv2-gSTA fits.

This entry point reads only the frozen public-v2 train/select bundle and the
archived 3000-update checkpoints. It never opens an assess or author-test
roster. For each dataset and seed it evaluates twenty independent sets of five
distinct non-identity prefix permutations, records the repeat-level S/C values,
and reports whether the five-percent rule is stable enough to trigger a
predeclared short-refit fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from temporal_review.public_batch import split_windows
from temporal_review.public_loader import batches, block
from temporal_review.standard_training import StandardPredictor, StandardSpec


THRESHOLD = 0.05
DRAWS = 20
REPEATS = 5
BATCH = 8


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def make_permutations(rng: np.random.Generator, batch_size: int) -> np.ndarray:
    out = np.empty((batch_size, REPEATS, 8), dtype=np.int64)
    identity = tuple(range(8))
    for index in range(batch_size):
        choices: set[tuple[int, ...]] = set()
        while len(choices) < REPEATS:
            item = tuple(int(value) for value in rng.permutation(8))
            if item != identity:
                choices.add(item)
        out[index] = np.asarray(sorted(choices), dtype=np.int64)
    return out


@torch.no_grad()
def score_clean(model: StandardPredictor, rows, pixels, device: torch.device,
                window: int) -> tuple[float, float]:
    pieces: list[np.ndarray] = []
    copy_pieces: list[np.ndarray] = []
    model.eval()
    for part, data in batches(rows, pixels, BATCH):
        names = [row["sample_id"] for row in part]
        _, x10, x2, target = split_windows(torch.from_numpy(data), names)
        history = x2 if window == 2 else x10
        prediction = model(history.to(device))
        errors = (prediction.double() - target.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
        copied = x2[:, 1:2].expand(-1, 10, -1, -1, -1)
        copy_errors = (copied.double() - target.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
        pieces.append(errors.cpu().numpy())
        copy_pieces.append(copy_errors.cpu().numpy())
    values = np.concatenate(pieces, axis=0)
    copies = np.concatenate(copy_pieces, axis=0)
    return float(values.mean()), float(copies.mean())


@torch.no_grad()
def score_shuffle(model: StandardPredictor, rows, pixels, device: torch.device,
                  rng: np.random.Generator) -> tuple[list[float], float]:
    model.eval()
    draw_values: list[list[float]] = [[] for _ in range(DRAWS)]
    copy_values: list[float] = []
    for part, data in batches(rows, pixels, BATCH):
        names = [row["sample_id"] for row in part]
        _, x10, x2, target = split_windows(torch.from_numpy(data), names)
        copied = x2[:, 1:2].expand(-1, 10, -1, -1, -1)
        copy_errors = (copied.double() - target.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
        copy_values.extend(copy_errors.cpu().numpy().mean(axis=1).tolist())
        for draw_index in range(DRAWS):
            perms = make_permutations(rng, len(part))
            expanded = []
            for index in range(len(part)):
                prefix = x10[index, :8][torch.from_numpy(perms[index])]
                suffix = x10[index, 8:10].unsqueeze(0).expand(REPEATS, -1, -1, -1, -1)
                expanded.append(torch.cat((prefix, suffix), dim=1))
            shuffled = torch.cat(expanded, dim=0)
            repeated_target = target.repeat_interleave(REPEATS, dim=0)
            prediction = model(shuffled.to(device))
            errors = (prediction.double() - repeated_target.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
            values = errors.view(len(part), REPEATS).mean(dim=1).cpu().numpy()
            draw_values[draw_index].extend(values.tolist())
    copy_mse = float(np.mean(copy_values))
    need(all(len(values) == len(rows) for values in draw_values), "draw coverage")
    return [float(np.mean(values)) for values in draw_values], copy_mse


def load_model(path: Path, dataset: str, window: int, seed: int,
               manifest_sha256: str, config_sha256: str, device: torch.device) -> StandardPredictor:
    spec = StandardSpec("simvp_v2_gsta_adapter_v1", window, seed, dataset,
                        manifest_sha256, config_sha256)
    model = StandardPredictor(spec)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    need(isinstance(payload, dict) and "model" in payload and payload.get("step") == 3000, "checkpoint")
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model


def run(data_root: Path, checkpoint_root: Path, config: Path, output: Path,
        device_name: str) -> dict:
    device = torch.device(device_name)
    need(device.type == "cuda" and torch.cuda.is_available(), "cuda unavailable")
    config_sha256 = digest(config)
    manifest = json.loads((data_root / "manifest.json").read_bytes())
    manifest_sha256 = manifest["role_manifest"]
    rows_out = []
    for dataset in ("KTH", "MovingMNIST"):
        rows, pixels = block(data_root, dataset, "select")
        for seed in (2024, 2025, 2026):
            short_path = checkpoint_root / f"g5-standard-formal-{dataset}-seed{seed}-w2" / "3000.pt"
            long_path = checkpoint_root / f"g5-standard-formal-{dataset}-seed{seed}-w10" / "3000.pt"
            short = load_model(short_path, dataset, 2, seed, manifest_sha256, config_sha256, device)
            long = load_model(long_path, dataset, 10, seed, manifest_sha256, config_sha256, device)
            short_mse, copy_mse = score_clean(short, rows, pixels, device, 2)
            long_mse, _ = score_clean(long, rows, pixels, device, 10)
            rng = np.random.default_rng(20261230 + seed + (0 if dataset == "KTH" else 100))
            shuffle_mse, shuffle_copy = score_shuffle(long, rows, pixels, device, rng)
            need(abs(copy_mse - shuffle_copy) < 1e-12, "copy mismatch")
            ratios = [(value - long_mse) / copy_mse for value in shuffle_mse]
            stable_low = min(ratios) > THRESHOLD
            stable_high = max(ratios) <= THRESHOLD
            rows_out.append({
                "dataset": dataset,
                "seed": seed,
                "select_count": len(rows),
                "short_mse": short_mse,
                "long_mse": long_mse,
                "copy_mse": copy_mse,
                "S_over_C_mean": float(np.mean(ratios)),
                "S_over_C_min": float(min(ratios)),
                "S_over_C_max": float(max(ratios)),
                "shuffle_long_frequency": float(np.mean(np.asarray(ratios) > THRESHOLD)),
                "draw_count": DRAWS,
                "repeats": REPEATS,
                "threshold": THRESHOLD,
                "fallback_triggered": not (stable_low or stable_high),
                "checkpoint_short_sha256": digest(short_path),
                "checkpoint_long_sha256": digest(long_path),
            })
    output.mkdir(parents=True, exist_ok=False)
    (output / "fresh-shuffle-standard.json").write_text(
        json.dumps({"schema": "g5_standard_fresh_shuffle_v1", "status": "ok",
                    "config_sha256": config_sha256, "data_manifest_sha256": manifest_sha256,
                    "draws": DRAWS, "repeats": REPEATS, "threshold": THRESHOLD,
                    "rows": rows_out}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"status": "ok", "output": str(output), "rows": len(rows_out),
            "config_sha256": config_sha256, "data_manifest_sha256": manifest_sha256}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    args = parser.parse_args()
    print(json.dumps(run(args.data_root, args.checkpoint_root, args.config,
                         args.output, args.device), sort_keys=True))


if __name__ == "__main__":
    main()
