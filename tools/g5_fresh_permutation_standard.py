"""Fresh five-shuffle audit for the standard SimVPv2-gSTA fits.

Only the frozen public-v2 ``train-select-1`` bundle and the 3,000-update
window-10 checkpoints are opened.  The independent assess/test roster is not a
valid input to this program.  Each dataset/seed receives 20 independent draw
sets, with five distinct non-identity permutations of the first eight frames
per draw.  The output is a selection-only audit that can later be joined to an
already completed assess table by dataset and seed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_review.public_batch import split_windows
from temporal_review.public_loader import block, file_hash
from temporal_review.public_models import state_hash
from temporal_review.standard_training import StandardPredictor, StandardSpec


DATASETS = ("KTH", "MovingMNIST")
SEEDS = (2024, 2025, 2026)
DRAW_COUNT = 20
PERMUTATIONS_PER_DRAW = 5
PERMUTATION_SEED = 20261229
THRESHOLD = 0.05
BATCH_SIZE = 32
PROTOCOL = "g5-standard-gsta-fresh-permutation-v1"


def require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _json_seed(dataset: str, row: dict, draw: int, repeat: int) -> int:
    payload = {"rule": PROTOCOL, "base_seed": PERMUTATION_SEED,
               "dataset": dataset, "split": "select", "unit": row["unit"],
               "sample_id": row["sample_id"], "origin": int(row["origin"]),
               "draw": draw, "repeat": repeat}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def draw_permutations(dataset: str, rows: list[dict], draw: int) -> np.ndarray:
    out = np.empty((len(rows), PERMUTATIONS_PER_DRAW, 8), dtype=np.int64)
    identity = tuple(range(8))
    for index, row in enumerate(rows):
        used: set[tuple[int, ...]] = set()
        for repeat in range(1, PERMUTATIONS_PER_DRAW + 1):
            rng = np.random.default_rng(_json_seed(dataset, row, draw, repeat))
            while True:
                candidate = tuple(int(x) for x in rng.permutation(8))
                if candidate != identity and candidate not in used:
                    used.add(candidate)
                    out[index, repeat - 1] = np.asarray(candidate, dtype=np.int64)
                    break
    return out


def unit_mean(values: np.ndarray, units: np.ndarray) -> float:
    labels = list(dict.fromkeys(str(x) for x in units))
    per_unit = []
    for label in labels:
        mask = np.asarray([str(x) == label for x in units], dtype=bool)
        per_unit.append(float(values[mask].mean()))
    require(len(per_unit) >= 2, "unit count")
    return float(np.mean(per_unit))


@torch.no_grad()
def score_clean(model: StandardPredictor, frames: np.ndarray, rows: list[dict], device: torch.device) -> tuple[float, float]:
    prediction_errors: list[np.ndarray] = []
    copy_errors: list[np.ndarray] = []
    for start in range(0, len(frames), BATCH_SIZE):
        data = np.asarray(frames[start:start + BATCH_SIZE], dtype=np.float32, order="C")
        names = [row["sample_id"] for row in rows[start:start + len(data)]]
        full = torch.from_numpy(data)
        _, x10, _, target = split_windows(full, names)
        prediction = model(x10.to(device))
        prediction_errors.append((prediction.double() - target.to(device, dtype=torch.float64)).square().mean((1, 2, 3, 4)).cpu().numpy())
        copy = full[:, 9:10].expand(-1, 10, -1, -1, -1)
        copy_errors.append((copy.double() - target.double()).square().mean((1, 2, 3, 4)).numpy())
    pred = np.concatenate(prediction_errors)
    copy = np.concatenate(copy_errors)
    return unit_mean(pred, np.asarray([row["unit"] for row in rows], dtype=object)), unit_mean(copy, np.asarray([row["unit"] for row in rows], dtype=object))


@torch.no_grad()
def score_draw(model: StandardPredictor, frames: np.ndarray, rows: list[dict], permutations: np.ndarray, device: torch.device) -> float:
    pieces: list[np.ndarray] = []
    for start in range(0, len(frames), BATCH_SIZE):
        data = np.asarray(frames[start:start + BATCH_SIZE], dtype=np.float32, order="C")
        names = [row["sample_id"] for row in rows[start:start + len(data)]]
        full = torch.from_numpy(data)
        _, x10, _, target = split_windows(full, names)
        repeat_errors = []
        for repeat in range(PERMUTATIONS_PER_DRAW):
            order = torch.from_numpy(permutations[start:start + len(data), repeat])
            variant = x10.clone()
            variant[:, :8] = x10[torch.arange(len(data))[:, None], order]
            prediction = model(variant.to(device))
            error = (prediction.double() - target.to(device, dtype=torch.float64)).square().mean((1, 2, 3, 4))
            repeat_errors.append(error.cpu().numpy())
        pieces.append(np.stack(repeat_errors, axis=1))
    values = np.concatenate(pieces, axis=0).mean(axis=1)
    return unit_mean(values, np.asarray([row["unit"] for row in rows], dtype=object))


def _run_dir(runs_root: Path, dataset: str, seed: int) -> Path:
    candidates = [
        runs_root / f"g5-standard-formal-{dataset}-seed{seed}-w10",
        runs_root / f"g5-standard-formal-{dataset}-seed{seed}-window10",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("missing run " + " or ".join(str(x) for x in candidates))


def one_case(data_root: Path, runs_root: Path, dataset: str, seed: int,
             device: torch.device) -> tuple[list[dict[str, object]], dict[str, object]]:
    run = _run_dir(runs_root, dataset, seed)
    binding = json.loads((run / "binding.json").read_text(encoding="utf-8"))
    spec = StandardSpec(**binding["spec"])
    require(spec.dataset == dataset and spec.seed == seed and spec.window == 10, "binding spec")
    checkpoint = run / "3000.pt"
    require(checkpoint.is_file(), "3000 checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(payload["step"] == 3000 and payload["binding"]["spec"] == binding["spec"], "checkpoint binding")
    model = StandardPredictor(spec)
    model.load_state_dict(payload["model"], strict=True)
    require(state_hash(model) == payload["model_sha256"], "checkpoint state")
    model.to(device).eval()
    rows, frames = block(data_root, dataset, "select")
    require(rows and len(rows) == len(frames), "selection block")
    clean_mean, copy_mean = score_clean(model, frames, rows, device)
    output: list[dict[str, object]] = []
    for draw_id in range(DRAW_COUNT):
        permutations = draw_permutations(dataset, rows, draw_id)
        shuffle_mean = score_draw(model, frames, rows, permutations, device)
        s_value = shuffle_mean - clean_mean
        output.append({
            "dataset": dataset,
            "seed": seed,
            "draw": draw_id,
            "long_step": 3000,
            "S": s_value,
            "copy_MSE": copy_mean,
            "threshold": THRESHOLD * copy_mean,
            "S_over_copy": s_value / copy_mean,
            "choice": 10 if s_value > THRESHOLD * copy_mean else 2,
            "permutations_sha256": hashlib.sha256(np.ascontiguousarray(permutations).tobytes()).hexdigest(),
            "checkpoint_sha256": file_hash(checkpoint),
            "model_sha256": payload["model_sha256"],
        })
    return output, {"dataset": dataset, "seed": seed, "selection_count": len(rows), "clean_MSE": clean_mean, "copy_MSE": copy_mean,
                    "checkpoint_sha256": file_hash(checkpoint), "model_sha256": payload["model_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    rows: list[dict[str, object]] = []
    cases: list[dict[str, object]] = []
    for dataset in DATASETS:
        for seed in SEEDS:
            part, case = one_case(args.data_root, args.runs_root, dataset, seed, device)
            rows.extend(part)
            cases.append(case)
    args.output.mkdir(parents=True, exist_ok=False)
    fields = list(rows[0])
    with (args.output / "draws.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for dataset in DATASETS:
        for seed in SEEDS:
            part = [row for row in rows if row["dataset"] == dataset and row["seed"] == seed]
            ratios = [float(row["S_over_copy"]) for row in part]
            choices = [int(row["choice"]) for row in part]
            summary.append({"dataset": dataset, "seed": seed, "draws": len(part), "long_choice_count": sum(x == 10 for x in choices),
                            "long_choice_frequency": sum(x == 10 for x in choices) / len(choices),
                            "S_over_copy_min": min(ratios), "S_over_copy_max": max(ratios), "S_over_copy_mean": float(np.mean(ratios))})
    with (args.output / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    manifest = {"schema": "g5_standard_fresh_permutation_v1", "protocol": PROTOCOL, "status": "ok",
                "datasets": list(DATASETS), "seeds": list(SEEDS), "draw_count": DRAW_COUNT,
                "permutations_per_draw": PERMUTATIONS_PER_DRAW, "permutation_seed": PERMUTATION_SEED,
                "threshold": THRESHOLD, "batch_size": BATCH_SIZE, "selection_only": True,
                "assess_opened": False, "test_opened": False, "cases": cases,
                "environment": {"python": sys.version, "torch": torch.__version__, "device": str(device),
                                "cuda": torch.version.cuda if torch.cuda.is_available() else None,
                                "pid": os.getpid()}}
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
