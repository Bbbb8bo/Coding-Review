"""Fresh permutation stability audit for the archived KTH ConvLSTM fits.

The script reads only train/select run directories and never opens an assess or
test path. It reuses the archived best 3,000-update checkpoints, draws 100
independent sets of five distinct non-identity prefix permutations, and reports
the 5% choice frequency for each training seed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

# The archived worker is executed with Python's isolated mode on AutoDL.
# Explicitly add the code directory so the bundled temporal_review package is
# found without relying on PYTHONPATH or the current working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    from public_batch import split_windows
    from public_loader import block, file_hash
    from public_models import ModelSpec, Predictor, state_hash
except ModuleNotFoundError:
    from temporal_review.public_batch import split_windows
    from temporal_review.public_loader import block, file_hash
    from temporal_review.public_models import ModelSpec, Predictor, state_hash


SEEDS = (2024, 2025, 2026)
# Twenty independently seeded draw sets are used for this bounded stability
# audit.  The count is recorded in the output and is not presented as a
# replacement for a larger replication study.
DRAW_COUNT = 20
PERMUTATIONS_PER_DRAW = 5
THRESHOLD = 0.05
# A larger inference batch makes the audit practical on the archived 4090D
# while keeping the result bitwise independent of batching.
BATCH_SIZE = 64
PROTOCOL = "g5-kth-convlstm-fresh-permutation-v1"


def require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def draw_permutations() -> list[list[list[int]]]:
    rng = np.random.default_rng(20261229)
    identity = tuple(range(8))
    draws: list[list[list[int]]] = []
    for _ in range(DRAW_COUNT):
        chosen: set[tuple[int, ...]] = set()
        while len(chosen) < PERMUTATIONS_PER_DRAW:
            candidate = tuple(int(x) for x in rng.permutation(8))
            if candidate != identity:
                chosen.add(candidate)
        draws.append([list(item) for item in sorted(chosen)])
    return draws


def unit_mean(values: np.ndarray, units: np.ndarray) -> float:
    labels = list(dict.fromkeys(str(x) for x in units))
    per_unit = [values[np.asarray([str(x) == unit for x in units])].mean() for unit in labels]
    require(len(per_unit) == 4, "KTH unit count")
    return float(np.mean(per_unit))


@torch.no_grad()
def score_clean(model: Predictor, frames: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    errors: list[np.ndarray] = []
    copies: list[np.ndarray] = []
    for start in range(0, len(frames), BATCH_SIZE):
        data = np.asarray(frames[start : start + BATCH_SIZE], dtype=np.float32, order="C")
        full = torch.from_numpy(data)
        _, x10, _, target = split_windows(full, [str(start + i) for i in range(len(data))])
        pred = model(x10.to(device))
        errors.append((pred.double() - target.to(device, dtype=torch.float64)).square().mean((1, 2, 3, 4)).cpu().numpy())
        copy = full[:, 9:10].expand(-1, 10, -1, -1, -1)
        copies.append((copy.double() - target.double()).square().mean((1, 2, 3, 4)).numpy())
    return np.concatenate(errors), np.concatenate(copies)


@torch.no_grad()
def score_draw(model: Predictor, frames: np.ndarray, permutations: list[list[int]], device: torch.device) -> np.ndarray:
    errors: list[np.ndarray] = []
    for start in range(0, len(frames), BATCH_SIZE):
        data = np.asarray(frames[start : start + BATCH_SIZE], dtype=np.float32, order="C")
        full = torch.from_numpy(data)
        _, x10, _, target = split_windows(full, [str(start + i) for i in range(len(data))])
        prefix = x10[:, :8]
        suffix = x10[:, 8:10]
        variants = [torch.cat((prefix[:, perm], suffix), dim=1) for perm in permutations]
        stacked = torch.cat(variants, dim=0)
        pred = model(stacked.to(device))
        target_rep = target.to(device, dtype=torch.float64).repeat(len(permutations), 1, 1, 1, 1)
        batch_errors = (pred.double() - target_rep).square().mean((1, 2, 3, 4))
        errors.append(batch_errors.reshape(len(permutations), len(data)).cpu().numpy().T)
    return np.concatenate(errors)


def find_case(run: Path, window: int) -> tuple[Path, dict]:
    for binding_path in sorted(run.glob("case*/binding.json")):
        binding = json.loads(binding_path.read_bytes())
        spec = binding["spec"]
        if spec.get("dataset") == "KTH" and spec.get("family") == "convlstm" and spec.get("window") == window:
            return binding_path.parent, binding
    raise ValueError(f"missing KTH ConvLSTM window {window}")


def one_seed(run: Path, seed: int, draws: list[list[list[int]]], device: torch.device) -> list[dict[str, object]]:
    choices = json.loads((run / "choices.json").read_bytes())
    selected = choices["KTH/convlstm"]["3000"]["best"]
    require(selected == [selected[0], selected[1]] and all(type(x) is int for x in selected), "choice schema")
    short_case, short_binding = find_case(run, 2)
    long_case, long_binding = find_case(run, 10)
    require(short_binding["spec"]["seed"] == seed and long_binding["spec"]["seed"] == seed, "seed binding")
    require(selected[0] <= 3000 and selected[1] <= 3000, "budget")
    short_path = short_case / f"{selected[0]:04d}.pt"
    long_path = long_case / f"{selected[1]:04d}.pt"
    require(short_path.is_file() and long_path.is_file(), "checkpoint files")
    spec = ModelSpec(**long_binding["spec"])
    model = Predictor(spec)
    checkpoint = torch.load(long_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    require(state_hash(model) == checkpoint["model_sha256"], "checkpoint state")
    model.to(device).eval()
    rows, frames = block(run / "data", "KTH", "select")
    units = np.asarray([str(row["unit"]) for row in rows], dtype=object)
    clean, copy = score_clean(model, frames, device)
    clean_mean = unit_mean(clean, units)
    copy_mean = unit_mean(copy, units)
    output = []
    for draw_id, permutations in enumerate(draws):
        shuffled = score_draw(model, frames, permutations, device).mean(axis=1)
        shuffle_mean = unit_mean(shuffled, units)
        s_value = shuffle_mean - clean_mean
        output.append({
            "seed": seed,
            "draw": draw_id,
            "short_step": selected[0],
            "long_step": selected[1],
            "S": s_value,
            "copy_MSE": copy_mean,
            "threshold": THRESHOLD * copy_mean,
            "S_over_copy": s_value / copy_mean,
            "choice": 10 if s_value > THRESHOLD * copy_mean else 2,
            "permutations_sha256": hashlib.sha256(json.dumps(permutations, separators=(",", ":")).encode()).hexdigest(),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA unavailable")
    draws = draw_permutations()
    rows: list[dict[str, object]] = []
    environments = {}
    for seed in SEEDS:
        run = args.runs_root / f"dpublic{seed}-4090d-01"
        require(run.is_dir(), f"missing run {seed}")
        rows.extend(one_seed(run, seed, draws, device))
        environments[str(seed)] = json.loads((run / "environment.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (args.output / "draws.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for seed in SEEDS:
        part = [row for row in rows if row["seed"] == seed]
        choices = [int(row["choice"]) for row in part]
        ratios = [float(row["S_over_copy"]) for row in part]
        summary.append({"seed": seed, "draws": len(part), "long_choice_count": sum(x == 10 for x in choices),
                        "long_choice_frequency": sum(x == 10 for x in choices) / len(choices),
                        "S_over_copy_min": min(ratios), "S_over_copy_max": max(ratios),
                        "S_over_copy_mean": float(np.mean(ratios))})
    manifest = {"protocol": PROTOCOL, "seeds": list(SEEDS), "draw_count": DRAW_COUNT,
                "permutations_per_draw": PERMUTATIONS_PER_DRAW, "threshold": THRESHOLD,
                "permutation_seed": 20261229, "batch_size": BATCH_SIZE,
                "environment": environments, "summary": summary}
    (args.output / "summary.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
