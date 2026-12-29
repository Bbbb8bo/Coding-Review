"""Evaluate frozen G5 SimVPv2 fits on a genuinely untouched KTH roster."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repo"))
from temporal_review.public_loader import block
from temporal_review.standard_training import StandardPredictor, StandardSpec

SEEDS = (2024, 2025, 2026)
WINDOWS = (2, 10)
BATCH = 32
BOOT = 2000


def require(value: bool, field: str) -> None:
    if not value:
        raise ValueError(field)


def digest(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unit_means(values: np.ndarray, units: list[str]) -> np.ndarray:
    groups: dict[str, list[float]] = defaultdict(list)
    for value, unit in zip(values, units, strict=True):
        groups[str(unit)].append(float(value))
    return np.asarray([np.mean(groups[key]) for key in sorted(groups)], dtype=np.float64)


def unit_mean(values: np.ndarray, units: list[str]) -> float:
    return float(np.mean(unit_means(values, units)))


def bootstrap(values: np.ndarray, units: list[str], seed: int) -> dict[str, object]:
    per = unit_means(values, units)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(per), size=(BOOT, len(per)))
    means = per[draws].mean(axis=1)
    return {"estimate": float(per.mean()), "lo": float(np.quantile(means, .025)),
            "hi": float(np.quantile(means, .975)), "units": int(len(per)),
            "seed": int(seed), "replicates": BOOT}


@torch.no_grad()
def score(model: torch.nn.Module, frames: np.ndarray, window: int, device: torch.device) -> np.ndarray:
    history = frames[:, 8:10] if window == 2 else frames[:, :10]
    target = frames[:, 10:]
    out: list[np.ndarray] = []
    model.eval()
    for start in range(0, len(frames), BATCH):
        x = torch.from_numpy(np.ascontiguousarray(history[start:start + BATCH])).to(device)
        y = torch.from_numpy(np.ascontiguousarray(target[start:start + BATCH])).to(device)
        pred = model(x)
        require(tuple(pred.shape) == tuple(y.shape), "prediction shape")
        out.append((pred.double() - y.double()).square().mean((1, 2, 3, 4)).cpu().numpy())
    return np.concatenate(out)


def load_model(run_dir: Path, step: int, device: torch.device) -> tuple[torch.nn.Module, dict]:
    binding = json.loads((run_dir / "binding.json").read_bytes())
    spec = StandardSpec(**binding["spec"])
    model = StandardPredictor(spec)
    checkpoint = run_dir / f"{step:04d}.pt"
    require(checkpoint.is_file(), str(checkpoint))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    require(int(payload.get("step", -1)) == step, "checkpoint step")
    model.load_state_dict(payload["model"], strict=True)
    model = model.to(device).eval()
    return model, {"run_dir": str(run_dir), "checkpoint": str(checkpoint),
                   "checkpoint_sha256": digest(checkpoint), "model_sha256": payload.get("model_sha256"),
                   "step": step, "spec": binding["spec"]}


def permutation_seed(row: dict, repeat: int) -> int:
    value = {"rule": "g6-kth-untouched-shuffle-v1", "sample_id": row["sample_id"],
             "unit": row["unit"], "repeat": repeat, "base_seed": 20261229}
    return int.from_bytes(hashlib.sha256(canon(value).encode()).digest()[:8], "big")


def shuffle_scores(model: torch.nn.Module, frames: np.ndarray, rows: list[dict], device: torch.device) -> np.ndarray:
    history, target = frames[:, :10].copy(), frames[:, 10:]
    all_repeats: list[np.ndarray] = []
    for repeat in range(1, 6):
        variant = history.copy()
        for index, row in enumerate(rows):
            order = list(range(8))
            rng = random.Random(permutation_seed(row, repeat))
            while True:
                candidate = rng.sample(range(8), 8)
                if candidate != list(range(8)):
                    order = candidate
                    break
            variant[index, :8] = history[index, order]
        full = np.concatenate([variant, target], axis=1)
        all_repeats.append(score(model, full, 10, device))
    return np.stack(all_repeats, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fresh-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    require(not args.output.exists(), "output exists")
    device = torch.device(args.device)
    require(device.type != "cuda" or torch.cuda.is_available(), "cuda unavailable")
    cache = args.fresh_root / "cache"
    frames = np.load(cache / "frames.npy", mmap_mode="r", allow_pickle=False)
    rows = [json.loads(line) for line in (cache / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line]
    require(len(rows) == len(frames) and tuple(frames.shape[1:]) == (20, 1, 64, 64), "fresh cache shape")
    fresh_meta = json.loads((cache / "metadata.json").read_bytes())
    select_rows, select_frames = block(args.data_root, "KTH", "select")
    select_frames = np.asarray(select_frames, dtype=np.float32)
    units = [str(row["unit"]) for row in rows]
    select_units = [str(row["unit"]) for row in select_rows]
    model_info: dict[str, dict] = {}
    models: dict[tuple[int, int], torch.nn.Module] = {}
    decisions: list[dict] = []
    result_rows: list[dict] = []
    start_time = time.perf_counter()
    for seed in SEEDS:
        root = args.runs_root
        short3000, short3000_info = load_model(root / f"g5-standard-formal-KTH-seed{seed}-w2", 3000, device)
        long3000, long3000_info = load_model(root / f"g5-standard-formal-KTH-seed{seed}-w10", 3000, device)
        short150, short150_info = load_model(root / f"g5-standard-formal-KTH-seed{seed}-w2", 150, device)
        long150, long150_info = load_model(root / f"g5-standard-formal-KTH-seed{seed}-w10", 150, device)
        models[seed, 2], models[seed, 10] = short3000, long3000
        model_info[f"{seed}-w2-3000"] = short3000_info
        model_info[f"{seed}-w10-3000"] = long3000_info
        model_info[f"{seed}-w2-150"] = short150_info
        model_info[f"{seed}-w10-150"] = long150_info
        clean = score(long3000, select_frames, 10, device)
        shuffled = shuffle_scores(long3000, select_frames, select_rows, device).mean(axis=1)
        copy_target = select_frames[:, 10:]
        copy = np.repeat(select_frames[:, 9:10], 10, axis=1)
        copy_mse = (copy.astype(np.float64) - copy_target.astype(np.float64)).square().mean((1, 2, 3, 4))
        signal = unit_mean(shuffled, select_units) - unit_mean(clean, select_units)
        threshold = .05 * unit_mean(copy_mse, select_units)
        clean150_short = score(short150, select_frames, 2, device)
        clean150_long = score(long150, select_frames, 10, device)
        clean150_window = 2 if unit_mean(clean150_short, select_units) < unit_mean(clean150_long, select_units) else 10
        direct_short = score(short3000, select_frames, 2, device)
        direct_long = score(long3000, select_frames, 10, device)
        direct_window = 2 if unit_mean(direct_short, select_units) < unit_mean(direct_long, select_units) else 10
        decisions.append({"seed": seed, "shuffle_signal": float(signal), "shuffle_threshold_5pct": float(threshold),
                          "shuffle_choice_5pct": 10 if signal > threshold else 2,
                          "clean150_choice": clean150_window, "direct_clean_choice": direct_window,
                          "select_units": sorted(set(select_units)), "fresh_units": sorted(set(units))})
        errors = {window: score(models[seed, window], np.asarray(frames), window, device) for window in WINDOWS}
        oracle = np.minimum(errors[2], errors[10])
        fixed = min(unit_mean(errors[2], units), unit_mean(errors[10], units))
        for policy, window in (("locked-5-shuffle", 10 if signal > threshold else 2),
                               ("clean-150", clean150_window), ("direct-clean", direct_window), ("always-long", 10)):
            values = errors[window]
            mse = unit_mean(values, units)
            result_rows.append({"dataset": "KTH", "seed": seed, "policy": policy, "window": window,
                                "mse": mse, "fixed_window_oracle_mse": fixed,
                                "aggregate_point_regret": mse - fixed,
                                "per_sample_oracle_regret": float(np.mean(values - oracle)),
                                "bootstrap_mse_by_unit": bootstrap(values, units, seed),
                                "row_count": len(rows), "unit_count": len(set(units))})
    args.output.mkdir(parents=True)
    (args.output / "fresh-cache-metadata.json").write_text(json.dumps(fresh_meta, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.output / "decisions.json").write_text(json.dumps(decisions, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.output / "model-manifest.json").write_text(json.dumps(model_info, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(result_rows, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    fields = ["dataset", "seed", "policy", "window", "mse", "fixed_window_oracle_mse", "aggregate_point_regret", "per_sample_oracle_regret", "row_count", "unit_count"]
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in result_rows: writer.writerow({key: row[key] for key in fields})
    summary = {"schema": "g6-kth-untouched-eval-v1", "status": "ok", "people": sorted(set(units)),
               "row_count": len(rows), "unit_count": len(set(units)), "decisions": decisions,
               "metrics": result_rows, "cache_frames_sha256": digest(cache / "frames.npy"),
               "cache_rows_sha256": digest(cache / "rows.jsonl"), "elapsed_s": time.perf_counter() - start_time}
    (args.output / "summary.json").write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "output": str(args.output), "rows": len(rows), "units": sorted(set(units)), "elapsed_s": summary["elapsed_s"]}, sort_keys=True))


if __name__ == "__main__":
    main()
