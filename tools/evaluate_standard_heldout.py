"""Frozen select-to-assess evaluation for the G5 standard-model matrix.

This entry point reads the already-frozen train/select bundle to determine all
three window policies, then reads the separate F2-B assess cache exactly once.
It never tunes a threshold on assess data and writes only auditable CSV/JSON
summaries.  The result is conditional on the SimVPv2 adapter and its unequal
2-frame/10-frame parameter counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT / "repo"))

from temporal_review.standard_training import StandardPredictor, StandardSpec, FAMILY, CAPACITY_FAMILY
from temporal_review.public_loader import block, file_hash


SEEDS = (2024, 2025, 2026)
WINDOWS = (2, 10)
BATCH_SIZE = 32
BOOT = 2000


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _json_seed(dataset: str, split: str, unit: str, sample_id: str, origin: int, repeat: int) -> int:
    payload = {"rule": "g5-standard-shuffle-v1", "base_seed": 2024, "dataset": dataset,
               "split": split, "mechanism": "standard_eval", "group_id": unit,
               "sample_id": sample_id, "origin": origin, "repeat": repeat}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")


def _permutations(dataset: str, rows: list[dict]) -> np.ndarray:
    out = np.empty((len(rows), 5, 8), dtype=np.int64)
    identity = tuple(range(8))
    for i, row in enumerate(rows):
        used: set[tuple[int, ...]] = set()
        for repeat in range(1, 6):
            rng = random.Random(_json_seed(dataset, "select", row["unit"], row["sample_id"], int(row["origin"]), repeat))
            while True:
                perm = tuple(rng.sample(range(8), 8))
                if perm != identity and perm not in used:
                    used.add(perm)
                    out[i, repeat - 1] = perm
                    break
    return out


def _unit_mean(values: np.ndarray, units: list[str]) -> float:
    groups: dict[str, list[float]] = defaultdict(list)
    for value, unit in zip(values, units, strict=True):
        groups[unit].append(float(value))
    return float(np.mean([np.mean(v) for v in groups.values()]))


def _score(model: StandardPredictor, histories: np.ndarray, targets: np.ndarray, device: torch.device) -> np.ndarray:
    out: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(histories), BATCH_SIZE):
            x = torch.from_numpy(np.ascontiguousarray(histories[start:start + BATCH_SIZE])).to(device)
            y = torch.from_numpy(np.ascontiguousarray(targets[start:start + BATCH_SIZE])).to(device)
            pred = model(x)
            need(tuple(pred.shape) == tuple(y.shape), "prediction shape")
            err = (pred.double() - y.double()).square().mean((2, 3, 4)).cpu().numpy()
            out.append(err)
    return np.concatenate(out, axis=0)


def _load_case(case: dict, device: torch.device) -> tuple[StandardPredictor, dict]:
    run_dir = Path(case["run_dir"])
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    step = int(case["step"])
    rec = next(item for item in run["result"]["ready"] if int(item["step"]) == step)
    checkpoint = run_dir / f"{step:04d}.pt"
    need(file_hash(checkpoint) == rec["checkpoint_sha256"] == run["files"][checkpoint.name], f"checkpoint hash {checkpoint}")
    family = case.get("family", FAMILY)
    need(family in (FAMILY, CAPACITY_FAMILY), "case family")
    spec = StandardSpec(family, int(case["window"]), int(case["seed"]), case["dataset"],
                       run["split_manifest_sha256"], run["config_sha256"],
                       case.get("hid_t_override"))
    model = StandardPredictor(spec)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    return model, run


def _load_assess_array(root: Path, name: str) -> tuple[np.ndarray, Path]:
    compressed = root / f"{name}.npz"
    if compressed.is_file():
        archive = np.load(compressed, allow_pickle=False)
        need(set(archive.files) == {"data"}, f"assess archive {name}")
        return archive["data"], compressed
    raw = root / f"{name}.npy"
    return np.load(raw, mmap_mode="r", allow_pickle=False), raw


def _array_hash(array: np.ndarray) -> str:
    view = np.ascontiguousarray(array, dtype="<f4").view(np.uint8).reshape(-1)
    digest = hashlib.sha256()
    for start in range(0, len(view), 8 * 1024 * 1024):
        digest.update(view[start:start + 8 * 1024 * 1024])
    return digest.hexdigest()


def _select_signal(dataset: str, rows: list[dict], frames: np.ndarray, long_model: StandardPredictor,
                   device: torch.device) -> dict:
    history = np.ascontiguousarray(frames[:, :10], dtype=np.float32)
    target = np.ascontiguousarray(frames[:, 10:20], dtype=np.float32)
    short_target = np.ascontiguousarray(target)
    short_history = np.ascontiguousarray(frames[:, 8:10], dtype=np.float32)
    long_clean = _score(long_model, history, target, device).mean(axis=1)
    permutations = _permutations(dataset, rows)
    shuffled = np.empty((len(rows), 5), dtype=np.float64)
    for repeat in range(5):
        variant = history.copy()
        variant[:, :8] = history[np.arange(len(history))[:, None], permutations[:, repeat]]
        shuffled[:, repeat] = _score(long_model, variant, target, device).mean(axis=1)
    copy = np.repeat(history[:, 9:10], 10, axis=1)
    copy_mse = ((copy.astype(np.float64) - target.astype(np.float64)) ** 2).mean(axis=(1, 2, 3, 4))
    units = [str(row["unit"]) for row in rows]
    long_mean = _unit_mean(long_clean, units)
    shuffle_mean = _unit_mean(shuffled.mean(axis=1), units)
    copy_mean = _unit_mean(copy_mse, units)
    return {"long_clean": long_clean, "shuffle": shuffled, "copy": copy_mse,
            "signal": shuffle_mean - long_mean, "copy_mse": copy_mean,
            "threshold": 0.05 * copy_mean, "choose_long": bool(shuffle_mean - long_mean > 0.05 * copy_mean)}


def _bootstrap(values: list[float], seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    draws = rng.integers(0, len(array), size=(BOOT, len(array)))
    means = array[draws].mean(axis=1)
    return float(array.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def evaluate(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    if output.exists():
        raise ValueError("output exists")
    output.mkdir(parents=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda unavailable")
    manifest = json.loads(Path(args.case_manifest).read_text(encoding="utf-8"))
    binding_path = PACKAGE_ROOT / "assess-binding.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    need(binding.get("schema") == "f2b-assess-binding-v1", "assess binding schema")
    cases = manifest["cases"]
    need(len(cases) == 12, "case count")
    by_key = {(c["dataset"], int(c["seed"]), int(c["window"])): c for c in cases}
    sample_rows: list[dict] = []
    unit_rows: list[dict] = []
    policy_rows: list[dict] = []
    selection_rows: list[dict] = []
    case_records: list[dict] = []
    start = time.perf_counter()
    for dataset in ("KTH", "MovingMNIST"):
        x, x_path = _load_assess_array(Path(args.assess), f"{dataset}-x")
        y, y_path = _load_assess_array(Path(args.assess), f"{dataset}-y")
        roster_path = Path(args.assess) / f"{dataset}-roster.json"
        roster = json.loads(roster_path.read_text(encoding="utf-8"))
        need(x.shape == y.shape and x.shape[0] == len(roster) and x.shape[1:] == (10, 1, 64, 64), f"assess shape {dataset}")
        need(x.dtype == np.dtype("float32") and y.dtype == np.dtype("float32"), f"assess dtype {dataset}")
        need(float(x.min()) >= 0 and float(x.max()) <= 1 and float(y.min()) >= 0 and float(y.max()) <= 1, f"assess range {dataset}")
        for role, array in (("x", x), ("y", y)):
            expected = binding["files"][f"{dataset}-{role}"]
            need(list(array.shape) == expected["shape"] and str(array.dtype) == expected["dtype"], f"assess binding shape {dataset}-{role}")
            need(_array_hash(array) == expected["canonical_sha256"], f"assess binding pixels {dataset}-{role}")
        roster_expected = binding["files"][f"{dataset}-roster.json"]
        need(file_hash(roster_path) == roster_expected["sha256"] and roster_path.stat().st_size == roster_expected["bytes"], f"assess binding roster {dataset}")
        train_rows, train_frames = block(Path(args.data_root), dataset, "train")
        select_rows, select_frames = block(Path(args.data_root), dataset, "select")
        for seed in SEEDS:
            loaded: dict[int, tuple[StandardPredictor, dict]] = {}
            loaded_150: dict[int, tuple[StandardPredictor, dict]] = {}
            for window in WINDOWS:
                loaded[window] = _load_case(by_key[(dataset, seed, window)], device)
                loaded_150[window] = _load_case({**by_key[(dataset, seed, window)], "step": 150}, device)
            long_model, long_run = loaded[10]
            signal = _select_signal(dataset, select_rows, select_frames, long_model, device)
            short_case, long_case = by_key[(dataset, seed, 2)], by_key[(dataset, seed, 10)]
            short_run, long_run_json = loaded[2][1], loaded[10][1]
            short_best = min(short_run["result"]["ready"], key=lambda item: item["mse"])
            long_best = min(long_run_json["result"]["ready"], key=lambda item: item["mse"])
            short_150 = next(item for item in short_run["result"]["ready"] if item["step"] == 150)
            long_150 = next(item for item in long_run_json["result"]["ready"] if item["step"] == 150)
            policies = {
                "shuffle": (10 if signal["choose_long"] else 2, int(long_best["step"] if signal["choose_long"] else short_best["step"])),
                "clean_150": (10 if long_150["mse"] < short_150["mse"] else 2, 150),
                "direct_clean": (10 if long_best["mse"] < short_best["mse"] else 2, int(long_best["step"] if long_best["mse"] < short_best["mse"] else short_best["step"])),
                "oracle": (0, 0),
            }
            selection_rows.append({"dataset": dataset, "seed": seed, "shuffle_signal": signal["signal"],
                                   "shuffle_threshold": signal["threshold"], "shuffle_choose_long": int(signal["choose_long"]),
                                   "select_long_mse": long_best["mse"], "select_short_mse": short_best["mse"],
                                   "select_150_long_mse": long_150["mse"], "select_150_short_mse": short_150["mse"],
                                   "shuffle_step_if_long": long_best["step"]})
            histories = np.asarray(x, dtype=np.float32)
            targets = np.asarray(y, dtype=np.float32)
            clean_by_window = {}
            for window in WINDOWS:
                clean_by_window[window] = _score(loaded[window][0], histories[:, 8:10] if window == 2 else histories, targets, device).mean(axis=1)
            clean_by_150 = {}
            for window in WINDOWS:
                clean_by_150[window] = _score(loaded_150[window][0], histories[:, 8:10] if window == 2 else histories, targets, device).mean(axis=1)
            copy_mse = ((np.repeat(histories[:, 9:10], 10, axis=1).astype(np.float64) - targets.astype(np.float64)) ** 2).mean(axis=(1, 2, 3, 4))
            for policy, (window, step) in policies.items():
                if policy == "oracle":
                    oracle = np.minimum(clean_by_window[2], clean_by_window[10])
                    chosen = oracle
                    chosen_window = np.where(clean_by_window[10] < clean_by_window[2], 10, 2)
                elif policy == "clean_150":
                    chosen_window = np.full(len(roster), window, dtype=np.int64)
                    chosen = clean_by_150[window]
                    oracle = np.minimum(clean_by_150[2], clean_by_150[10])
                else:
                    chosen = clean_by_window[window]
                    chosen_window = np.full(len(roster), window, dtype=np.int64)
                    oracle = np.minimum(clean_by_window[2], clean_by_window[10])
                if policy == "clean_150":
                    policy_short = clean_by_150[2]
                    policy_long = clean_by_150[10]
                else:
                    policy_short = clean_by_window[2]
                    policy_long = clean_by_window[10]
                if policy == "oracle":
                    chosen_step = [int(short_best["step"]), int(long_best["step"])]
                    chosen_step_value = "oracle"
                else:
                    chosen_step_value = str(step)
                for i, row in enumerate(roster):
                    sample_rows.append({"dataset": dataset, "seed": seed, "policy": policy, "sample_id": row["id"], "unit": row["unit"],
                                        "chosen_window": int(chosen_window[i]), "chosen_step": chosen_step_value,
                                        "short_mse": float(clean_by_window[2][i]), "long_mse": float(clean_by_window[10][i]),
                                        "short_policy_mse": float(policy_short[i]), "long_policy_mse": float(policy_long[i]),
                                        "copy_mse": float(copy_mse[i]), "oracle_mse": float(oracle[i]),
                                        "chosen_mse": float(chosen[i]), "regret": float(chosen[i] - oracle[i])})
                unit_values: dict[str, list[float]] = defaultdict(list)
                unit_chosen: dict[str, list[float]] = defaultdict(list)
                unit_oracle: dict[str, list[float]] = defaultdict(list)
                for i, row in enumerate(roster):
                    unit_values[row["unit"]].append(float(chosen[i] - oracle[i]))
                    unit_chosen[row["unit"]].append(float(chosen[i]))
                    unit_oracle[row["unit"]].append(float(oracle[i]))
                unit_regrets = [float(np.mean(v)) for v in unit_values.values()]
                for unit in sorted(unit_values):
                    unit_rows.append({"dataset": dataset, "seed": seed, "policy": policy, "unit": unit,
                                      "sample_count": len(unit_values[unit]),
                                      "mean_chosen_mse": float(np.mean(unit_chosen[unit])),
                                      "mean_oracle_mse": float(np.mean(unit_oracle[unit])),
                                      "regret": float(np.mean(unit_values[unit]))})
                mean, lo, hi = _bootstrap(unit_regrets, 731 + seed + len(policy))
                policy_rows.append({"dataset": dataset, "seed": seed, "policy": policy, "sample_count": len(roster),
                                    "unit_count": len(unit_values), "mean_chosen_mse": float(np.mean(chosen)),
                                    "mean_oracle_mse": float(np.mean(oracle)), "mean_regret": mean,
                                    "unit_bootstrap_lo": lo, "unit_bootstrap_hi": hi,
                                    "chosen_long_rate": float(np.mean(chosen_window == 10)),
                                    "chosen_step": chosen_step_value})
            for model, _ in loaded.values():
                del model
            for model, _ in loaded_150.values():
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    def write_csv(name: str, rows: list[dict]) -> None:
        path = output / name
        fields = list(rows[0].keys()) if rows else []
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
    write_csv("sample_metrics.csv", sample_rows)
    write_csv("unit_metrics.csv", unit_rows)
    write_csv("policy_summary.csv", policy_rows)
    write_csv("selection_signals.csv", selection_rows)
    by_ds_policy: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in policy_rows:
        by_ds_policy[(row["dataset"], row["policy"])].append(float(row["mean_regret"]))
    boot_rows = []
    for (dataset, policy), values in sorted(by_ds_policy.items()):
        mean, lo, hi = _bootstrap(values, 991 + len(boot_rows))
        boot_rows.append({"dataset": dataset, "policy": policy, "seed_count": len(values), "mean_seed_regret": mean,
                          "seed_bootstrap_lo": lo, "seed_bootstrap_hi": hi})
    write_csv("seed_bootstrap.csv", boot_rows)
    provenance = {"schema": "g5_standard_heldout_v2", "status": "ok", "assess_only": True,
                  "data_root": str(Path(args.data_root).resolve()), "assess_root": str(Path(args.assess).resolve()),
                  "case_manifest": str(Path(args.case_manifest).resolve()), "device": str(device),
                  "assess_binding": str(binding_path.resolve()), "assess_binding_sha256": file_hash(binding_path),
                  "seeds": list(SEEDS), "windows": list(WINDOWS), "updates": 3000,
                  "shuffle_rule": "g5-standard-shuffle-v1; 5 distinct non-identity permutations of prefix frames 0..7; threshold 5% of select copy MSE",
                  "sample_metric_semantics": {
                      "short_mse": "full-best checkpoint MSE, retained for compatibility",
                      "long_mse": "full-best checkpoint MSE, retained for compatibility",
                      "short_policy_mse": "MSE for the policy's candidate short-window checkpoint",
                      "long_policy_mse": "MSE for the policy's candidate long-window checkpoint"
                  },
                  "parameter_counts": {
                      f"{dataset}/{window}": int(by_key[(dataset, 2024, window)].get("parameters", 0))
                      for dataset in ("KTH", "MovingMNIST") for window in WINDOWS
                  },
                  "elapsed_s": time.perf_counter() - start,
                  "input_file_sha256": {str(path.name): file_hash(path) for path in [
                      *[(_load_assess_array(Path(args.assess), f"{dataset}-{role}")[1]) for dataset in ("KTH", "MovingMNIST") for role in ("x", "y")],
                      Path(args.assess) / "KTH-roster.json", Path(args.assess) / "MovingMNIST-roster.json"]},
                  "input_canonical_sha256": {
                      f"{dataset}-{role}": _array_hash(_load_assess_array(Path(args.assess), f"{dataset}-{role}")[0])
                      for dataset in ("KTH", "MovingMNIST") for role in ("x", "y")
                  }}
    (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "sample_rows": len(sample_rows), "policy_rows": len(policy_rows), "output": str(output), "elapsed_s": provenance["elapsed_s"]}, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--assess", type=Path, required=True)
    parser.add_argument("--case-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
