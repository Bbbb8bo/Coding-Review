from __future__ import annotations
import argparse, hashlib, json, random, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "repo"))
from temporal_review.public_loader import block, file_hash
from temporal_review.public_schedule import training_order
from temporal_review.standard_training import StandardPredictor, StandardSpec, FAMILY, train_case

BS = 32
BOOT = 2000

def need(condition, field):
    if not condition:
        raise ValueError(field)

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def unit_mean(values, units):
    groups = defaultdict(list)
    for value, unit in zip(values, units, strict=True):
        groups[str(unit)].append(float(value))
    return float(np.mean([np.mean(v) for v in groups.values()]))

def bootstrap(values, seed):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(array), size=(BOOT, len(array)))
    means = array[draw].mean(axis=1)
    return [float(array.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))]

def score(model, frames, window, device):
    history = frames[:, 8:10] if window == 2 else frames[:, :10]
    target = frames[:, 10:]
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(frames), BS):
            x = torch.from_numpy(np.ascontiguousarray(history[start:start + BS])).to(device)
            y = torch.from_numpy(np.ascontiguousarray(target[start:start + BS])).to(device)
            prediction = model(x)
            need(tuple(prediction.shape) == tuple(y.shape), "prediction shape")
            out.append((prediction.double() - y.double()).square().mean((2, 3, 4)).cpu().numpy())
    return np.concatenate(out, axis=0)

def load_model(path, seed, window, device):
    run = json.loads((path / "run.json").read_text())
    spec = StandardSpec(FAMILY, window, seed, "KTH", run["split_manifest_sha256"], run["config_sha256"])
    model = StandardPredictor(spec)
    checkpoint = path / "3000.pt"
    need(checkpoint.is_file(), str(checkpoint))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval(), run

def load_checkpoint(path, seed, window, step, device):
    run = json.loads((path / "run.json").read_text())
    spec = StandardSpec(FAMILY, window, seed, "KTH", run["split_manifest_sha256"], run["config_sha256"])
    model = StandardPredictor(spec)
    checkpoint = path / f"{step:04d}.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval(), run

def shuffle_seed(row, repeat):
    payload = {"rule": "g5-standard-shuffle-v1", "base_seed": 2024, "dataset": "KTH",
               "split": "select", "group_id": row["unit"], "sample_id": row["sample_id"],
               "origin": int(row.get("origin", 9)), "repeat": repeat}
    return int.from_bytes(hashlib.sha256(canonical(payload)).digest()[:8], "big")

def permutations(rows):
    all_rows = []
    for row in rows:
        used, row_perms = set(), []
        for repeat in range(1, 6):
            rng = random.Random(shuffle_seed(row, repeat))
            while True:
                permutation = tuple(rng.sample(range(8), 8))
                if permutation != tuple(range(8)) and permutation not in used:
                    used.add(permutation)
                    row_perms.append(permutation)
                    break
        all_rows.append(row_perms)
    return np.asarray(all_rows, dtype=np.int64)

def ensure_pilot(data_root, runs_root, train, select, seed, device):
    out = runs_root / f"pilot25-seed{seed}-w2"
    if out.exists():
        return json.loads((out / "run.json").read_text())
    meta = json.loads((Path(data_root) / "manifest.json").read_bytes())
    spec = StandardSpec(FAMILY, 2, seed, "KTH", meta["role_manifest"], hashlib.sha256(b"G5-review-round2-v2").hexdigest())
    order = training_order("KTH", seed)[:25 * 8]
    started = time.perf_counter()
    result = train_case(spec, train, select, order, out, device, interval=25, checkpoint_mode="compact")
    payload = {"schema": "g5_review2_pilot25_v1", "status": "ok", "seed": seed,
               "window": 2, "updates": 25,
               "split_manifest_sha256": result["binding"]["spec"]["manifest_sha256"],
               "config_sha256": result["binding"]["spec"]["config_sha256"],
               "elapsed_s": time.perf_counter() - started, "result": result}
    (out / "run.json").write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return payload

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--test-cache", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    need(not output.exists(), "output exists")
    output.mkdir(parents=True)
    device = torch.device(args.device)
    need(device.type != "cuda" or torch.cuda.is_available(), "cuda unavailable")
    train = block(args.data_root, "KTH", "train")
    select = block(args.data_root, "KTH", "select")
    train_rows, train_frames = train
    select_rows, select_frames = select
    train_frames = np.asarray(train_frames)
    select_frames = np.asarray(select_frames)
    models, pilots, decisions = {}, {}, []
    started = time.perf_counter()
    for seed in (2024, 2025, 2026):
        for window in (2, 10):
            run_dir = args.runs_root / f"g5-standard-formal-KTH-seed{seed}-w{window}"
            models[seed, window], _ = load_model(run_dir, seed, window, device)
        pilot_dir = args.runs_root / f"g5-standard-formal-KTH-seed{seed}-w2"
        pilots[seed] = ensure_pilot(args.data_root, args.runs_root, train, select, seed, device)
        long_model = models[seed, 10]
        clean_start = time.perf_counter()
        clean_long = score(long_model, select_frames, 10, device).mean(axis=1)
        clean_seconds = time.perf_counter() - clean_start
        perms = permutations(select_rows)
        history, target = select_frames[:, :10], select_frames[:, 10:]
        shuffle_values = []
        shuffle_start = time.perf_counter()
        for repeat in range(5):
            variant = history.copy()
            variant[:, :8] = history[np.arange(len(history))[:, None], perms[:, repeat]]
            shuffle_values.append(score(long_model, np.concatenate([variant, target], axis=1), 10, device).mean(axis=1))
        shuffle_seconds = time.perf_counter() - shuffle_start
        shuffled = np.stack(shuffle_values, axis=1)
        copy = np.repeat(select_frames[:, 9:10], 10, axis=1)
        copy_mse = ((copy.astype(np.float64) - target.astype(np.float64)) ** 2).mean((1, 2, 3, 4))
        units = [row["unit"] for row in select_rows]
        signal = unit_mean(shuffled.mean(axis=1), units) - unit_mean(clean_long, units)
        threshold = .05 * unit_mean(copy_mse, units)
        pilot_model, pilot_run = load_checkpoint(args.runs_root / f"pilot25-seed{seed}-w2", seed, 2, 25, device)
        pilot_start = time.perf_counter()
        pilot_short = score(pilot_model, select_frames, 2, device).mean(axis=1)
        pilot_select_seconds = time.perf_counter() - pilot_start
        clean25_window = 2 if unit_mean(pilot_short, units) < unit_mean(clean_long, units) else 10
        clean25_wall_clock_feasible = pilot_run.get("elapsed_s", 0.0) + pilot_select_seconds <= (shuffle_seconds + clean_seconds) * 1.05
        decisions.append({"seed": seed, "shuffle_signal": signal, "shuffle_threshold": threshold,
                          "shuffle_choose_window": 10 if signal > threshold else 2,
                          "clean25_choose_window": clean25_window,
                          "shuffle_screen_s": shuffle_seconds + clean_seconds,
                          "clean25_screen_s": float(pilot_run.get("elapsed_s", 0.0)) + pilot_select_seconds,
                          "clean25_wall_clock_feasible": bool(clean25_wall_clock_feasible),
                          "pilot_updates": 25, "select_long_mse": unit_mean(clean_long, units),
                          "select_pilot_short_mse": unit_mean(pilot_short, units)})
    # This file is the protocol boundary. The test cache is read only below it.
    (output / "freeze.json").write_text(json.dumps({"schema": "g5_review2_freeze_v1", "status": "ok",
        "decisions": decisions, "test_cache_opened_after_freeze": True}, sort_keys=True, separators=(",", ":")))
    test_rows = [json.loads(line) for line in (args.test_cache / "rows.jsonl").read_text().splitlines()]
    test_frames = np.load(args.test_cache / "frames.npy", mmap_mode="r", allow_pickle=False)
    need(len(test_rows) == len(test_frames) > 0, "test cache")
    units = [row["unit"] for row in test_rows]
    rows = []
    for decision in decisions:
        seed = decision["seed"]
        errors = {window: score(models[seed, window], test_frames, window, device) for window in (2, 10)}
        oracle = np.minimum(errors[2], errors[10])
        for policy, window in (("locked-5-shuffle", decision["shuffle_choose_window"]),
                               ("clean-25-pilot", decision["clean25_choose_window"]),
                               ("always-long", 10)):
            values = errors[window].mean(axis=1)
            oracle_values = oracle.mean(axis=1)
            person_values = [float(values[np.asarray([u == p for u in units])].mean()) for p in sorted(set(units))]
            rows.append({"seed": seed, "policy": policy, "budget": "matched-update", "window": window,
                         "mse": unit_mean(values, units),
                         "aggregate_point_regret": unit_mean(values, units) - unit_mean(np.minimum(errors[2].mean(axis=1), errors[10].mean(axis=1)), units),
                         "per_sample_oracle_regret": float(np.mean(values - oracle_values)),
                         "bootstrap_mse_by_person": bootstrap(person_values, seed),
                         "step_mse": [float(v) for v in errors[window].mean(axis=0)],
                         "screen_s": decision["shuffle_screen_s"] if policy == "locked-5-shuffle" else decision["clean25_screen_s"] if policy == "clean-25-pilot" else 0.0})
            if policy in ("locked-5-shuffle", "clean-25-pilot"):
                feasible = policy == "locked-5-shuffle" or bool(decision["clean25_wall_clock_feasible"])
                rows.append({"seed": seed, "policy": policy, "budget": "matched-wall-clock", "window": window,
                             "mse": unit_mean(values, units),
                             "aggregate_point_regret": unit_mean(values, units) - unit_mean(np.minimum(errors[2].mean(axis=1), errors[10].mean(axis=1)), units),
                             "per_sample_oracle_regret": float(np.mean(values - oracle_values)),
                             "bootstrap_mse_by_person": bootstrap(person_values, seed),
                             "step_mse": [float(v) for v in errors[window].mean(axis=0)],
                             "screen_s": decision["shuffle_screen_s"] if policy == "locked-5-shuffle" else decision["clean25_screen_s"],
                             "wall_clock_rule": "pilot total <= shuffle total + 5%",
                             "feasible": feasible,
                             "status": "ok" if feasible else "infeasible"})
    summary = {"schema": "g5_review2_policy_summary_v1", "status": "ok", "roster_rows": len(test_rows),
               "roster_units": sorted(set(units)), "decisions": decisions, "rows": rows,
               "elapsed_s": time.perf_counter() - started}
    (output / "policy_summary.json").write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")))
    print(json.dumps({"status": "ok", "roster_rows": len(test_rows), "policy_rows": len(rows), "output": str(output)}, sort_keys=True))

if __name__ == "__main__":
    main()
