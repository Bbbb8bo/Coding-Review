"""Recompute the throughput-only estimates with no GPU or private data."""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from temporal_review.timing_budget import project

BASE = ROOT / "results" / "throughput"
FIELDS = ("dataset", "family", "window", "update_s", "select_s")


def verified_inputs():
    metadata = json.loads((BASE / "manifest.json").read_bytes())
    files = metadata["sha256"]
    names = [f"timing{i}.json" for i in range(1, 9)]
    if set(files) != set(names + ["environment.json", "scan.json"]):
        raise ValueError("missing or extra input")
    inputs = {}
    for name in files:
        content = (BASE / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != files[name]:
            raise ValueError(f"bad digest for {name}")
        inputs[name] = json.loads(content)
    initial, order = {}, {}
    rows = []
    for name in names:
        item = inputs[name]
        ds, family = item["dataset"], item["family"]
        expected = {"MovingMNIST": (65, 9, 1), "KTH": (1657, 208, 1)}[ds]
        if tuple(item[k] for k in ("windows", "batches", "tail")) != expected:
            raise ValueError(f"selection coverage for {name}")
        if len(item["warmup_s"]) != 5 or len(item["probe_s"]) != (5 if item["window"] == 10 else 0):
            raise ValueError(f"timing components for {name}")
        if initial.setdefault((ds, family), item["init_sha256"]) != item["init_sha256"]:
            raise ValueError(f"paired initialization for {name}")
        fingerprints = item["train_ids"], item["select_ids"]
        if order.setdefault(ds, fingerprints) != fingerprints:
            raise ValueError(f"sample order for {name}")
        rows.append({key: item[key] for key in FIELDS})
    return rows, metadata["price_per_hour_cny"]


def main():
    rows, price = verified_inputs()
    estimates = {(steps, seeds): project(rows, steps, seeds, price)
                 for steps in (1500, 3000) for seeds in (1, 3)}
    print("Dataset      family           T  mean update ms   selection s")
    for r in rows:
        ms = statistics.fmean(r["update_s"]) * 1000
        print(f"{r['dataset']:12} {r['family']:14} {r['window']:3} {ms:15.3f} {r['select_s']:13.4f}")
    for (steps, seeds), p in estimates.items():
        print(f"{steps} steps, {seeds} seed(s): {p['seconds']:.2f} s "
              f"({p['seconds_low']:.2f} to {p['seconds_high']:.2f}), {p['cny']:.4f} CNY")


if __name__ == "__main__":
    main()
