#!/usr/bin/env python3
"""Reanalyse frozen UCF101 policy evidence for G10.

This script only reads action-level assessment CSVs and freeze manifests. It
never trains, decodes, opens a new assessment cache, or changes a checkpoint.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random
from pathlib import Path

THRESHOLDS = (0.0, 0.02, 0.05, 0.10)
SEEDS = (2024, 2025, 2026)
BOOTSTRAPS = 20000

def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_csv(path: Path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)

def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def mean(values):
    return sum(values) / len(values)

def percentile(values, q):
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lo = math.floor(x); hi = math.ceil(x)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (x - lo)

def analyse_family(family, evidence_dir: Path, freeze_path: Path):
    action_path = evidence_dir / "evaluation-metrics-action.csv"
    rows = read_csv(action_path)
    freeze = read_json(freeze_path)
    value = {}
    for row in rows:
        value[(int(row["seed"]), row["policy"], row["action"])] = float(row["mse"])
    risks = {}
    threshold_rows = []
    decisions = {int(row["seed"]): row for row in freeze["decisions"]}
    for seed in SEEDS:
        actions = sorted({row["action"] for row in rows if int(row["seed"]) == seed})
        short = [value[(seed, "always-short", action)] for action in actions]
        long = [value[(seed, "always-long", action)] for action in actions]
        diffs = [l - s for s, l in zip(short, long)]
        risks[seed] = {"short": mean(short), "long": mean(long), "diffs": diffs}
        decision = decisions[seed]
        ratios = {
            "shuffle": float(decision["shuffle_ratio"]),
            "clean": (float(decision["clean_pilot_short_mse"]) - float(decision["clean_pilot_long_mse"])) / float(decision["copy_mse"]),
        }
        for signal, ratio in ratios.items():
            for threshold in THRESHOLDS:
                selected = "long" if ratio > threshold else "short"
                selected_mse = risks[seed][selected]
                best = min(risks[seed]["short"], risks[seed]["long"])
                threshold_rows.append({
                    "family": family, "seed": seed, "signal": signal,
                    "threshold": f"{threshold:.2f}", "signal_ratio": f"{ratio:.12f}",
                    "selected_window": 10 if selected == "long" else 2,
                    "assessment_short_mse": f"{risks[seed]['short']:.12f}",
                    "assessment_long_mse": f"{risks[seed]['long']:.12f}",
                    "signed_long_minus_short": f"{mean(diffs):.12f}",
                    "selected_assessment_mse": f"{selected_mse:.12f}",
                    "fixed_window_point_regret": f"{selected_mse - best:.12f}",
                    "assessment_winner": "long" if mean(diffs) < 0 else "short" if mean(diffs) > 0 else "tie",
                    "decision_rule": "long if signal_ratio > threshold, else short",
                })
    return threshold_rows, risks, action_path, freeze_path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-evidence", type=Path, required=True)
    parser.add_argument("--original-freeze", type=Path, required=True)
    parser.add_argument("--capacity-evidence", type=Path, required=True)
    parser.add_argument("--capacity-freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    analyses = [
        analyse_family("original", args.original_evidence, args.original_freeze),
        analyse_family("capacity_matched", args.capacity_evidence, args.capacity_freeze),
    ]
    threshold_rows = [row for result in analyses for row in result[0]]
    ci_rows = []
    for family, result in zip(("original", "capacity_matched"), analyses):
        risks = result[1]
        for seed in SEEDS:
            diffs = risks[seed]["diffs"]
            rng = random.Random(100000 + seed + (0 if family == "original" else 50000))
            boot = [mean([diffs[rng.randrange(len(diffs))] for _ in diffs]) for _ in range(BOOTSTRAPS)]
            ci_rows.append({
                "family": family, "unit": "seed_action", "seed": seed,
                "n_actions": len(diffs), "point_signed_long_minus_short": f"{mean(diffs):.12f}",
                "bootstrap_lo_95": f"{percentile(boot, .025):.12f}",
                "bootstrap_hi_95": f"{percentile(boot, .975):.12f}",
                "interpretation": "conditional on fixed checkpoints and this action roster",
            })
        rng = random.Random(200000 + (0 if family == "original" else 50000))
        seed_boot = []
        for _ in range(BOOTSTRAPS):
            picked = [SEEDS[rng.randrange(len(SEEDS))] for _ in SEEDS]
            seed_boot.append(mean([mean([risks[s]["diffs"][rng.randrange(len(risks[s]["diffs"]))] for _ in risks[s]["diffs"]]) for s in picked]))
        point = mean([mean(risks[s]["diffs"]) for s in SEEDS])
        ci_rows.append({
            "family": family, "unit": "hierarchical_seed_action", "seed": "all",
            "n_actions": sum(len(risks[s]["diffs"]) for s in SEEDS),
            "point_signed_long_minus_short": f"{point:.12f}",
            "bootstrap_lo_95": f"{percentile(seed_boot, .025):.12f}",
            "bootstrap_hi_95": f"{percentile(seed_boot, .975):.12f}",
            "interpretation": "conditional, resampling seeds and actions; not a new cohort CI",
        })
    threshold_fields = list(threshold_rows[0])
    ci_fields = list(ci_rows[0])
    write_csv(args.out / "g10-threshold-scan.csv", threshold_rows, threshold_fields)
    write_csv(args.out / "g10-signed-contrast-ci.csv", ci_rows, ci_fields)
    source_info = []
    for result in analyses:
        _, _, action_path, freeze_path = result
        source_info.extend([{"path": str(action_path), "sha256": digest(action_path)}, {"path": str(freeze_path), "sha256": digest(freeze_path)}])
    manifest = {"schema": "g10_ucf_reanalysis_v1", "status": "ok", "gpu_used": False,
                "thresholds": THRESHOLDS, "bootstrap_replicates": BOOTSTRAPS,
                "source_files": source_info, "limitations": ["fixed fits", "same selection and assessment rosters", "no new cohort", "component timing only"]}
    (args.out / "g10-analysis-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "threshold_rows": len(threshold_rows), "ci_rows": len(ci_rows), "gpu_used": False}, sort_keys=True))

if __name__ == "__main__":
    main()
