"""Recompute threshold sensitivity and audit permutation randomization.

This script reads the frozen selection logs and the archived held-out error
logs only.  It never opens source videos, model checkpoints, or evaluation
data.  For each of the original twelve lightweight model/seed pairs it
reports the selection-set S/C and G/C signals, then applies strict
``S > threshold * C`` decisions at 0, 2, 5, and 10 percent to the archived
held-out aggregate paired errors.

The permutation audit deliberately distinguishes the original protocol from
the later KTH stability check.  The original selection file stores five
permutations per sample.  ``g5_fresh_permutation_kth.py`` instead draws one
set of five permutations per draw and reuses that set for every KTH sample.
The latter is therefore a bounded global-draw stability audit, not a
per-sample replication of the original sampler.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import replay_heldout
import replay_multiseed

RULES_PATH = ROOT / "results/public_policy/rules.json"
HELDOUT_DIR = ROOT / "results/public_heldout"
ORIGINAL_SELECTION = ROOT / "results/public_probe_multiseed/selection.csv.gz"
FRESH_DIR = ROOT / "results/public_probe_multiseed/fresh-permutation-kth-20261229"
FRESH_SCRIPT = ROOT / "tools/g5_fresh_permutation_kth.py"
THRESHOLDS = (0.0, 0.02, 0.05, 0.10)
MODEL_FAMILY = {"ConvLSTM": "convlstm", "SimVP-Lite": "simvp_lite_v1"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def frozen_rules() -> dict[tuple[str, str, int], dict]:
    payload = json.loads(RULES_PATH.read_bytes())
    need(payload.get("cap") == 3000 and payload.get("role") == "best", "rules scope")
    rows = payload.get("rules")
    need(isinstance(rows, list) and len(rows) == 12, "rules coverage")
    out = {}
    for row in rows:
        key = (row["dataset"], row["family"], int(row["seed"]))
        need(key not in out, "duplicate rules")
        need(type(row["select_S"]) is float and type(row["select_C"]) is float, "rule types")
        need(row["select_C"] > 0 and row["shuffle_window"] in (2, 10), "rule values")
        expected = 10 if row["select_S"] > 0.05 * row["select_C"] else 2
        need(expected == row["shuffle_window"], "strict primary rule")
        out[key] = row
    return out


def selection_signals() -> dict[tuple[str, str, int], dict]:
    report = replay_multiseed.replay()
    out = {}
    for row in report["rows"]:
        dataset, family = row["group"].split("/")
        key = (dataset, family, int(row["seed"]))
        need(key not in out, "duplicate selection report")
        condition = row["summary"]["conditions"]["shuffle"]
        out[key] = {
            "select_S": float(condition["S"]),
            "select_G": float(condition["G"]),
            "select_C": float(condition["copy"]),
            "select_D": float(condition["D"]),
            "steps": list(row["steps"]),
            "select_choice_2pct": int(row["decisions"]["0.02"]["S_long"] and 10 or 2),
            "select_choice_5pct": int(row["decisions"]["0.05"]["S_long"] and 10 or 2),
            "select_choice_10pct": int(row["decisions"]["0.1"]["S_long"] and 10 or 2),
        }
    need(len(out) == 12, "selection matrix")
    return out


def heldout_tables() -> tuple[dict, list[dict]]:
    # replay_heldout performs the archive manifest, checksum, shape, and
    # paired-unit validation before returning these deterministic tables.
    results, references = replay_heldout.compute(
        HELDOUT_DIR, ROOT / "results/public_policy/rules.json"
    )
    tables = replay_heldout.tabulate(results, references)
    primary = {}
    for row in tables["primary"]:
        key = (row["dataset"], MODEL_FAMILY[row["model"]], int(row["seed"]))
        need(key not in primary, "duplicate heldout primary")
        primary[key] = row
    need(len(primary) == 12, "heldout primary matrix")
    sensitivity = []
    for row in tables["sensitivity"]:
        row = dict(row)
        row["seed"] = int(row["seed"])
        row["percent"] = int(row["percent"])
        row["key"] = (row["dataset"], MODEL_FAMILY[row["model"]], row["seed"])
        sensitivity.append(row)
    need(len(sensitivity) == 36, "heldout sensitivity matrix")
    return primary, sensitivity


def original_permutation_audit() -> dict:
    fields = None
    row_hashes = []
    sample_counts = {"MovingMNIST": 0, "KTH": 0}
    per_sample_valid = True
    with gzip.open(ORIGINAL_SELECTION, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        permutation_fields = [f"p{k}_{j}" for k in range(1, 6) for j in range(8)]
        need(fields is not None and all(x in fields for x in permutation_fields), "selection columns")
        for row in reader:
            dataset = {"0": "MovingMNIST", "1": "KTH"}.get(row["dataset"], row["dataset"])
            sample_counts[dataset] = sample_counts.get(dataset, 0) + 1
            perms = []
            for k in range(1, 6):
                perm = tuple(int(row[f"p{k}_{j}"]) for j in range(8))
                per_sample_valid &= sorted(perm) == list(range(8)) and perm != tuple(range(8))
                perms.append(list(perm))
            per_sample_valid &= len({tuple(x) for x in perms}) == 5
            payload = json.dumps(perms, separators=(",", ":"), sort_keys=False).encode()
            row_hashes.append(hashlib.sha256(payload).hexdigest())
    need(per_sample_valid and len(row_hashes) == 1722, "original per-sample permutations")
    return {
        "path": str(ORIGINAL_SELECTION.relative_to(ROOT)),
        "sha256": digest(ORIGINAL_SELECTION),
        "rows": len(row_hashes),
        "rows_by_dataset": sample_counts,
        "unique_per_sample_sets": len(set(row_hashes)),
        "all_rows_have_five_distinct_nonidentity_permutations": True,
        "granularity": "per_sample",
        "interpretation": "original sampler stores a distinct five-permutation set in each selection row",
    }


def fresh_permutation_audit() -> dict:
    summary_path = FRESH_DIR / "summary.json"
    draws_path = FRESH_DIR / "draws.csv"
    payload = json.loads(summary_path.read_bytes())
    with draws_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    need(len(rows) == 60 and payload["draw_count"] == 20, "fresh draw count")
    need(payload["permutations_per_draw"] == 5 and payload["threshold"] == 0.05, "fresh protocol")
    hashes = [row["permutations_sha256"] for row in rows]
    need(len(set(hashes)) == 20, "fresh draw hashes")
    need(all(sum(x["seed"] == str(seed) for x in rows) == 20 for seed in (2024, 2025, 2026)), "fresh seed coverage")
    code = FRESH_SCRIPT.read_text(encoding="utf-8")
    need("for draw_id, permutations in enumerate(draws)" in code, "fresh draw loop")
    need("score_draw(model, frames, permutations, device)" in code, "fresh global score call")
    return {
        "path": str(FRESH_DIR.relative_to(ROOT)),
        "script": str(FRESH_SCRIPT.relative_to(ROOT)),
        "script_sha256": digest(FRESH_SCRIPT),
        "summary_sha256": digest(summary_path),
        "draws_sha256": digest(draws_path),
        "protocol": payload["protocol"],
        "draws_per_seed": 20,
        "permutations_per_draw": 5,
        "unique_draw_sets": 20,
        "granularity": "global_per_draw",
        "same_draw_set_reused_for_all_samples": True,
        "not_a_per_sample_replication": True,
        "reportability": "bounded conditional stability audit for archived KTH ConvLSTM fits; supplementary only",
        "summary": payload["summary"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = ROOT / "results/g7-margins"
    need(args.overwrite or not (output / "thresholds.csv").exists(), "choose a new g7 output directory")
    output.mkdir(parents=True, exist_ok=True)
    rules = frozen_rules()
    signals = selection_signals()
    primary, sensitivity = heldout_tables()
    sensitivity_map = {(r["key"], r["percent"]): r for r in sensitivity}
    rows = []
    for key in sorted(rules):
        dataset, family, seed = key
        rule, signal, held = rules[key], signals[key], primary[key]
        for name, value in (("select_S", signal["select_S"]), ("select_C", signal["select_C"])):
            need(abs(value - float(rule[name])) <= 1e-15, f"{name} rules mismatch")
        e2, e10 = float(held["E2"]), float(held["E10"])
        oracle = min(e2, e10)
        for pct in THRESHOLDS:
            choice = 10 if signal["select_S"] > pct * signal["select_C"] else 2
            risk = e10 if choice == 10 else e2
            regret = risk - oracle
            if pct > 0:
                archived = sensitivity_map[(key, int(round(100 * pct)))]
                need(abs(regret - float(archived["excess"])) <= 1e-12, "heldout sensitivity mismatch")
                need(choice == int(archived["window"]), "heldout choice mismatch")
            rows.append({
                "dataset": dataset, "model": {"convlstm": "ConvLSTM", "simvp_lite_v1": "SimVP-Lite"}[family],
                "seed": seed, "threshold_pct": int(round(100 * pct)),
                "select_S": signal["select_S"], "select_C": signal["select_C"],
                "select_S_over_C": signal["select_S"] / signal["select_C"],
                "select_G": signal["select_G"], "select_G_over_C": signal["select_G"] / signal["select_C"],
                "heldout_E2": e2, "heldout_E10": e10, "heldout_S": float(held["S"]),
                "heldout_G": float(held["G"]), "heldout_D": float(held["D"]),
                "choice": choice, "risk": risk, "oracle_risk": oracle, "regret": regret,
                "strict_rule": "S > threshold*C",
            })
    mode = "w" if args.overwrite else "x"
    with (output / "thresholds.csv").open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    selection_rows = [{
        "dataset": key[0], "model": {"convlstm": "ConvLSTM", "simvp_lite_v1": "SimVP-Lite"}[key[1]],
        "seed": key[2], **signals[key], "rules_sha256": digest(RULES_PATH),
    } for key in sorted(signals)]
    with (output / "selection-signals.csv").open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selection_rows[0]))
        writer.writeheader(); writer.writerows(selection_rows)
    audit = {"original": original_permutation_audit(), "fresh": fresh_permutation_audit()}
    (output / "permutation-audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "schema": "g7_threshold_margin_audit_v1",
        "rules_sha256": digest(RULES_PATH),
        "heldout_source": str(HELDOUT_DIR.relative_to(ROOT)),
        "case_count": 12, "thresholds_pct": [0, 2, 5, 10],
        "rows": len(rows), "strict_greater_than": True,
        "selection_signals_are_select_set": True,
        "heldout_errors_are_archived_aggregate_paired": True,
        "outputs": {name: digest(output / name) for name in ("thresholds.csv", "selection-signals.csv", "permutation-audit.json")},
        "permutation_audit": audit,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
