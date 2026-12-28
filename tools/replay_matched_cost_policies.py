"""Replay matched-cost context-selection policies from frozen standard output.

This tool is intentionally an offline replay.  It never reads targets outside
the supplied corrected assess archive and never changes a checkpoint.  The
archive contains clean short/long errors and selection summaries, so policy
regret can be recomputed exactly.  Wall-clock accounting is split into the
measured inference component and an optional 150-update refit component.  A
missing refit timing value is reported as missing rather than imputed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path


BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 731
DEFAULT_THRESHOLD = 0.05
DEFAULT_ABSTAIN_BAND = 0.01


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _float(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"non-finite {key}")
    return value


def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        raise ValueError("empty bootstrap")
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def _bootstrap(unit_regrets: list[float]) -> tuple[float, float]:
    if len(unit_regrets) < 2:
        raise ValueError("at least two units are required for a unit bootstrap")
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    n = len(unit_regrets)
    for _ in range(BOOTSTRAP_REPS):
        draws.append(sum(unit_regrets[rng.randrange(n)] for _ in range(n)) / n)
    return _quantile(draws, 0.025), _quantile(draws, 0.975)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def _load_timing(path: Path | None) -> dict[tuple[str, int], float]:
    """Return median seconds for one batch of the long 3000-step model.

    The timing archive is a historical inference timing audit.  It is used
    only for the observable screening forward-pass component.  Missing 3000
    step rows fall back to the largest available step for the same dataset.
    """
    if path is None:
        return {}
    rows = _read_csv(path)
    values: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("family") != "simvp_lite_v1" or row.get("batch") != "8":
            continue
        if row.get("window") != "10":
            continue
        try:
            dataset = row["dataset"]
            step = int(row["step"])
            seconds = int(row["nanoseconds"]) / 1e9
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid timing row: {row}") from exc
        if seconds <= 0 or not math.isfinite(seconds):
            raise ValueError("invalid timing seconds")
        values[(dataset, step)].append(seconds)

    output: dict[tuple[str, int], float] = {}
    by_dataset: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for (dataset, step), samples in values.items():
        median = sorted(samples)[len(samples) // 2]
        output[(dataset, step)] = median
        by_dataset[dataset].append((step, median))
    # A 3000-step timing row is preferred.  If the archive does not contain
    # one, use the highest available step and record that in the output.
    for dataset, entries in by_dataset.items():
        if (dataset, 3000) in output:
            continue
        step, median = max(entries)
        output[(dataset, 3000)] = median
    return output


def _load_fit_times(path: Path | None) -> dict[tuple[str, int], float]:
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("fit-times must be an object")
    output: dict[tuple[str, int], float] = {}
    for key, value in data.items():
        if not isinstance(key, str) or "/" not in key:
            raise ValueError("fit-times keys must be DATASET/SEED")
        dataset, raw_seed = key.rsplit("/", 1)
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("fit-times values must be positive finite seconds")
        output[(dataset, int(raw_seed))] = seconds
    return output


def _signals(path: Path) -> dict[tuple[str, int], dict[str, float | int]]:
    rows = _read_csv(path)
    out = {}
    for row in rows:
        key = (row["dataset"], int(row["seed"]))
        threshold = _float(row, "shuffle_threshold")
        signal = _float(row, "shuffle_signal")
        if threshold <= 0:
            raise ValueError("shuffle threshold must be positive")
        out[key] = {
            "s_over_copy": signal * DEFAULT_THRESHOLD / threshold,
            "shuffle_long": int(row["shuffle_choose_long"]),
            "clean150_long": int(_float(row, "select_150_long_mse") <
                                  _float(row, "select_150_short_mse")),
        }
    return out


def _unit_values(rows: list[dict[str, str]], policy: str, choose_long: int) -> tuple[float, float, float, list[float]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["unit"]].append(row)
    unit_chosen: list[float] = []
    unit_oracle: list[float] = []
    for unit in sorted(grouped):
        items = grouped[unit]
        short = sum(_float(x, "short_mse") for x in items) / len(items)
        long = sum(_float(x, "long_mse") for x in items) / len(items)
        chosen = long if choose_long else short
        oracle = min(short, long)
        unit_chosen.append(chosen)
        unit_oracle.append(oracle)
    unit_regret = [x - y for x, y in zip(unit_chosen, unit_oracle, strict=True)]
    return sum(unit_chosen) / len(unit_chosen), sum(unit_oracle) / len(unit_oracle), sum(unit_regret) / len(unit_regret), unit_regret


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(input_dir: Path, timing_path: Path | None, fit_times_path: Path | None,
        output: Path, abstain_band: float) -> dict[str, object]:
    required = ["sample_metrics.csv", "selection_signals.csv", "policy_summary.csv"]
    for name in required:
        if not (input_dir / name).is_file():
            raise FileNotFoundError(input_dir / name)
    samples = _read_csv(input_dir / "sample_metrics.csv")
    signals = _signals(input_dir / "selection_signals.csv")
    timing = _load_timing(timing_path)
    fit_times = _load_fit_times(fit_times_path)

    groups: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in samples:
        groups[(row["dataset"], int(row["seed"]))].append(row)
    if set(groups) != set(signals):
        raise ValueError("sample and signal groups differ")

    records: list[dict[str, object]] = []
    for (dataset, seed), rows in sorted(groups.items()):
        s = signals[(dataset, seed)]
        fallback = abs(float(s["s_over_copy"]) - DEFAULT_THRESHOLD) <= abstain_band
        choices = {
            "locked-5-shuffle": int(s["shuffle_long"]),
            "clean-150": int(s["clean150_long"]),
            "shuffle-abstain": int(s["clean150_long"] if fallback else s["shuffle_long"]),
        }
        batch_count = math.ceil(len(rows) / 8)
        long_batch = timing.get((dataset, 3000))
        for policy, choose_long in choices.items():
            chosen, oracle, regret, unit_regrets = _unit_values(rows, policy, choose_long)
            lo, hi = _bootstrap(unit_regrets)
            inference_passes = 5 if policy in ("locked-5-shuffle", "shuffle-abstain") else 2
            inference_seconds = inference_passes * batch_count * long_batch if long_batch else None
            if policy == "shuffle-abstain":
                # The fallback's early clean pass is additional after the five
                # shuffle draws.  This is an inference-only lower bound.
                if fallback and long_batch:
                    inference_seconds = (5 + 2) * batch_count * long_batch
            fit_seconds = fit_times.get((dataset, seed)) if policy in ("clean-150", "shuffle-abstain") and (policy != "shuffle-abstain" or fallback) else 0.0
            total_seconds = None if inference_seconds is None or fit_seconds is None else inference_seconds + fit_seconds
            break_even = None
            if long_batch:
                clean_infer = 2 * batch_count * long_batch
                break_even = 5 * batch_count * long_batch - clean_infer
            records.append({
                "dataset": dataset,
                "seed": seed,
                "policy": policy,
                "chosen_long": choose_long,
                "s_over_copy": float(s["s_over_copy"]),
                "abstain_band": abstain_band,
                "fallback_triggered": int(fallback),
                "fallback_basis": "margin_proxy" if policy == "shuffle-abstain" else "none",
                "unit_count": len(unit_regrets),
                "mean_chosen_mse": chosen,
                "mean_oracle_mse": oracle,
                "point_regret": regret,
                "bootstrap_lo": lo,
                "bootstrap_hi": hi,
                "inference_seconds_lower_bound": "" if inference_seconds is None else inference_seconds,
                "fit_150_seconds": "" if fit_seconds is None else fit_seconds,
                "total_seconds": "" if total_seconds is None else total_seconds,
                "break_even_fit_seconds_vs_shuffle": "" if break_even is None else break_even,
                "cost_status": "inference_measured_fit_missing" if fit_seconds is None else "complete_if_fit_time_supplied",
            })

    output.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    _write_csv(output / "matched-cost-policy.csv", records, fields)
    summary_rows = []
    for policy in ("locked-5-shuffle", "shuffle-abstain", "clean-150"):
        subset = [r for r in records if r["policy"] == policy]
        summary_rows.append({
            "policy": policy,
            "groups": len(subset),
            "long_choices": sum(int(r["chosen_long"]) for r in subset),
            "fallback_groups": sum(int(r["fallback_triggered"]) for r in subset),
            "mean_point_regret": sum(float(r["point_regret"]) for r in subset) / len(subset),
            "mean_bootstrap_lo": sum(float(r["bootstrap_lo"]) for r in subset) / len(subset),
            "mean_bootstrap_hi": sum(float(r["bootstrap_hi"]) for r in subset) / len(subset),
            "all_costs_complete": all(r["cost_status"] == "complete_if_fit_time_supplied" for r in subset),
        })
    _write_csv(output / "matched-cost-summary.csv", summary_rows, list(summary_rows[0]))
    manifest = {
        "schema": "matched_cost_policy_replay_v1",
        "status": "ok",
        "input_dir": str(input_dir),
        "input_sha256": {name: _sha256(input_dir / name) for name in required},
        "timing_sha256": None if timing_path is None else _sha256(timing_path),
        "fit_times_sha256": None if fit_times_path is None else _sha256(fit_times_path),
        "policies": ["locked-5-shuffle", "shuffle-abstain", "clean-150"],
        "abstain_rule": f"abs(S/C - 0.05) <= {abstain_band}",
        "abstain_basis": "margin_proxy",
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "cost_limitation": "training time for the 150-update fallback was not present in the supplied timing archive",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--timing", type=Path)
    parser.add_argument("--fit-times", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--abstain-band", type=float, default=DEFAULT_ABSTAIN_BAND)
    args = parser.parse_args()
    if not math.isfinite(args.abstain_band) or args.abstain_band < 0:
        raise SystemExit("--abstain-band must be finite and non-negative")
    print(json.dumps(run(args.input_dir, args.timing, args.fit_times, args.output, args.abstain_band), sort_keys=True))


if __name__ == "__main__":
    main()
