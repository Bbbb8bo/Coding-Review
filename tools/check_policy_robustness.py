"""Numerical checks for paired resampling on the frozen development error table."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import replay_independent as replay
from temporal_review.multiseed import POLICIES, require


def bands(limits):
    """Classify each closed interval against 0% through 20% of short-window MSE."""
    lo, hi = limits
    require(np.isfinite(limits).all() and lo <= hi, "interval")
    out = []
    for k in range(21):
        delta = k / 100
        if -delta <= lo and hi <= delta:
            out.append("inside")
        elif lo > delta:
            out.append("positive")
        elif hi < -delta:
            out.append("negative")
        else:
            out.append("uncertain")
    return out


def evaluate(unit_mse, draws):
    """Use frequencies of complete units. The best fixed comparator can change in each draw."""
    v = np.asarray(unit_mse)
    d = np.asarray(draws)
    require(v.ndim == 2 and v.shape[1] == 4 and 2 <= len(v) and
            np.all((v >= 0) & (v <= 1)), "unit means")
    n = len(v)
    require(d.ndim == 2 and d.shape[1] == n and len(d) and d.dtype.kind in "iu"
            and np.all((0 <= d) & (d < n)), "draws")
    weights = np.array([np.bincount(row, minlength=n) for row in d], dtype=float) / n
    y = weights @ v
    best = np.minimum(y[:, 0], y[:, 1])

    def bounds(x):
        return np.percentile(x, [2.5, 97.5], method="linear").tolist()

    def contrast(x):
        out = dict(interval=bounds(x), relative=None)
        if np.min(y[:, 0]) > 1e-12 and v[:, 0].mean() > 1e-12:
            limits = bounds(x / y[:, 0])
            out["relative"] = dict(interval=limits, bands=bands(limits))
        return out

    return dict(gain=contrast(y[:, 0] - y[:, 1]),
                **{k: contrast(y[:, j] - best) for j, k in enumerate(POLICIES)})


def unit_table(block, j, rule):
    units, _, motion, (mse, _, _) = replay.decode(block, j, rule)
    columns = mse.mean(2)
    short, long = columns.T
    all_policies = [short, long, columns[:, int(rule.window() == 10)],
                    np.where(motion > rule.threshold, long, short)]
    counts = np.bincount(units)
    require(np.all(counts > 0), "missing unit")
    return np.stack([np.bincount(units, weights=x) / counts for x in all_policies], axis=1)


def compare(expected, actual):
    require((expected["relative"] is None) == (actual["relative"] is None), "relative denominator")
    a = [expected["interval"]]
    b = [actual["interval"]]
    if expected["relative"] is not None:
        a.append(expected["relative"]["interval"])
        b.append(actual["relative"]["interval"])
        require(expected["relative"]["bands"] == actual["relative"]["bands"], "practical bands")
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def verify():
    data = replay.load_table(replay.DATA)
    summary = replay.replay()
    cursor, errors, checks = 0, [], []
    for j, (row, rule) in enumerate(zip(summary["rows"], replay.rules(), strict=True)):
        n = 2 * replay.SIZES[rule.dataset][0]
        units = unit_table(data[cursor:cursor+n], j, rule)
        cursor += n
        m = row["metrics"]
        original = dict(gain=m["gain"])
        for key in POLICIES:
            v = m["policies"][key]
            original[key] = dict(interval=v["excess_interval"], relative=v["relative_excess"])
        size = len(units)
        draws = np.random.default_rng(731).integers(0, size, (2000, size))
        sampled = evaluate(units, draws)
        errors.extend(compare(original[k], sampled[k]) for k in sampled)
        scenarios = {}
        # Reuse the same two reductions for the decision and the comparator.
        # A selected best fixed window must have exactly zero excess.
        fixed = units[:, :2].mean(axis=0)
        gain = float(fixed[0] - fixed[1])
        for p in (2, 5, 10):
            w = rule.window(p)
            error = fixed[int(w == 10)] - min(fixed)
            different = bool((w == 10) != (gain > p / 100 * rule.copy))
            ref = m["sensitivity"][str(p)]
            require(w == ref["window"] and ref["disagreement"] == different
                    and abs(ref["excess"] - error) < 1e-12, "threshold")
            scenarios[str(p)] = dict(window=w, disagreement=different, excess=float(error))
        block = dict(group=row["group"], seed=row["seed"], sampled=sampled, scenarios=scenarios)
        if rule.dataset == "KTH":
            # Post-hoc numerical sensitivity only. Keep the original 2,000 draws as primary.
            require(size == 4, "KTH units")
            enumeration = evaluate(units, list(itertools.product(range(4), repeat=4)))
            block["all_256"] = enumeration
            block["changed_bands"] = {k: [p for p in range(21)
                if sampled[k]["relative"]["bands"][p] != enumeration[k]["relative"]["bands"][p]]
                for k in sampled}
            block["lower_excess_over_C"] = {
                k: z["shuffle"]["interval"][0] / rule.copy
                for k, z in (("sampled", sampled), ("all_256", enumeration))}
        checks.append(block)
    require(cursor == len(data) and len(errors) == 60 and max(errors) < 1e-12, "paired replay")
    return dict(comparisons=len(errors), max_error=max(errors), rows=checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    result = verify()
    if args.json:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return
    print("Paired contrasts", result["comparisons"], "max absolute error", result["max_error"])
    for row in result["rows"]:
        if "all_256" in row:
            print(row["group"], row["seed"], row["lower_excess_over_C"], row["changed_bands"])


if __name__ == "__main__":
    main()
