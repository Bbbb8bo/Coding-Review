"""Reconstruct the paired comparison grid without any model weights or videos."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from replay_public_select import COPY, LOGS, SIZES, compute, decode_errors, load_tables, require
from replay_public_probe import BASE, CONDITIONS, PAIR_ORDER, check_binding, checked_pair, get_table
from temporal_review.paired_shift import paired_shift
from temporal_review.probe_statistics import probe_summary

DATA = ROOT / "results/public_stability_2024"
FIELDS = (["case", "step", "clip", "unit", "condition"]
          + [f"mse{i}" for i in range(1, 11)] + [f"mae{i}" for i in range(1, 11)])
ROLES = ("best", "latest", "time_best", "time_latest")
CAPS = ("1500", "3000")


def selection():
    """Rebuild every score and elapsed-time cutoff before binding probe data."""
    cases, _, _, errors = load_tables(LOGS)
    clean, labels = decode_errors(cases, errors)
    estimates = compute()["data"]
    index = {(v["dataset"], v["family"], v["window"]): v["case"] for v in cases}
    primary, source = get_table(BASE)
    offset = 0
    tables, seen, chosen, runs = {}, {}, {}, {}
    missing = set()
    for ds, family in PAIR_ORDER:
        group = ds + "/" + family
        n, _ = SIZES[ds]
        ids = [index[ds, family, w] for w in (2, 10)]
        units = np.asarray(labels[ds], dtype=np.int64)
        selected = estimates[ds]["models"][family]
        plan = [(limit, role, list(selected[limit]["selected"][role]))
                for limit in CAPS for role in ROLES]
        ref = chosen[group] = list(selected["3000"]["selected"]["best"])
        baseline = np.stack([clean[k, s] for k, s in zip(ids, ref, strict=True)], axis=1)
        mse, mae, counts = checked_pair(primary[offset:offset + n * 9], *ids, units, baseline)
        require(np.array_equal(seen.setdefault(ds, counts), counts), "unequal interventions")
        offset += n * 9
        tables[ids[0], ref[0]] = mse[:, :1], mae[:, :1]
        tables[ids[1], ref[1]] = mse[:, 1:], mae[:, 1:]
        for limit, role, steps in plan:
            require(all(0 <= s <= int(limit) for s in steps), "candidate outside budget")
            missing.update((k, s) for k, s in zip(ids, steps, strict=True) if (k, s) not in tables)
        runs[group] = dict(ids=ids, ref=ref, plan=plan, unit=units,
                           baseline=clean[next(k for k in COPY if COPY[k] == ds), 0])
    origin = json.loads((LOGS / "manifest.json").read_bytes())["return_sha256"]
    check_binding(source, origin, chosen)
    require(offset == len(primary) and len(tables) == 8 and len(missing) == 25, "selection grid")
    return cases, clean, tables, sorted(missing), runs


def check_extra(block, case, step, width, units, baseline):
    """Check both original order and numerical agreement with the training run."""
    require(width in (2, 10), "window")
    count = 1 if width == 2 else 8
    n = len(units)
    require(block.shape == (n * count, len(FIELDS)), "row count")
    x = block.reshape(n, count, len(FIELDS))
    require(np.isfinite(x).all() and x[:, :, 5:].min() >= 0 and x[:, :, 5:].max() <= 1, "error range")
    require((x[:, :, 0] == case).all() and (x[:, :, 1] == step).all(), "checkpoint")
    require((x[:, :, 2] == np.arange(n)[:, None]).all() and
            (x[:, :, 3] == units[:, None]).all(), "position or unit")
    require((x[:, :, 4] == (np.arange(count) + int(width == 10))[None, :]).all(), "intervention")
    mse, mae = x[:, :, 5:15], x[:, :, 15:25]
    require(np.all(mae**2 <= mse + 1e-12) and np.all(mse <= mae + 1e-12), "MSE and MAE")
    require(baseline.shape == (n, 10) and float(np.abs(mse[:, 0] - baseline).max()) < 2e-6, "GPU mismatch")
    return mse, mae


def read_extra(folder, cases, clean, tables, missing, runs):
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(meta["rows"] == 105562, "manifest rows")
    require(meta["training_return"] == json.loads((LOGS / "manifest.json").read_bytes())["return_sha256"],
            "training archive")
    require(meta["scope"] == "select" and meta["seed"] == 2024 and meta["conditions"] == CONDITIONS, "scope")
    for fname, base in (("clean", LOGS), ("primary", BASE)):
        require(meta[fname] == hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest(), fname)
    data = (folder / "errors.csv.gz").read_bytes()
    require(hashlib.sha256(data).hexdigest() == meta["sha256"], "error log digest")
    require(meta["checkpoints"] == [list(k) for k in missing], "supplemental keys")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as handle:
        require(handle.readline().decode("ascii").strip().split(",") == FIELDS, "columns")
        table = np.loadtxt(handle, delimiter=",", dtype=np.float64)
    require(table.shape == (105562, len(FIELDS)), "coverage")
    offset = 0
    for k, step in missing:
        case = cases[k-1]
        group = case["dataset"] + "/" + case["family"]
        unit, width = runs[group]["unit"], case["window"]
        size = len(unit) * (1 if width == 2 else 8)
        require((k, step) not in tables, "overlap")
        block = table[offset:offset + size]
        tables[k, step] = check_extra(block, k, step, width, unit, clean[k, step])
        offset += size
    require(offset == len(table) and len(tables) == 33, "unexpected data")


def group_errors(mse, units):
    """One triplet per complete independent unit, used for changes from the reference."""
    per_clip = np.stack([mse[:, 0].mean(1), mse[:, 1].mean(1), mse[:, 2:7].mean((1, 2))], axis=1)
    return {int(u): tuple(per_clip[units == u].mean(0).tolist()) for u in np.unique(units)}


def compare(candidate, reference, shift):
    a, b = candidate["conditions"]["shuffle"], reference["conditions"]["shuffle"]
    for label in ("S", "G", "D"):
        require(abs(shift[label]["change"] - (a[label] - b[label])) < 1e-12, "paired change")
    delta = a["bands"]["0.05"]["delta"]
    require(a["copy"] == b["copy"], "copy reference")
    window = 10 if a["S"] > delta else 2
    require(window == candidate["window"], "threshold")
    def direction(d):
        return int(d > 0) - int(d < 0)

    return dict(same_D_sign=direction(a["D"]) == direction(b["D"]),
                same_window=window == reference["window"], G_above_delta=a["G"] > delta,
                threshold_disagreement=(window == 10) != (a["G"] > delta),
                D_band=a["bands"]["0.05"]["D"], shifts=shift)


def replay(folder=DATA):
    cases, clean, tables, missing, runs = selection()
    read_extra(folder, cases, clean, tables, missing, runs)
    report = {}
    distinct = 0
    for group, run in runs.items():
        require([(cap, role) for cap, role, _ in run["plan"]] == [(c, r) for c in CAPS for r in ROLES],
                "ordered roles")
        labels = run["unit"]
        n = len(np.unique(labels))
        draws = np.random.default_rng(731).integers(0, n, (2000, n)).tolist()
        results, scores = {}, {}
        for _, _, step in run["plan"]:
            pair = tuple(step)
            if pair in results:
                continue
            short, long = (tables[k, s] for k, s in zip(run["ids"], pair, strict=True))
            mse, mae = (np.concatenate(parts, axis=1) for parts in zip(short, long, strict=True))
            results[pair] = probe_summary(mse, mae, run["baseline"], labels)
            scores[pair] = group_errors(mse, labels)
        distinct += len(results)
        primary = tuple(run["ref"])
        changes = {}
        for pair in results:
            change = paired_shift(scores[primary], scores[pair], draws)
            changes[pair] = compare(results[pair], results[primary], change)
        report[group] = [dict(cap=int(cap), role=role, steps=step,
                              summary=results[tuple(step)], comparison=changes[tuple(step)])
                         for cap, role, step in run["plan"]]
    require(len(report) == 4 and distinct == 27 and sum(map(len, report.values())) == 32, "pair grid")
    return report


def flat_rows(report):
    for group, rows in report.items():
        for row in rows:
            summary, c = row["summary"], row["comparison"]
            a = summary["conditions"]["shuffle"]
            d = c["shifts"]["D"]
            yield dict(group=group, cap=row["cap"], role=row["role"], short=row["steps"][0],
                       long=row["steps"][1], S=a["S"], G=a["G"], D=a["D"],
                       S_over_E2=a["relative"]["S"]["value"], G_over_E2=a["relative"]["G"]["value"],
                       D_over_E2=a["relative"]["D"]["value"], S_over_copy=a["S"]/a["copy"] if a["copy"] > 0 else None,
                       D_lo=a["intervals"]["D"][0], D_hi=a["intervals"]["D"][1], D_band=c["D_band"],
                       shift=d["change"], shift_lo=d["interval"][0], shift_hi=d["interval"][1],
                       window=summary["window"], same_window=c["same_window"], same_D_sign=c["same_D_sign"],
                       G_above_delta=c["G_above_delta"], mismatch=c["threshold_disagreement"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = replay()
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        rows = list(flat_rows(report))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
