"""Rebuild tables and plots from the per-frame numeric logs, without model inputs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_review.heldout_io import batches, file_hash, require
from temporal_review.heldout_summary import components, report, unit_means
from temporal_review.kth_profiles import ACTIONS, SUBJECTS, kth_profiles


MANIFEST = "25206942c688ee214db450de2fcf148bb9a888abb44bd575b8eec56aaa67a31c"
RULES = "7e8e32b87c4650e6586e2c1c57aea0648b795523d5357eb2f6f6e01200b495ca"
MODEL_NAMES = {"convlstm": "ConvLSTM", "simvp_lite_v1": "SimVP-Lite"}


def horizons(values, units):
    """Keep the same order of reductions as the paired evaluation."""
    means = unit_means(values, units).mean(axis=0)
    return {
        name: dict(all=float(a.mean()), h1=float(a[0]), h5=float(a[4]), h10=float(a[9]))
        for name, a in zip(("mse", "mae", "ssim"), means.T, strict=True)
    }


def profiles(units, actions, mse, long_mask, window):
    # Only ordinal grouping keys are needed. The input indices were checked
    # against the sealed roster during export, before removing source labels.
    rows = [(str(i), SUBJECTS[u], ACTIONS[a]) for i, (u, a) in enumerate(zip(units, actions, strict=True))]
    values = kth_profiles(rows, rows, mse, long_mask, window)
    for kind in ("individuals", "leave_one_out"):
        values[kind] = {str(i): v for i, v in enumerate(values[kind].values(), 1)}
    return values


def compute(inputs, rules):
    require(file_hash(rules) == RULES, "selection rule file changed")
    return summarize(batches(inputs, rules, MANIFEST))


def summarize(stream):
    """Share reductions with independent reruns while preserving the archive checks."""
    results, references = {}, {}
    for rule, u, action, motion, base, x in stream:
        ds = rule["dataset"]
        tag = f"{ds}_{rule['family']}_{rule['seed']}"
        if ds not in references:
            references[ds] = {name: horizons(base[:, i], u) for i, name in enumerate(("copy", "flow"))}
        signal, scale = rule["select_S"], rule["select_C"]
        mse = x[:, :, :, 0]
        values = components(mse, base[:, :, :, 0], u, motion)
        result = report(values, signal, scale)
        window = result["window"]
        require(window == rule["shuffle_window"], "decision mismatch")
        require([c["window"] for c in result["costs"]] == rule["penalty_windows"], "cost decisions")
        require([c["window"] for c in result["sensitivity"]] == rule["sensitivity"], "decision grid")
        if ds == "KTH":
            result["kth"] = profiles(u, action, mse, motion, window)
        methods = {
            "short": x[:, 0], "long": x[:, 1], "shuffle_mean": x[:, 2:7].mean(axis=1),
            "reverse": x[:, 7], "fill": x[:, 8],
            "motion": np.where(motion[:, None, None], x[:, 1], x[:, 0]),
            "global": x[:, int(window == 10)],
        }
        result["metrics"] = {key: horizons(val, u) for key, val in methods.items()}
        p = result["point"]
        require(abs(p["S"] - p["G"] - p["D"]) <= 1e-12, "contrast identity")
        require(abs(p["global_excess"] - max(0, p["G"] if window == 2 else -p["G"])) <= 1e-12,
                "fixed-window reference")
        for label in ("copy", "flow"):
            require(abs(p[label] - references[ds][label]["mse"]["all"]) <= 1e-12, "baseline")
        result["rule"] = rule
        results[tag] = result
        print("Replayed", tag, flush=True)
    require(len(results) == 12, "incomplete matrix")
    return results, references


def tabulate(results, references):
    """Emit deterministic columns with separate raw and normalized scales."""
    names = ("primary", "effects", "metrics", "costs", "sensitivity", "practical", "KTH", "seeds")
    tables = {k: [] for k in names}
    groups = {}

    def metrics(row, values):
        for label in sorted(values):
            for measure, x in sorted(values[label].items()):
                tables["metrics"].append(dict(**row, method=label, metric=measure, **dict(sorted(x.items()))))

    for tag, obj in sorted(results.items()):
        rule = obj["rule"]
        ds, model, seed = rule["dataset"], MODEL_NAMES[rule["family"]], rule["seed"]
        row = dict(dataset=ds, model=model, seed=seed)
        point = dict(sorted(obj["point"].items()))
        scale = rule["select_C"]
        primary = dict(**row, window=obj["window"], select_S=rule["select_S"], select_C=scale,
                       short_step=rule["steps"][0], long_step=rule["steps"][1], **point)
        by_seed = dict(point)
        for key, value in point.items():
            lo, hi = obj["intervals"][key]
            tables["effects"].append(dict(**row, quantity=key, value=value, lo=lo, hi=hi))
            if key not in obj["relative"]:
                continue
            rel = obj["relative"][key]
            fields = (rel["value"], *rel["ci"]) if rel else (None, None, None)
            for suffix, x in zip(("", "_lo", "_hi"), fields, strict=True):
                primary[key + "_pct_E2" + suffix] = None if x is None else 100 * x
            if rel:
                by_seed[key + "_over_E2"] = rel["value"]
                for percent, category in enumerate(rel["bands"]):
                    tables["practical"].append(dict(**row, quantity=key, band_pct=percent, classification=category))
        for key in ("G", "global_excess", "motion_excess"):
            by_seed[key + "_over_C"] = point[key] / scale
            numbers = (point[key], *obj["intervals"][key])
            for suffix, val in zip(("", "_lo", "_hi"), numbers, strict=True):
                primary[key + "_pct_C" + suffix] = (val / scale) * 100
        tables["primary"].append(primary)
        groups.setdefault((ds, model), []).append(by_seed)
        for key in ("costs", "sensitivity"):
            tables[key].extend({**row, **dict(sorted(r.items()))} for r in obj[key])
        metrics(row, obj["metrics"])
        if ds == "KTH":
            for kind in ("individuals", "leave_one_out", "actions"):
                for label, vals in sorted(obj["kth"][kind].items()):
                    tables["KTH"].append(dict(**row, group=kind, code=label, **dict(sorted(vals.items()))))

    for ds, vals in sorted(references.items()):
        metrics(dict(dataset=ds, model="reference", seed=""), vals)
    for (ds, model), records in groups.items():
        require(len(records) == 3, "missing seed")
        for key in sorted(set.intersection(*(set(r) for r in records))):
            numbers = [r[key] for r in records]
            tables["seeds"].append(dict(dataset=ds, model=model, quantity=key,
                                        mean=float(np.mean(numbers)), sample_sd=float(np.std(numbers, ddof=1))))
    require(len(tables["metrics"]) == 264 and len(tables["KTH"]) == 144, "output coverage")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--plots", action="store_true", help="render three figures in PNG, SVG and PDF")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    if sys.flags.optimize:
        parser.error("use the standard interpreter without -O")
    result = compute(ROOT / "results/public_heldout", ROOT / "results/public_policy/rules.json")
    tables = tabulate(*result)
    args.out.mkdir(parents=True)
    index = {}
    for name, rows in tables.items():
        dest = args.out / (name + ".csv")
        with dest.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        index[name] = dict(rows=len(rows), sha256=file_hash(dest))
    if args.plots:
        import subprocess

        stem = args.out / "figures"
        tools = (("plot_window_results.py", stem / "window-effects"), ("plot_window_design.py", stem))
        for script, target in tools:
            subprocess.run([sys.executable, "-I", "-B", str(ROOT / "tools" / script),
                            str(args.out / "primary.csv"), str(target)], check=True)
    receipt = dict(inputs=MANIFEST, rules=RULES, tables=index,
                   plots={p.name: file_hash(p) for p in sorted((args.out / "figures").glob("*"))})
    with (args.out / "replay.json").open("x", encoding="utf-8") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
    print("Rebuilt", len(index), "tables and", len(receipt["plots"]), "figure files")


if __name__ == "__main__":
    main()
