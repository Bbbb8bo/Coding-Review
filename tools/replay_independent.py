"""Reconstruct the independent development results from anonymous numerical errors."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_review.policy_evaluation import Rule, assign, score
from temporal_review.multiseed import ACTIONS, POLICIES, SEEDS, require

DATA = ROOT / "results/public_independent"
RULES = ROOT / "results/public_policy/rules.json"
RULES_SHA = "7e8e32b87c4650e6586e2c1c57aea0648b795523d5357eb2f6f6e01200b495ca"
SIZES = {"MovingMNIST": (63, 63), "KTH": (1634, 4)}
FILE = "paired_errors.csv.gz"
METRICS = ("mse", "mae", "ssim")
COLUMNS = ["case", "clip", "unit", "action", "motion", "window", "update"]
COLUMNS += [f"{key}_{i}" for key in METRICS for i in range(1, 11)]
TOTAL = 2 * 2 * len(SEEDS) * sum(n for n, _ in SIZES.values())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rules():
    require(sha(RULES) == RULES_SHA, "frozen rules")
    items = json.loads(RULES.read_bytes())["rules"]
    return [Rule.from_record(r) for r in items]


def load_table(folder):
    info = json.loads((folder / "manifest.json").read_bytes())
    require(info["scope"] == "independent development" and info["rows"] == TOTAL
            and info["rules_sha256"] == RULES_SHA, "scope")
    path = folder / FILE
    require(info["file"] == FILE and sha(path) == info["sha256"], "table digest")
    with gzip.open(path, "rt", encoding="ascii") as src:
        require(src.readline().rstrip("\n") == ",".join(COLUMNS), "header")
        data = np.loadtxt(src, delimiter=",", dtype=np.float64, comments=None)
    require(data.shape == (TOTAL, len(COLUMNS)) and np.isfinite(data).all(), "table shape")
    return data


def decode(block, index, rule):
    """Validate complete clip pairs before casting any labels or computing scores."""
    n, count = SIZES[rule.dataset]
    require(block.shape == (2*n, len(COLUMNS)), "case rows")
    short, long = block[::2], block[1::2]
    require(np.all(block[:, 0] == index) and np.array_equal(short[:, 1], np.arange(n))
            and np.array_equal(short[:, :5], long[:, :5]), "clip order")
    require(np.all(short[:, 5:7] == (2, rule.steps[0]))
            and np.all(long[:, 5:7] == (10, rule.steps[1])), "checkpoint order")
    require(np.array_equal(np.unique(short[:, 2]), np.arange(count)), "unit labels")
    units = short[:, 2].astype(np.int64)
    actions = None
    if rule.dataset == "KTH":
        for u in range(count):
            require(np.array_equal(np.unique(short[units == u, 3]), np.arange(len(ACTIONS))),
                    "action coverage")
        actions = short[:, 3].astype(np.int64)
    else:
        require(np.all(short[:, 3] == -1), "unexpected action")
    errors = [np.ascontiguousarray(block[:, i:i+10]).reshape(n, 2, 10)
              for i in (7, 17, 27)]
    return units, actions, short[:, 4], errors


def seed_statistics(rows):
    """Each training seed receives equal weight on the same assessment units."""
    groups = {}
    for row in rows:
        r = row["metrics"]
        relative = r["gain"]["relative"]
        stats = dict(G=r["gain"]["value"], G_over_E2=None if relative is None else relative["value"])
        for policy in POLICIES:
            for key in ("risk", "excess", "long_rate", "mae", "ssim", "minus_short", "minus_long"):
                stats[policy + "_" + key] = r["policies"][policy][key]
        group = groups.setdefault(row["group"], {})
        require(row["seed"] not in group, "duplicate seed")
        group[row["seed"]] = stats
    require(len(groups) == 4, "groups")
    result = {}
    for name, block in groups.items():
        require(set(block) == set(SEEDS), "seeds")
        result[name] = {}
        for key in block[SEEDS[0]]:
            x = [block[s][key] for s in SEEDS]
            result[name][key] = None if None in x else dict(
                mean=statistics.fmean(x), sample_sd=statistics.stdev(x))
    return result


def replay(folder=DATA):
    frozen = rules()
    data = load_table(folder)
    output, identity = [], {}
    cursor = 0
    for j, rule in enumerate(frozen):
        ds = rule.dataset
        n = SIZES[ds][0]
        block = data[cursor:cursor+2*n]
        cursor += 2*n
        units, actions, motion, values = decode(block, j, rule)
        metadata = block[::2, 1:5]
        require(np.array_equal(metadata, identity.setdefault(ds, metadata)), "shared clips")
        ids = tuple(f"{ds}-{k}" for k in range(n))
        choice = assign(rule, ids, motion)
        report = score(choice, choice.digest(), ids, units, values[0], mae=values[1],
                       ssim=values[2], actions=actions)
        # The release uses ordinals in place of the internal assignment identifiers.
        del report["assignment"]
        output.append(dict(group=ds + "/" + rule.family, seed=rule.seed,
                           steps=list(rule.steps), metrics=report))
    require(cursor == len(data) and len(output) == 12, "incomplete grid")
    return dict(scope="independent development", video_forwards=cursor,
                rows=output, statistics=seed_statistics(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include intervals, strata and cost curves")
    if parser.parse_args().json:
        print(json.dumps(replay(), sort_keys=True, allow_nan=False))
        return
    report = replay()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["group", "seed", "step2", "step10", "shuffle_window", "G", "G_over_E2",
                     "threshold_disagreement", *[f"{p}_mse" for p in POLICIES],
                     "shuffle_excess", "motion_excess", "motion_long_rate"])
    for row in report["rows"]:
        m = row["metrics"]
        p = m["policies"]
        relative = m["gain"]["relative"]
        writer.writerow([row["group"], row["seed"], *row["steps"], m["window"], m["gain"]["value"],
                         None if relative is None else relative["value"], m["sensitivity"]["5"]["disagreement"],
                         *[p[k]["risk"] for k in POLICIES], p["shuffle"]["excess"],
                         p["motion"]["excess"], p["motion"]["long_rate"]])


if __name__ == "__main__":
    main()
