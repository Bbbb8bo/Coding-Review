"""Rebuild selection effects and policy costs using numeric logs only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import replay_budget_probe as prior
from probe_sensitivity import sensitivity
from replay_public_select import (COPY, MANIFEST_HASHES, SIZES, compute, decode_errors, load_tables,
                                  read_table, require)
from temporal_review.multiseed import (ACTIONS, POLICIES, SEEDS, pair_report, predictions,
                                       seed_statistics)
from temporal_review.paired_shift import paired_shift

DATA = ROOT / "results/public_probe_multiseed"
CONTEXT = (["dataset", "clip", "unit", "action", "motion"]
           + [f"p{k}_{j}" for k in range(1, 6) for j in range(8)]
           + [f"changed{k}" for k in range(1, 8)])
MOTION = ["dataset", "position", "motion"]
MAIN = ("3000", "best")
NUMBERS = {2025: (31, 23, 145525), 2026: (36, 29, 153583)}
# Each part covers disjoint checkpoints. The same base manifest applies to all seeds.
PINS = {
    "context": "96d2826661b1bcfe99f0e75081bc6a504471c389c5f4052088f45cc66cc8a1fe",
    "primary_2025": "e0839f4019fd7269c7b19886669e1ab7135559ba31bface1cfbc773112737ee4",
    "primary_2026": "6466e8085df6a55191dfd8f21278599fbbcd0eff08f8c0b6acda90f75f517c9b",
    "secondary_2025": "34e7341a28a68d241479250deaa2b6feb4c577f933c5c2f969525ac1f2bbae5f",
    "secondary_2026": "8956596b080d1b11e89b7e2b5552a4f94ae1f346fdf37ba433b6ec62e99e8926",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder, part):
    path = folder / (part + ".json")
    require(part in PINS and digest(path) == PINS[part], part + " manifest")
    info = json.loads(path.read_bytes())
    require(info["scope"] == "select" and info["permutation_base"] == 2024
            and info["conditions"] == prior.CONDITIONS, "scope")
    require(info["clean"] == {str(s): h for s, h in MANIFEST_HASHES.items()}, "clean sources")
    require(info["anchor"] == [digest(p / "manifest.json") for p in (prior.BASE, prior.DATA)],
            "anchor sources")
    return info


def context_rows(select, train, code, units, expected_threshold):
    n = len(units)
    require(select.shape == (n, len(CONTEXT)) and np.all(select[:, 0] == code)
            and np.array_equal(select[:, 1], np.arange(n))
            and np.array_equal(select[:, 2], units), "selection context")
    require(train.shape == (len(train), 3) and np.all(train[:, 0] == code)
            and np.array_equal(train[:, 1], np.arange(len(train))), "training motion order")
    for signal in (train[:, 2], select[:, 4]):
        require(np.all((signal >= 0) & (signal <= 1)), "motion")
    threshold = float(np.median(train[:, 2]))
    require(threshold == expected_threshold, "training median")
    acts = select[:, 3].astype(int)
    require(np.array_equal(acts, select[:, 3]) and
            (np.all(acts == -1) if code == 0 else set(acts) == set(range(len(ACTIONS)))), "action")
    perms = select[:, 5:45].reshape(n, 5, 8)
    require(np.all(np.sort(perms, axis=2) == np.arange(8))
            and np.all(np.any(perms != np.arange(8), axis=2)), "permutation")
    for j in range(1, 5):
        require(np.all(np.any(perms[:, j, None] != perms[:, :j], axis=2)), "duplicate permutation")
    changes = select[:, 45:]
    require(np.array_equal(changes, np.floor(changes)) and changes.min() >= 0
            and changes.max() <= 8*64*64, "pixel changes")
    return dict(motion_long=select[:, 4] > threshold, actions=acts if code else None,
                changes=changes, units=units, threshold=threshold)


def context(folder, runs):
    meta = manifest(folder, "context")
    require(meta["actions"] == list(ACTIONS), "action mapping")
    tables = meta["files"]
    a = read_table(folder, tables, "selection", 1722, ",".join(CONTEXT))
    b = read_table(folder, tables, "training_motion", 3927, ",".join(MOTION))
    old, _ = prior.get_table(prior.BASE)
    out = {}
    i = j = pos = 0
    for code, (ds, count) in enumerate((("MovingMNIST", 512), ("KTH", 3415))):
        n = SIZES[ds][0]
        units = runs[ds + "/convlstm"]["unit"]
        c = out[ds] = context_rows(a[i:i+n], b[j:j+count], code, units, meta["thresholds"][ds])
        for family in ("convlstm", "simvp_lite_v1"):
            require(np.array_equal(runs[ds + "/" + family]["unit"], units), "anchor units")
            require(np.array_equal(old[pos:pos+9*n, 5].reshape(n, 9)[:, 2:], c["changes"]),
                    "anchor counts")
            pos += n * 9
        i += n
        j += count
    require((i, j, pos) == (len(a), len(b), len(old)), "context extent")
    return out


def grid(seed):
    """Select each window again, including availability at the common clock cutoff."""
    base = ROOT / f"results/public_select_{seed}"
    cases, _, _, errors = load_tables(base, seed=seed)
    clean, labels = decode_errors(cases, errors)
    estimates = compute(base, seed=seed)["data"]
    ids = {(r["dataset"], r["family"], r["window"]): r["case"] for r in cases}
    runs, required, main = {}, set(), set()
    for ds, family in prior.PAIR_ORDER:
        cfg = estimates[ds]["models"][family]
        case = [ids[ds, family, w] for w in (2, 10)]
        plan = [(cap, role, list(cfg[cap]["selected"][role])) for cap in prior.CAPS for role in prior.ROLES]
        for cap, role, steps in plan:
            require(all(t <= int(cap) for t in steps), "updates")
            required.update(zip(case, steps, strict=True))
            if (cap, role) == MAIN:
                main.update(zip(case, steps, strict=True))
        runs[ds + "/" + family] = dict(ids=case, ref=list(cfg["3000"]["selected"]["best"]),
            plan=plan, unit=np.asarray(labels[ds], dtype=int),
            baseline=clean[next(k for k in COPY if COPY[k] == ds), 0])
    require(len(main) == 8 and len(required) == NUMBERS[seed][0], "weights")
    return cases, clean, runs, sorted(main), sorted(required - main)


def load_seed(folder, seed, all_roles):
    cases, clean, runs, primary, extra = grid(seed)
    tables = {}
    total = 0
    for kind, keys in (("primary", primary), ("secondary", extra)):
        if kind == "secondary" and not all_roles:
            break
        tag = f"{kind}_{seed}"
        info = manifest(folder, tag)
        origin = ROOT / f"results/public_select_{seed}/manifest.json"
        require(info["training_return"] == json.loads(origin.read_bytes())["return_sha256"],
                "training archive")
        require(info["seed"] == seed and info["kind"] == kind and
                info["checkpoints"] == [list(k) for k in keys], "weight binding")
        require(info["context"] == PINS["context"], "context digest")
        expected = 30996 if kind == "primary" else NUMBERS[seed][2] - 30996
        data = read_table(folder, info["files"], tag, expected, ",".join(prior.FIELDS))
        i = 0
        for k, step in keys:
            job = cases[k-1]
            ds, w = job["dataset"], job["window"]
            units = runs[ds + "/" + job["family"]]["unit"]
            n = len(units) * (1 if w == 2 else 8)
            require((k, step) not in tables, "duplicate checkpoint")
            tables[k, step] = prior.check_extra(data[i:i+n], k, step, w, units, clean[k, step])
            i += n
        require(i == len(data), "extra rows")
        total += i
    require(total == (NUMBERS[seed][2] if all_roles else 30996), "coverage")
    return tables, runs


def collect(seed, tables, runs, ctx, anchor, all_roles):
    rows = []
    for group, run in runs.items():
        ds = group.split("/")[0]
        info = ctx[ds]
        u = run["unit"]
        require(np.array_equal(u, info["units"]) and
                np.array_equal(run["baseline"], anchor[group]["baseline"]), "cross-seed identity")
        n = len(np.unique(u))
        draws = np.random.default_rng(731).integers(0, n, (2000, n)).tolist()
        reports, scores, shifts = {}, {}, {}
        for cap, role, steps in run["plan"]:
            if not all_roles and (cap, role) != MAIN:
                continue
            pair = tuple(steps)
            if pair not in reports:
                short, long = (tables[k, s] for k, s in zip(run["ids"], steps, strict=True))
                mse, mae = (np.concatenate(x, axis=1) for x in zip(short, long, strict=True))
                rep = pair_report(mse, mae, run["baseline"], u, info["motion_long"], info["actions"])
                rep["sensitivity"] = sensitivity(rep["summary"]["conditions"]["shuffle"])
                require([p["window"] for p in rep["policy"]["cost_curve"]] ==
                        rep["sensitivity"]["window_by_cost_percent"], "cost choices")
                reports[pair] = rep
                scores[pair] = prior.group_errors(mse, u)
        ref = tuple(run["ref"])
        for pair, result in reports.items():
            change = paired_shift(scores[ref], scores[pair], draws)
            shifts[pair] = prior.compare(result["summary"], reports[ref]["summary"], change)
        for cap, role, steps in run["plan"]:
            if all_roles or (cap, role) == MAIN:
                key = tuple(steps)
                rows.append(dict(seed=seed, group=group, cap=int(cap), role=role, steps=steps,
                                 comparison=shifts[key], **reports[key]))
    count = len({(r["group"], tuple(r["steps"])) for r in rows})
    require(len(rows) == (32 if all_roles else 4)
            and count == ((27 if seed == 2024 else NUMBERS[seed][1]) if all_roles else 4), "pairs")
    return rows


def replay(folder=DATA, *, all_roles=False):
    cases, clean, tables, missing, anchor = prior.selection()
    if all_roles:
        prior.read_extra(prior.DATA, cases, clean, tables, missing, anchor)
    ctx = context(folder, anchor)
    rows = collect(2024, tables, anchor, ctx, anchor, all_roles)
    for seed in SEEDS[1:]:
        new, runs = load_seed(folder, seed, all_roles)
        rows.extend(collect(seed, new, runs, ctx, anchor, all_roles))
    return dict(scope="select", rows=rows, statistics=seed_statistics(rows), predictions=predictions(rows))


def flat(rows):
    for r in rows:
        summary = r["summary"]
        a = summary["conditions"]["shuffle"]
        row = dict(seed=r["seed"], group=r["group"], cap=r["cap"], role=r["role"],
                   short_step=r["steps"][0], long_step=r["steps"][1], E2=a["E2"],
                   E10=a["E10"], Ep=a["Ep"], copy=a["copy"])
        for k in ("S", "G", "D"):
            ratios = a["relative"][k]
            row[k] = a[k]
            row[k + "_lo"], row[k + "_hi"] = a["intervals"][k]
            row[k + "_over_copy"] = a[k] / a["copy"]
            row[k + "_over_E2"] = None if ratios is None else ratios["value"]
            row[k + "_rel_lo"], row[k + "_rel_hi"] = (None, None) if ratios is None else ratios["interval"]
            row[k + "_band"] = a["bands"]["0.05"][k]
        for level, result in r["decisions"].items():
            for k, value in result.items():
                row[f"{k}_{round(float(level)*100)}"] = value
        row["window"] = summary["window"]
        for label in POLICIES:
            for k in ("risk", "excess", "long_rate"):
                row[label + "_" + k] = r["policy"]["policies"][label][k]
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-roles", action="store_true", help="include budget and checkpoint sensitivity")
    parser.add_argument("--json", action="store_true", help="include intervals, seed summaries and diagnostics")
    args = parser.parse_args()
    report = replay(all_roles=args.all_roles)
    if args.json:
        print(json.dumps(report, allow_nan=False))
        return
    rows = list(flat(report["rows"]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
