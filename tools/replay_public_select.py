"""Rebuild clean public development checkpoint comparisons for one training seed."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_review.selection_replay import rebuild, review_pair, unit_scores

LOGS = ROOT / "results/public_select_2024"
MANIFEST_HASHES = {
    2024: "70ddcae54bb8422c816596c2dffdce650c02f28c0f2d0e2b6534d3ace1c53b0c",
    2025: "1897ec13166a2108107aae916e1b7f650d1b7e67019ffb46a2685c8a69e55b10",
    2026: "72805388126a4f8fb6d34f7f88e74a1905b128b4d5b5a198dd927609249ef084",
}
SIZES = {"MovingMNIST": (65, 63), "KTH": (1657, 4)}
BUDGETS = (1500, 3000)
STEPS = tuple(range(0, 3001, 150))
COPY = {-1: "MovingMNIST", 0: "KTH"}
ROLES = ("best", "latest", "time_best", "time_latest")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_table(base, files, name, rows, header):
    path = name + ".csv.gz"
    raw = (base / path).read_bytes()
    require(files[path]["sha256"] == hashlib.sha256(raw).hexdigest(), path + " digest")
    with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as zipped:
        require(zipped.readline().decode("ascii").strip() == header, path + " schema")
        array = np.loadtxt(zipped, delimiter=",", dtype="<f8")
    require(array.shape == (rows, len(header.split(","))) and files[path]["rows"] == rows, path + " shape")
    require(np.isfinite(array).all(), path + " nonfinite")
    return array


def load_tables(base, *, seed=2024):
    require(type(seed) is int and seed in MANIFEST_HASHES, "unknown training seed")
    raw = (base / "manifest.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_HASHES[seed], "selection manifest digest")
    m = json.loads(raw)
    require(m["scope"] == "clean select only" and m["train_seed"] == seed, "scope")
    require(m["run_id"] == f"dpublic{seed}-4090d-01", "run identifier")
    require(m["copy_cases"] == {str(k): v for k, v in COPY.items()}, "copy binding")
    cases = m["cases"]
    require([c["case"] for c in cases] == list(range(1, 9)), "case numbers")
    expected = {(ds, f, w) for ds in SIZES for f in ("convlstm", "simvp_lite_v1") for w in (2, 10)}
    require({(c["dataset"], c["family"], c["window"]) for c in cases} == expected, "paired grid")
    f = m["files"]
    train = read_table(base, f, "updates", 24000, "case,step,loss,grad_norm,update_s,clock_s")
    ready = read_table(base, f, "candidates", 168, "case,step,mse,select_s,ready_s")
    errors = read_table(base, f, "errors", 146370,
                        "case,step,clip,unit," + ",".join(f"h{i}" for i in range(1, 11)))
    return cases, train, ready, errors


def decode_errors(cases, values):
    """Keep the same clip positions and anonymous unit IDs across the entire grid."""
    layout = [(k, ds, (0,)) for k, ds in COPY.items()]
    layout.extend((c["case"], c["dataset"], STEPS) for c in cases)
    segments, ids = {}, {}
    offset = 0
    for case, ds, steps in layout:
        n, ng = SIZES[ds]
        for step in steps:
            part = values[offset:offset + n]
            require(len(part) == n and (part[:, 0] == case).all() and (part[:, 1] == step).all(), "block")
            require(np.array_equal(part[:, 2], np.arange(n)), "clip order")
            units = part[:, 3]
            require(np.array_equal(np.unique(units), np.arange(ng)), "unit coverage")
            require(np.array_equal(ids.setdefault(ds, units.copy()), units), "identity drift")
            segments[case, step] = part[:, 4:]
            offset += n
    require(offset == len(values), "extra rows")
    return segments, {ds: [str(int(k)) for k in v] for ds, v in ids.items()}


def chain_data(case, train, ready, segments, units):
    steps = train[train[:, 0] == case]
    log = ready[ready[:, 0] == case]
    require(np.array_equal(steps[:, 1], np.arange(1, 3001)), "update grid")
    require(np.array_equal(log[:, 1], STEPS), "candidate grid")
    require((steps[:, 2:4] >= 0).all() and (steps[:, 4] > 0).all(), "training trace")
    require((np.diff(steps[:, 5]) > 0).all() and (log[:, 3] > 0).all(), "clock")
    require((log[1:, 4] >= steps[149::150, 5] + log[1:, 3] - 1e-7).all(), "score completed")
    require((log[:-1, 4] < steps[::150, 5]).all(), "future record")
    records = [dict(step=int(r[1]), mse=float(r[2]), ready_s=float(r[4])) for r in log]
    chain, per_unit = rebuild(records, units, lambda t: segments[case, t])
    clock = dict(updates_s=math.fsum(steps[:, 4]), select_s=math.fsum(log[:, 3]), total_s=chain[-1]["ready_s"])
    return chain, per_unit, clock


def mean(values):
    return math.fsum(values) / len(values)


def contrast(a, b, index):
    """Summarize paired units conditional on selection. No adjustment for selection."""
    require(a.keys() == b.keys(), "unpaired units")
    keys = sorted(a, key=int)
    g = np.array([a[k] - b[k] for k in keys])
    e2, e10 = mean(a.values()), mean(b.values())
    gain = e2 - e10
    low, high = np.quantile(g[index].mean(axis=1), [.025, .975], method="linear")
    out = dict(E2=e2, E10=e10, G=gain, relative_G=gain / e2 if e2 > 1e-12 else None,
               positive_units=int((g > 0).sum()), units=len(g),
               conditional_percentiles=[float(low), float(high)])
    if len(g) == 4:
        out["per_unit_G"] = g.tolist()
        out["leave_one_out_G"] = [mean(np.delete(g, j)) for j in range(len(g))]
    return out

def compute(base=LOGS, *, seed=2024):
    cases, train, ready, errors = load_tables(base, seed=seed)
    segments, units = decode_errors(cases, errors)
    tables, draws = {}, {}
    for cid, ds in COPY.items():
        x = unit_scores(segments[cid, 0], units[ds])
        n = len(x)
        draws[ds] = np.random.default_rng(731).integers(0, n, size=(2000, n))
        ref = mean(x.values())
        tables[ds] = dict(copy_mse=ref, delta=0.05 * ref, models={})
    pairs, clocks = {}, []
    for case in cases:
        ds, family, width = case["dataset"], case["family"], case["window"]
        rows, scores, clock = chain_data(case["case"], train, ready, segments, units[ds])
        pairs.setdefault((ds, family), {})[width] = rows, scores
        clocks.append({**case, **clock})
    for (ds, family), pair in pairs.items():
        (short, a), (long, b) = pair[2], pair[10]
        results = tables[ds]["models"][family] = {}
        for cap in BUDGETS:
            picks, diagnostics = review_pair(short, long, cap)
            roles = {}
            for role in ROLES:
                if picks[role] is None:
                    roles[role] = None
                    continue
                t2, t10 = picks[role]
                roles[role] = contrast(a[t2], b[t10], draws[ds])
            results[str(cap)] = dict(selected=picks, short=diagnostics[0], long=diagnostics[1], roles=roles)
    return dict(data=tables, timings=clocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=sorted(MANIFEST_HASHES), default=2024)
    parser.add_argument("--json", action="store_true", help="include timing, diagnostics and unit summaries")
    args = parser.parse_args()
    result = compute(ROOT / f"results/public_select_{args.seed}", seed=args.seed)
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    print(f"Selection split only (seed {args.seed}). Positive G favors 10 input frames.")
    print("dataset family cap steps_2/10 E2 E10 G G/E2 timed_G latest_G")
    for ds, info in result["data"].items():
        for family, budgets in info["models"].items():
            for cap, row in budgets.items():
                roles = row["roles"]
                m = roles["best"]
                steps = "/".join(map(str, row["selected"]["best"]))
                rel = f"{m['relative_G']:.3%}" if m["relative_G"] is not None else "NA"
                timed = f"{roles['time_best']['G']:.9f}" if roles["time_best"] else "NA"
                print(ds, family, cap, steps, f"{m['E2']:.9f}", f"{m['E10']:.9f}",
                      f"{m['G']:.9f}", rel, timed, f"{roles['latest']['G']:.9f}")


if __name__ == "__main__":
    main()
