"""Recompute synthetic development effects from compressed raw per-horizon logs."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "results" / "synthetic_dev"
SEEDS = (2024, 2025, 2026)
MECHANISMS = ("SYN-01", "SYN-03")
HEADER = "task,T,step,model,group,sample,op,repeat,horizon,mse,mae".split(",")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def replay(path, meta):
    raw = gzip.decompress(path.read_bytes())
    check(hashlib.sha256(raw).hexdigest() == meta["sha256"], "raw CSV digest")
    task, seed = meta["task"], meta["seed"]
    check(path.name == f"{task}-{seed}.csv.gz", "run binding")
    count = 1 if task == "SYN-01" else 2
    prefix = task.lower().replace("-", "") + "-dev-g"
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    check(next(reader) == HEADER, "schema")
    models, blocks = {}, {}
    observed = 0
    for name, width, step, model, group, sample, op, repeat, horizon, mse, mae in reader:
        w, t, j, k = map(int, (width, step, repeat, horizon))
        check(name == task and w in (2, 10) and t in range(0, 3001, 150), "run identity")
        check(re.fullmatch("[0-9a-f]{64}", model) and models.setdefault((w, t), model) == model, "weights")
        check(group.startswith(prefix) and len(group) == len(prefix) + 6, "group")
        g = int(group[-6:])
        check(0 <= g < 128 and group == f"{prefix}{g:06d}", "group identity")
        member = int(sample[-1])
        check(1 <= member <= count and sample == f"{group}-s{member}", "membership")
        check(1 <= k <= 10 and 0 <= float(mse) <= 1 and 0 <= float(mae) <= 1, "value or horizon")
        check((op == "clean" and j == 0) or (w == 10 and (
            (op == "shuffle" and 1 <= j <= 5) or (op in ("reverse", "fill") and j == 0)
        )), "intervention")
        key = w, t, op, j
        if key not in blocks:
            blocks[key] = [None] * (128 * count * 10)
        i = (g * count + member - 1) * 10 + k - 1
        check(blocks[key][i] is None, "duplicate observation")
        blocks[key][i] = float(mse)
        observed += 1
    check(observed == meta["rows"] and all(None not in block for block in blocks.values()), "coverage")
    # Every group in a given mechanism has the same number of clips and horizons.
    means = {key: statistics.fmean(values) for key, values in blocks.items()}
    settings = meta["selections"]
    roles = ["best", "latest"] + ([] if seed == 2024 else ["time_best", "time_latest"])
    expected = {(b, r) for b in (1500, 3000) for r in roles}
    check(len(settings) == len(expected) and {(s["budget"], s["role"]) for s in settings} == expected, "settings")
    for s in settings:
        short, long = s["short"], s["long"]
        check(max(short, long) <= s["budget"], "look-ahead")
        if s["role"] == "latest":
            check(short == long == s["budget"], "fixed endpoint")
        e2 = means[2, short, "clean", 0]
        e10 = means[10, long, "clean", 0]
        ep = statistics.fmean(means[10, long, "shuffle", j] for j in range(1, 6))
        damage, gain, gap = ep - e10, e2 - e10, ep - e2
        check(math.isclose(gap, damage - gain, abs_tol=1e-15), "paired identity")
        use_long = damage > 0.05 * s["copy_mse"]
        yield dict(task=task, seed=seed, budget=s["budget"], role=s["role"], T2=short, T10=long,
                   E2=e2, E10=e10, Ep=ep, S=damage, G=gain, D=gap, long=use_long,
                   replay_loss=max(0, -gain if use_long else gain))


def all_rows(root=DATA):
    meta = json.loads((root / "runs.json").read_bytes())
    check(set(meta) == {f"{t}-{s}.csv.gz" for t in MECHANISMS for s in SEEDS}, "six inputs")
    check(sum(m["rows"] for m in meta.values()) == 396800, "row count")
    return [row for name in sorted(meta) for row in replay(root / name, meta[name])]


def main():
    rows = all_rows()
    print("Synthetic dev, selected checkpoints, MSE x 1e6")
    print("task     budget         S         G         D    long    replay_loss")
    for task in MECHANISMS:
        for budget in (1500, 3000):
            group = [r for r in rows if r["task"] == task and r["budget"] == budget and r["role"] == "best"]
            check(sorted(r["seed"] for r in group) == list(SEEDS), "seeds")
            def avg(metric):
                return statistics.fmean(r[metric] for r in group) * 1e6
            n = sum(r["long"] for r in group)
            print(f"{task} {budget:8} {avg('S'):9.2f} {avg('G'):9.2f} {avg('D'):9.2f} {n:5}/3 {avg('replay_loss'):13.2f}")


if __name__ == "__main__":
    main()
