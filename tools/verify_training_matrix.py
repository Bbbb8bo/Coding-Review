"""Reconstruct paired training choices from anonymous train/select logs only."""
from __future__ import annotations

import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import replay_public_select as replay

SEEDS = (2024, 2025, 2026)
FAMILIES = ("convlstm", "simvp_lite_v1")
WINDOWS = (2, 10)
RULES_SHA = "7e8e32b87c4650e6586e2c1c57aea0648b795523d5357eb2f6f6e01200b495ca"


def check(value, label):
    if not value:
        raise ValueError(label)


def read_rules(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(raw).hexdigest() == RULES_SHA, "rule file digest")
    obj = json.loads(raw)
    check(obj["clean"] == {str(s): replay.MANIFEST_HASHES[s] for s in SEEDS}, "log identities")
    check(obj["cap"] == 3000 and obj["role"] == "best", "selection role")
    return obj["rules"]


def unique_index(records, fields, expected):
    out = {}
    for row in records:
        key = tuple(row[f] for f in fields)
        check(key not in out, "duplicate configuration")
        out[key] = row
    check(set(out) == set(expected), "incomplete or unexpected configuration")
    return out


def bind_actions(rows, rules):
    fields = ("seed", "dataset", "family")
    groups = list(product(SEEDS, replay.SIZES, FAMILIES))
    actions = unique_index(rules, fields, groups)
    index = unique_index(rows, (*fields, "window"), [(*g, w) for g in groups for w in WINDOWS])
    output = []
    for group in groups:
        rule = actions[group]
        s, c = rule["select_S"], rule["select_C"]
        check(math.isfinite(s) and math.isfinite(c) and c > 0, "selection scale")
        action = 10 if s > 0.05 * c else 2
        check(action == rule["shuffle_window"], "strict threshold")
        pair = [index[(*group, w)] for w in WINDOWS]
        check([r["step"] for r in pair] == rule["steps"], "checkpoint mismatch")
        for row in pair:
            check(math.isclose(row["copy_mse"], c, rel_tol=1e-12, abs_tol=1e-15), "copy mismatch")
            output.append({**row, "policy_window": action})
    return output


def reconstruct(seed):
    folder = ROOT / "results" / f"public_select_{seed}"
    cases, train, ready, errors = replay.load_tables(folder, seed=seed)
    segments, units = replay.decode_errors(cases, errors)
    copy = {ds: replay.mean(replay.unit_scores(segments[i, 0], units[ds]).values())
            for i, ds in replay.COPY.items()}
    chains = {}
    for case in cases:
        i, ds = case["case"], case["dataset"]
        chain, _, _ = replay.chain_data(i, train, ready, segments, units[ds])
        chains[ds, case["family"], case["window"]] = (i, chain)
    rows = []
    for ds, family in product(replay.SIZES, FAMILIES):
        pair = [chains[ds, family, w] for w in WINDOWS]
        picks, diagnostics = replay.review_pair(pair[0][1], pair[1][1], 3000)
        for j, (case, chain) in enumerate(pair):
            best = min(chain, key=lambda r: (r["mse"], r["step"]))
            check(best["step"] == picks["best"][j], "selection disagreement")
            diag = diagnostics[j]
            rows.append(dict(seed=seed, dataset=ds, family=family, window=WINDOWS[j], case=case,
                             updates=chain[-1]["step"], candidates=len(chain), step=best["step"],
                             select_mse=best["mse"], copy_mse=copy[ds], units=len(set(units[ds])),
                             final_mse=diag["endpoint"], last_300_gain=diag["last_300_gain"],
                             budget_limited=diag["budget_limited"], worsened=diag["worsened"]))
    return rows


def compute():
    rules = read_rules(ROOT / "results/public_policy/rules.json")
    return bind_actions([r for seed in SEEDS for r in reconstruct(seed)], rules)


if __name__ == "__main__":
    table = compute()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
