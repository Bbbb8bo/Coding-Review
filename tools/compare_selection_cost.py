"""Retrospective selection diagnostics. Only read previously exported numerical logs."""
import argparse
import csv
from pathlib import Path
import sys
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_heldout as heldout
import replay_public_select as public
from temporal_review.selection_replay import unit_scores

CAPS = (150, 300, 750, 1500, 3000)


def pick(scores, cap, omit=None):
    def average(key):
        return mean(v for u, v in scores[key].items() if u != omit)
    step = min((k for k in scores if k <= cap), key=lambda k: (average(k), k))
    return step, average(step)


def decide(signal, scale, fraction=0.05):
    return 10 if signal > fraction * scale else 2


def regret(window, gain):
    """Unpriced excess, using signed test G divided by test E2."""
    return max(0., gain if window == 2 else -gain)


def comparisons(results):
    rows, omissions = [], []
    for seed in sorted(public.MANIFEST_HASHES):
        cases, _, timing, errors = public.load_tables(ROOT / f"results/public_select_{seed}",
                                                       seed=seed)
        arrays, ids = public.decode_errors(cases, errors)
        lookup = {(c["dataset"], c["family"], c["window"]): c["case"] for c in cases}
        for ds, family in sorted({(d, f) for d, f, _ in lookup}):
            r = results[f"{ds}_{family}_{seed}"]
            rule, point = r["rule"], r["point"]
            copy_id, = [i for i, d in public.COPY.items() if d == ds]
            def scores(case, step):
                return unit_scores(arrays[case, step], ids[ds])
            scale = scores(copy_id, 0)
            c = mean(scale.values())
            public.require(abs(c - rule["select_C"]) < 1e-12, "selection copy")
            cases2 = [lookup[ds, family, w] for w in (2, 10)]
            short, long = [{k: scores(i, k) for k in public.STEPS} for i in cases2]
            def ready(case, cap):
                matched = timing[(timing[:, 0] == case) & (timing[:, 1] == cap)]
                public.require(len(matched) == 1 and matched[0, 4] > 0, "ready time")
                return float(matched[0, 4])
            k10, e10 = pick(long, 3000)
            full, e2 = pick(short, 3000)
            public.require([full, k10] == rule["steps"], "selection mismatch")
            g = point["G"] / point["E2"]
            shuffle = decide(rule["select_S"], c)
            public.require(shuffle == rule["shuffle_window"], "decision mismatch")
            for cap in CAPS:
                k2, small = pick(short, cap)
                choice = decide(small - e10, c)
                zero = decide(small - e10, c, 0.)
                rows.append(dict(dataset=ds, family=family, seed=seed, short_cap=cap,
                                 short_pick=k2, long_pick=k10,
                                 short_ready_s=ready(cases2[0], cap),
                                 long_ready_s=ready(cases2[1], 3000),
                                 S_pct_C=100 * rule["select_S"] / c,
                                 clean_pct_C=100 * (small - e10) / c,
                                 test_G_pct_E2=100 * g, shuffle5=shuffle,
                                 direct5=choice, direct0=zero,
                                 shuffle5_excess=100 * regret(shuffle, g),
                                 direct5_excess=100 * regret(choice, g),
                                 direct0_excess=100 * regret(zero, g)))
            if ds == "KTH":
                for u in sorted(scale):
                    a, x = pick(short, 3000, u)
                    b, y = pick(long, 3000, u)
                    cu = mean(v for k, v in scale.items() if k != u)
                    omissions.append(dict(family=family, seed=seed, omitted_unit=u,
                                          short_pick=full, long_pick=k10,
                                          omitted_short_pick=a, omitted_long_pick=b,
                                          full_choice=decide(e2-e10, c),
                                          omitted_choice=decide(x-y, cu),
                                          clean_pct_C=100*(x-y)/cu))
    public.require(len(rows) == 12*len(CAPS) and len(omissions) == 24, "coverage")
    return rows, omissions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True)
    result, _ = heldout.compute(ROOT / "results/public_heldout",
                                ROOT / "results/public_policy/rules.json")
    rows, omissions = comparisons(result)
    for name, table in (("selection.csv", rows), ("kth_clean_reselection.csv", omissions)):
        with (out / name).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)


if __name__ == "__main__":
    main()
