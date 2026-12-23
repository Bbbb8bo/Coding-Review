"""Post hoc KTH sensitivity on four existing selection people.

Use numeric logs only. Select each checkpoint on three people. Compute
both decision signals on those three and separately on the fourth. There
is no new test prediction and no inference about a fresh population.
"""
import csv
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2024, 2025, 2026)
FAMILIES = ("convlstm", "simvp_lite_v1")


def compare(short, long, copy, probe, steps):
    """All score vectors use the same canonical subject order."""
    people = tuple(range(4))
    if (not short or set(short) != set(long) or len(probe) != 4
            or len(copy) != 4 or len(steps) != 2):
        raise ValueError("selection coverage")
    for values in [copy, *short.values(), *long.values()]:
        if len(values) != 4 or not all(math.isfinite(x) and 0 <= x <= 1 for x in values):
            raise ValueError("four finite subject scores required")
    if min(copy) <= 0:
        raise ValueError("copy scale")

    def pick(chain, indices):
        return min(chain, key=lambda step: (mean(chain[step][i] for i in indices), step))

    if [pick(x, people) for x in (short, long)] != list(steps):
        raise ValueError("full-data checkpoint mismatch")
    for i, unit in enumerate(probe):
        for key, series in (("E2", short[steps[0]]), ("E10", long[steps[1]]), ("copy", copy)):
            # Clean candidate scores are GPU values. The CPU probe includes
            # clean repeats. Apply the same bound as replay_public_probe.py.
            atol = 1e-12 if key == "copy" else 2e-6
            if not math.isclose(unit[key], series[i], rel_tol=0, abs_tol=atol):
                raise ValueError("unit alignment")
        if (not 0 <= unit["Ep"] <= 1 or not math.isclose(
                unit["S"], unit["Ep"] - unit["E10"], rel_tol=0, abs_tol=1e-12)):
            raise ValueError("invalid shuffle contrast")

    def decision(short_step, long_step, indices, prefix):
        # The frozen permutations are only available here for the original long fit.
        if long_step != steps[1]:
            raise ValueError("cannot reuse shuffle scores for a changed long checkpoint")
        s = mean(probe[i]["S"] for i in indices)
        g = mean(short[short_step][i] - long[long_step][i] for i in indices)
        c = mean(copy[i] for i in indices)
        # Independent guard: even the full difference between the two
        # recorded clean long risks must not move the shuffle decision.
        alternative = mean(probe[i]["Ep"] - long[long_step][i] for i in indices)
        if (alternative > .05*c) != (s > .05*c):
            raise ValueError("decision depends on numeric path")
        return {prefix + "_S_pct_C": 100*s/c, prefix + "_G_pct_C": 100*g/c,
                prefix + "_shuffle": 10 if s > .05*c else 2,
                prefix + "_clean": 10 if g > .05*c else 2}

    full = decision(*steps, people, "full")
    out = []
    for i in people:
        keep = tuple(k for k in people if k != i)
        a, b = pick(short, keep), pick(long, keep)
        out.append(dict(held_out_unit=i, step2_full=steps[0], step10_full=steps[1],
                        step2_three=a, step10_three=b, **full,
                        **decision(a, b, keep, "three"), **decision(a, b, [i], "fourth")))
    return out


def replay():
    sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
    import replay_multiseed
    import replay_public_select as public
    from temporal_review.selection_replay import unit_scores
    entries = [r for r in replay_multiseed.replay()["rows"] if r["group"].startswith("KTH/")]
    by_id = {(r["seed"], r["group"].split("/")[1]): r for r in entries}
    if len(entries) != 6 or set(by_id) != {(s, m) for s in SEEDS for m in FAMILIES}:
        raise ValueError("model and seed coverage")
    out = []
    for seed in SEEDS:
        cases, _, _, errors = public.load_tables(ROOT / f"results/public_select_{seed}", seed=seed)
        arrays, ids = public.decode_errors(cases, errors)
        units = ids["KTH"]
        if set(units) != set("0123") or tuple(public.STEPS) != tuple(range(0, 3001, 150)):
            raise ValueError("unit or candidate coverage")

        def scores(case, step):
            values = unit_scores(arrays[case, step], units)
            return tuple(values[str(k)] for k in range(4))

        copy_id, = [i for i, name in public.COPY.items() if name == "KTH"]
        for family in FAMILIES:
            row = by_id[seed, family]
            windows = {}
            for w in (2, 10):
                case, = [c["case"] for c in cases if c["dataset"] == "KTH"
                         and c["family"] == family and c["window"] == w]
                windows[w] = {k: scores(case, k) for k in public.STEPS}
            results = compare(windows[2], windows[10], scores(copy_id, 0),
                              row["summary"]["conditions"]["shuffle"]["by_unit"], row["steps"])
            out.extend(dict(family=family, seed=seed, **result) for result in results)
    return out


if __name__ == "__main__":
    data = replay()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
