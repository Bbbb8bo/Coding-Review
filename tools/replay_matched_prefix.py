"""Select full-run fits using equal prefixes of two archived training curves."""
import csv
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from compare_selection_cost import CAPS, decide, heldout, pick, public, regret, unit_scores


def screen(short, long, scale, cap):
    s, e2 = pick(short, cap)
    l, e10 = pick(long, cap)
    return dict(short_prefix_step=s, long_prefix_step=l, gain_pct_C=100 * (e2 - e10) / scale,
                choice=decide(e2 - e10, scale))


def select():
    decisions = []
    for seed in sorted(public.MANIFEST_HASHES):
        cases, _, _, errors = public.load_tables(ROOT / f"results/public_select_{seed}", seed=seed)
        arrays, ids = public.decode_errors(cases, errors)
        lookup = {(c["dataset"], c["family"], c["window"]): c["case"] for c in cases}
        for ds, family in sorted({(d, f) for d, f, _ in lookup}):
            copy_id, = [i for i, d in public.COPY.items() if d == ds]
            scale = mean(unit_scores(arrays[copy_id, 0], ids[ds]).values())
            scores = [{k: unit_scores(arrays[lookup[ds, family, w], k], ids[ds])
                       for k in public.STEPS} for w in (2, 10)]
            for cap in CAPS:
                decisions.append(dict(dataset=ds, family=family, seed=seed, cap=cap,
                                      **screen(*scores, scale, cap)))
    public.require(len(decisions) == len(CAPS) * 12, "incomplete matrix")
    return decisions


def score(decisions, full_results):
    for d in decisions:
        key = "{dataset}_{family}_{seed}".format(**d)
        result = full_results[key]
        s, l = result["rule"]["steps"]
        if d["cap"] == max(CAPS):
            public.require([s, l] == [d["short_prefix_step"], d["long_prefix_step"]],
                           "full-budget selection mismatch")
        point = result["point"]
        gain = point["G"] / point["E2"]
        # These are risks of the delivered full-budget fits, never of the early candidates.
        yield dict(**d, full_short_step=s, full_long_step=l, test_gain_pct_E2=100 * gain,
                   excess_pct_E2=100 * regret(d["choice"], gain))


def main():
    decisions = select()
    with redirect_stdout(sys.stderr):
        results, _ = heldout.compute(ROOT / "results/public_heldout", ROOT / "results/public_policy/rules.json")
    rows = list(score(decisions, results))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
