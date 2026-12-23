"""Procedural CPU checks or, optionally, reproduce identity lists without video."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from temporal_review import speed_fixture as fx
from temporal_review import speed_pairs as sp
from temporal_review import speed_summary as stats
from temporal_review.speed_geometry import axis_counts


def verify_math(result, pins, a, p):
    """Recompute known toy contrasts using counts of group multiplicities."""
    order = {key: i for i, key in enumerate(pins.clips)}
    effects = result["models"]["SimVP-Lite"]
    for groups, seed, keys in ((a, 41001, ("A",)), (p, 41002, ("P1", "P2", "delta"))):
        rng = np.random.Generator(np.random.PCG64(seed))
        speeds = (1,) if seed == 41001 else (1, 2)
        offsets = [np.array([1 - 2*(order[g, s] % 2) for g in groups]) for s in speeds]
        exact = np.array([.01, -.02][:len(offsets)])[:, None] - .0001*np.stack(offsets)
        if len(keys) == 3:
            exact = np.vstack((exact, exact[1] - exact[0]))
        samples = []
        for _ in range(40):
            positions = rng.integers(512, size=(500, 512))
            counts = np.array([np.bincount(row, minlength=512) for row in positions])
            samples.append(counts @ exact.T / 512)
        draws = np.concatenate(samples)
        for i, key in enumerate(keys):
            actual = effects[key]
            mean = exact[i].mean()
            denom = .08 if key == "P2" else .06
            np.testing.assert_allclose([actual["estimate"], actual["relative"]],
                                       [mean, mean/denom], rtol=0, atol=1e-13)
            bounds = np.percentile(draws[:, i], [.625, 99.375], method="linear")
            np.testing.assert_allclose(actual["stability98_75"], bounds, rtol=0, atol=1e-13)
            for k, row in actual["seeds"].items():
                step = 0 if key == "delta" else (int(k)-2025) * .0002
                np.testing.assert_allclose(row["estimate"], mean-step, rtol=0, atol=1e-13)
                np.testing.assert_allclose(row["stability95"],
                                           np.percentile(draws[:, i], [2.5, 97.5])-step,
                                           rtol=0, atol=1e-13)
                if key != "delta" and not row["fit_warning"]:
                    raise ValueError("missing fit warning")
    if not (result["A_positive"] and result["paired_reversal"] and result["delta_negative"]):
        raise ValueError("incorrect direction for positive-control fixture")


def check():
    a, p, pins, rows = fx.toy_records()
    result = stats.summarize(a, p, pins, reversed(rows))
    verify_math(result, pins, a, p)
    return dict(scope="synthetic_fixture_only", real_data=False, trained_predictions=False,
                axis_counts=axis_counts(), controls=fx.check_arms(),
                translated_duplicate_rejected=fx.translated_collision(),
                greedy_counterexample=fx.ring_counterexample(),
                draws_per_roster=stats.DRAWS, distinct_fake_clips=len(pins.clips),
                scalar_test_records=len(rows), verified_against_count_weights=True,
                hand_set_mse_example=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identities", nargs=3, metavar=("SOURCE_CSV", "SPLIT_JSONL", "NEW_DIR"))
    parser.add_argument("--report", type=Path, help="optional new JSON file, never overwritten")
    args = parser.parse_args()
    if args.report is not None and args.report.exists():
        parser.error("report exists")
    result = sp.export_roster(*args.identities) if args.identities else check()
    data = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if args.report is None:
        print(data, end="")
    else:
        with args.report.open("x", encoding="utf-8", newline="\n") as f:
            f.write(data)
        print(result["scope"], "verified" if not args.identities else result["eligibility"])
    if result.get("eligibility") == "stop":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
