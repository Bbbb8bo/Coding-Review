"""Report tolerance bands and lock candidate actions before independent scoring."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_public_probe import replay
from temporal_review.probe_statistics import classify


def sensitivity(main):
    """Thresholds for reporting and hypothetical costs serve different purposes."""
    if not math.isfinite(main["S"]) or not 0 <= main["copy"] <= 1:
        raise ValueError("probe scale")
    bands = {}
    for key in ("S", "G", "D"):
        effect = main["relative"][key]
        if effect is None:
            bands[key] = None
            continue
        lo, hi = effect["interval"]
        bands[key] = [classify(lo, hi, p / 100) for p in range(21)]
    # Select only. This does not estimate loss for the proposed actions.
    windows = [10 if main["S"] > (p / 100) * main["copy"] else 2 for p in range(11)]
    return dict(relative_band_by_percent=bands, window_by_cost_percent=windows)


def report(summary):
    result = {}
    for group, row in summary.items():
        curve = sensitivity(row["conditions"]["shuffle"])
        for p in (2, 5, 10):
            if row["choices"][str(p / 100)] != curve["window_by_cost_percent"][p]:
                raise ValueError("sensitivity decision")
        result[group] = curve
    return result


if __name__ == "__main__":
    print(json.dumps(report(replay()), indent=2, allow_nan=False))
