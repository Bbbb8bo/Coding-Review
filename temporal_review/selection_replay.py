"""Reconstruct selection scores from per-clip errors without model predictions."""
from __future__ import annotations

from fractions import Fraction
from itertools import groupby
import math

import numpy as np

from .window_selection import choose_pair


def unit_scores(errors, units):
    """Return one full-horizon score per independent unit in canonical order."""
    if (not isinstance(errors, np.ndarray) or errors.dtype != np.dtype("<f8")
            or not len(units) or errors.shape != (len(units), 10)):
        raise ValueError("expected float64, one row per clip with ten horizons")
    if not np.isfinite(errors).all() or errors.min() < 0 or errors.max() > 1:
        raise ValueError("invalid squared error")
    if any(type(u) is not str or not u or u.strip() != u for u in units):
        raise ValueError("unit")
    result = {}
    for u, positions in groupby(sorted(range(len(units)), key=units.__getitem__), units.__getitem__):
        values = [math.fsum(errors[i].tolist()) / 10 for i in positions]
        result[u] = math.fsum(values) / len(values)
    return result


def rebuild(journal, units, read_errors):
    """Require every recorded MSE to agree with the raw array at its own step."""
    if len(journal) != 21:
        raise ValueError("incomplete journal")
    chain, scores = [], {}
    for i, item in enumerate(journal):
        step = i * 150
        if type(item["step"]) is not int or item["step"] != step:
            raise ValueError("step")
        per_unit = unit_scores(read_errors(step), units)
        value = math.fsum(per_unit.values()) / len(per_unit)
        if type(item["mse"]) not in (float, int) or value != item["mse"]:
            raise ValueError(f"MSE mismatch at step {step}")
        scores[step] = per_unit
        chain.append(dict(step=step, mse=value, ready_s=item["ready_s"]))
    return chain, scores


def _diagnose(chain, cap, best_step):
    """Compare endpoints on this chain only. Positive change means improvement."""
    start = chain[(cap - 300) // 150]["mse"]
    end = chain[cap // 150]["mse"]
    best = chain[best_step // 150]["mse"]
    # Use the decimal representations in the round-tripped log for exact ties.
    gain = 1 - Fraction(str(end)) / Fraction(str(start)) if start > 0 else None
    return dict(best_step=best_step, best_mse=best, endpoint=end, before_last_300=start,
                last_300_gain=float(gain) if gain is not None else None,
                budget_limited=gain > Fraction(1, 20) if gain is not None else None,
                worsened=end > start, endpoint_minus_best=end - best,
                relative_gap=(end - best) / best if best > 0 else None)


def review_pair(short, long, cap):
    """Score a single horizon of training with independent fixed and timed choices."""
    picks = choose_pair(short, long, cap)
    checks = [_diagnose(chain, cap, step)
              for chain, step in zip((short, long), picks["best"], strict=True)]
    return picks, checks
