"""Paired resampling of training-budget contrasts."""

import math


def _value(triple):
    if type(triple) is not tuple or len(triple) != 3:
        raise ValueError("value must be a 3-tuple")
    for x in triple:
        if type(x) not in (int, float) or not 0 <= x <= 1 or not math.isfinite(x):
            raise ValueError("invalid error value")
    return triple


def _quantile(values, p):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def paired_shift(reference, candidate, draws):
    """Return paired contrast changes and resampled 95% intervals."""
    if type(reference) is not dict or type(candidate) is not dict:
        raise ValueError("inputs must be dicts")
    n = len(reference)
    if n < 2 or len(candidate) != n:
        raise ValueError("need at least two matching units")
    expected = set(range(n))
    for mapping in (reference, candidate):
        if any(type(k) is not int for k in mapping) or set(mapping) != expected:
            raise ValueError("unit keys must be 0..n-1")
    if type(draws) is not list or not draws:
        raise ValueError("draws must be a non-empty list")
    for draw in draws:
        if type(draw) is not list or len(draw) != n:
            raise ValueError("each draw must be a unit list")
        for index in draw:
            if type(index) is not int or not 0 <= index < n:
                raise ValueError("invalid draw index")

    diffs = {"S": [], "G": [], "D": []}
    for i in range(n):
        r = _value(reference[i])
        c = _value(candidate[i])
        # Candidate minus reference per unit, keeping contrasts paired.
        diffs["S"].append((c[2] - c[1]) - (r[2] - r[1]))
        diffs["G"].append((c[0] - c[1]) - (r[0] - r[1]))
        diffs["D"].append((c[2] - c[0]) - (r[2] - r[0]))

    result = {}
    for key, unit_diffs in diffs.items():
        change = math.fsum(unit_diffs) / n
        # Reuse each draw index list for all three contrasts.
        means = [math.fsum(unit_diffs[i] for i in draw) / n for draw in draws]
        result[key] = {
            "change": change,
            "interval": [_quantile(means, 0.025), _quantile(means, 0.975)],
        }
    return result
