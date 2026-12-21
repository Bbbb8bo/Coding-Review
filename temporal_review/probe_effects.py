"""Pure aggregation for short/long/shuffle/copy probe effects."""

import math

_ROW_KEYS = {"clip", "unit", "short", "long", "shuffle", "copy"}
_FRACTIONS = (0.02, 0.05, 0.10)


def _error(value):
    if type(value) is float:
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("error must be finite and in [0, 1]")
    elif type(value) is int:
        if not 0 <= value <= 1:
            raise ValueError("error must be finite and in [0, 1]")
    else:
        raise ValueError("error must be a built-in int or float")
    return float(value)


def _row_values(row, seen_clips):
    if type(row) is not dict or row.keys() != _ROW_KEYS:
        raise ValueError("row must be a dict with exactly the required keys")
    clip = row["clip"]
    if type(clip) is not int or clip < 0 or clip in seen_clips:
        raise ValueError("clip must be a unique non-negative built-in int")
    seen_clips.add(clip)
    unit = row["unit"]
    if type(unit) is not str or not unit or unit != unit.strip():
        raise ValueError("unit must be a non-empty str without outer whitespace")
    shuffle = row["shuffle"]
    if type(shuffle) is not list or len(shuffle) != 5:
        raise ValueError("shuffle must be a list of exactly five errors")
    return (unit, _error(row["short"]), _error(row["long"]),
            math.fsum(_error(v) for v in shuffle) / 5.0, _error(row["copy"]))


def unit_effects(rows):
    if type(rows) is not list or not rows:
        raise ValueError("rows must be a non-empty list")
    seen_clips = set()
    grouped = {}
    for row in rows:
        unit, e2, e10, ep, copied = _row_values(row, seen_clips)
        grouped.setdefault(unit, []).append((e2, e10, ep, copied))
    result = {}
    for unit in sorted(grouped):
        videos = grouped[unit]
        count = len(videos)
        e2 = math.fsum(v[0] for v in videos) / count
        e10 = math.fsum(v[1] for v in videos) / count
        ep = math.fsum(v[2] for v in videos) / count
        copied = math.fsum(v[3] for v in videos) / count
        result[unit] = {
            "E2": e2, "E10": e10, "Ep": ep, "copy": copied,
            "S": ep - e10, "G": e2 - e10, "D": ep - e2,
        }
    return result


def summarize(rows, fraction=0.05):
    if type(fraction) is not float or fraction not in _FRACTIONS:
        raise ValueError("fraction must be a built-in float in (0.02, 0.05, 0.10)")
    effects = unit_effects(rows)
    units = len(effects)
    e2 = math.fsum(v["E2"] for v in effects.values()) / units
    e10 = math.fsum(v["E10"] for v in effects.values()) / units
    ep = math.fsum(v["Ep"] for v in effects.values()) / units
    copied = math.fsum(v["copy"] for v in effects.values()) / units
    s = ep - e10
    g = e2 - e10
    d = ep - e2
    delta = fraction * copied
    return {
        "E2": e2, "E10": e10, "Ep": ep, "copy": copied,
        "S": s, "G": g, "D": d, "delta": delta,
        "window": 10 if s > delta else 2, "units": units,
    }
