"""Choose checkpoint steps for two training chains sharing a time deadline."""

import math

_KEYS = frozenset(("step", "mse", "ready_s"))
_CAPS = (1500, 3000)


def _real(value):
    if type(value) is not int and type(value) is not float:
        raise ValueError("expected a built-in int or float")
    try:
        if not math.isfinite(value):
            raise ValueError("number must be finite")
    except OverflowError as exc:
        raise ValueError("number overflow") from exc
    return value


def _validate_chain(chain):
    if type(chain) is not list or len(chain) != 21:
        raise ValueError("chain must be a 21-item list")
    previous_ready = None
    for index, row in enumerate(chain):
        if type(row) is not dict or set(row) != _KEYS:
            raise ValueError("bad row shape")
        step = row["step"]
        if type(step) is not int or step != index * 150:
            raise ValueError("bad step")
        mse = _real(row["mse"])
        if not 0 <= mse <= 1:
            raise ValueError("mse out of range")
        ready_s = _real(row["ready_s"])
        if ready_s <= 0 or (
            previous_ready is not None and ready_s <= previous_ready
        ):
            raise ValueError("bad ready_s")
        previous_ready = ready_s


def choose_pair(short, long, cap):
    """Return budget and shared-deadline selections for both chains."""
    if type(cap) is not int or cap not in _CAPS:
        raise ValueError("bad cap")
    _validate_chain(short)
    _validate_chain(long)
    last = cap // 150
    cutoff_s = min(short[last]["ready_s"], long[last]["ready_s"])
    best = []
    latest = []
    time_best = []
    time_latest = []
    missing = False
    for chain in (short, long):
        rows = chain[: last + 1]
        chosen = rows[0]
        for row in rows[1:]:
            if row["mse"] < chosen["mse"]:
                chosen = row
        best.append(chosen["step"])
        latest.append(rows[-1]["step"])
        eligible = [row for row in rows if row["ready_s"] <= cutoff_s]
        if not eligible:
            missing = True
            continue
        chosen = eligible[0]
        for row in eligible[1:]:
            if row["mse"] < chosen["mse"]:
                chosen = row
        time_best.append(chosen["step"])
        time_latest.append(eligible[-1]["step"])
    if missing:
        time_best = time_latest = None
    return {
        "cutoff_s": cutoff_s,
        "best": best,
        "latest": latest,
        "time_best": time_best,
        "time_latest": time_latest,
    }
