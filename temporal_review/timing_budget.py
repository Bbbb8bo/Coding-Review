"""D-SPEED 4090D throughput projection.

The projection is intentionally limited to update and select timing.  The
reported range describes variation between contiguous ten-update segments; it
is not a confidence interval and excludes startup, probe, and saving costs.
"""

from __future__ import annotations

import math

__all__ = ["project"]

_DATASETS = ("MovingMNIST", "KTH")
_FAMILIES = ("convlstm", "simvp_lite_v1")
_WINDOWS = (2, 10)
_ROW_KEYS = frozenset(
    {"dataset", "family", "window", "update_s", "select_s"}
)
_COMBOS = tuple(
    (dataset, family, window)
    for dataset in _DATASETS
    for family in _FAMILIES
    for window in _WINDOWS
)


def _validate_number(value: object, field: str) -> None:
    """Accept only strictly typed, finite, positive int/float values."""
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{field} must be an int or float")
    try:
        as_float = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} numeric overflow") from exc
    if not math.isfinite(as_float):
        raise ValueError(f"{field} must be finite")
    if as_float <= 0.0:
        raise ValueError(f"{field} must be positive")


def _require_finite(value: float, field: str) -> None:
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError) as exc:
        raise ValueError(f"{field} numeric overflow") from exc
    if not finite:
        raise ValueError(f"{field} is not finite")


def _validate_rows(rows: object) -> dict[tuple[str, str, int], tuple[list, object]]:
    if type(rows) is not list:
        raise ValueError("rows must be a list")
    if len(rows) != len(_COMBOS):
        raise ValueError("rows must contain exactly 8 configurations")

    validated: dict[tuple[str, str, int], tuple[list, object]] = {}
    for row in rows:
        if type(row) is not dict:
            raise ValueError("each row must be a dict")
        if set(row.keys()) != _ROW_KEYS:
            raise ValueError("each row must have exactly the required fields")

        dataset = row["dataset"]
        if type(dataset) is not str or dataset not in _DATASETS:
            raise ValueError("invalid dataset")

        family = row["family"]
        if type(family) is not str or family not in _FAMILIES:
            raise ValueError("invalid family")

        window = row["window"]
        if type(window) is not int or window not in _WINDOWS:
            raise ValueError("invalid window")

        combo = (dataset, family, window)
        if combo in validated:
            raise ValueError("duplicate configuration")

        updates = row["update_s"]
        if type(updates) is not list or len(updates) != 50:
            raise ValueError("update_s must be a list of length 50")
        for sample in updates:
            _validate_number(sample, "update_s entry")

        select_s = row["select_s"]
        _validate_number(select_s, "select_s")

        validated[combo] = (updates, select_s)

    if set(validated) != set(_COMBOS):
        raise ValueError("rows must form the complete Cartesian product")
    return validated


def _segment_means(samples: list) -> list[float]:
    means = []
    for start in range(0, 50, 10):
        mean = sum(samples[start : start + 10]) / 10.0
        _require_finite(mean, "segment mean")
        means.append(mean)
    return means


def project(rows, steps, seeds, price):
    """Project update/select time and cost for the full configuration grid."""
    if type(steps) is not int or steps not in (1500, 3000):
        raise ValueError("steps must be the integer 1500 or 3000")
    if type(seeds) is not int or seeds not in (1, 3):
        raise ValueError("seeds must be the integer 1 or 3")
    _validate_number(price, "price")
    if float(price) > 1.98:
        raise ValueError("price must not exceed 1.98")

    validated = _validate_rows(rows)
    sweeps_per_config = steps // 150 + 1

    total_low = 0.0
    total_mid = 0.0
    total_high = 0.0

    try:
        for combo in _COMBOS:
            samples, select_s = validated[combo]
            means = _segment_means(samples)
            total_mean = sum(samples) / 50.0
            _require_finite(total_mean, "overall mean")

            overhead = sweeps_per_config * select_s
            _require_finite(overhead, "select overhead")

            low = min(means) * steps + overhead
            mid = total_mean * steps + overhead
            high = max(means) * steps + overhead
            _require_finite(low, "low seconds")
            _require_finite(mid, "mid seconds")
            _require_finite(high, "high seconds")

            total_low += low
            total_mid += mid
            total_high += high

        seconds_low = total_low * seeds
        seconds = total_mid * seeds
        seconds_high = total_high * seeds
        _require_finite(seconds_low, "seconds_low")
        _require_finite(seconds, "seconds")
        _require_finite(seconds_high, "seconds_high")

        price_per_second = price / 3600.0
        _require_finite(price_per_second, "price per second")
        cny_low = seconds_low * price_per_second
        cny = seconds * price_per_second
        cny_high = seconds_high * price_per_second
        _require_finite(cny_low, "cny_low")
        _require_finite(cny, "cny")
        _require_finite(cny_high, "cny_high")
    except OverflowError as exc:
        raise ValueError("numeric overflow") from exc

    return {
        "updates": 8 * steps * seeds,
        "sweeps": 8 * sweeps_per_config * seeds,
        "seconds_low": seconds_low,
        "seconds": seconds,
        "seconds_high": seconds_high,
        "cny_low": cny_low,
        "cny": cny,
        "cny_high": cny_high,
    }
