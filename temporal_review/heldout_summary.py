"""Unit-paired inference from exported video MSEs and locked selection decisions.

Each row is a video window. Aggregate windows inside each unit before giving
the units equal mass. The resampling interval conditions on one training seed.
"""

import math

import numpy as np

from .probe_statistics import classify


def unit_means(values, units):
    """Reduce rows with arbitrary trailing dimensions to ordered unit means."""
    if not isinstance(values, np.ndarray) or values.ndim == 0 or not len(values):
        raise ValueError("expected nonempty numeric rows")
    if (not isinstance(units, np.ndarray) or units.dtype.kind not in "iu"
            or units.shape != (len(values),) or not np.isfinite(values).all()):
        raise ValueError("unit alignment and finite values required")
    labels = np.unique(units)
    if not np.array_equal(labels, np.arange(len(labels))):
        raise ValueError("use contiguous unit indices starting at zero")
    if len(labels) == len(units):
        return values[np.argsort(units)].astype(np.float64, copy=False)
    return np.stack([values[units == label].mean(0, dtype=np.float64) for label in labels])


def components(mse, controls, units, motion_long):
    """Return per-unit short, long, shuffle, reverse, fill, copy, flow, motion and rate.

    mse has shape (n, 9, 10) ordered short, long, shuffle 1 to 5, reverse,
    fill. controls has shape (n, 2, 10). The last column is the proportion
    of windows assigned to the long model by the frozen motion policy.
    """
    if not isinstance(mse, np.ndarray) or mse.ndim != 3:
        raise ValueError("forecast metrics required")
    n = len(mse)
    for x, channels in ((mse, 9), (controls, 2)):
        if (not isinstance(x, np.ndarray) or x.dtype != np.float64 or x.shape != (n, channels, 10)
                or not np.all((x >= 0) & (x <= 1))):
            raise ValueError("expected finite float64 MSE arrays in [0, 1]")
    if (not isinstance(motion_long, np.ndarray) or motion_long.dtype != np.bool_
            or motion_long.shape != (n,)):
        raise ValueError("one locked motion decision per row required")
    short, long = mse[:, :2].mean(2).T
    shuffled = mse[:, 2:7].mean(1).mean(1)
    rows = np.column_stack((short, long, shuffled, mse[:, 7:].mean(2),
                            controls.mean(2), np.where(motion_long, long, short), motion_long))
    return unit_means(rows, units)


def _contrasts(x, long_selected):
    short, long, shuffled, reverse, fill, copy, flow, motion, share = x.T
    chosen = long if long_selected else short
    reference = np.minimum(short, long)
    return {
        "E2": short, "E10": long, "Ep": shuffled, "copy": copy, "flow": flow,
        "S": shuffled - long, "G": short - long, "D": shuffled - short,
        "reverse_S": reverse - long, "reverse_D": reverse - short,
        "fill_S": fill - long, "fill_D": fill - short,
        "motion_rate": share, "motion": motion, "global": chosen,
        "short_excess": short - reference, "long_excess": long - reference,
        "global_excess": chosen - reference, "motion_excess": motion - reference,
        "long_minus_copy": long - copy, "long_minus_flow": long - flow,
        "short_minus_copy": short - copy, "short_minus_flow": short - flow,
    }


def _draws(unit_rows):
    """Generate the same draws for every aligned comparison, in bounded memory."""
    n = len(unit_rows)
    rng = np.random.default_rng(731)
    means = np.empty((2000, unit_rows.shape[1]), dtype=np.float64)
    for start in range(0, 2000, 32):
        stop = min(start + 32, 2000)
        index = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = unit_rows[index].mean(1)
    return means


def _interval(samples):
    return np.quantile(samples, [0.025, 0.975], method="linear").tolist()


def report(unit_rows, signal, copy_scale):
    """Use a fixed selection signal and copy MSE. Never refit policies in draws."""
    if (not isinstance(unit_rows, np.ndarray) or unit_rows.ndim != 2 or unit_rows.shape[1] != 9
            or len(unit_rows) < 2 or unit_rows.dtype != np.float64
            or not np.all((unit_rows >= 0) & (unit_rows <= 1))):
        raise ValueError("expected at least two valid units")
    if (type(signal) is not float or not math.isfinite(signal) or not -1 <= signal <= 1
            or type(copy_scale) is not float or not 0 < copy_scale <= 1):
        raise ValueError("invalid frozen selection signal or copy scale")
    long_selected = signal > 0.05 * copy_scale
    point = _contrasts(unit_rows.mean(0), long_selected)
    boot = _contrasts(_draws(unit_rows), long_selected)
    intervals = {k: _interval(v) for k, v in boot.items()}
    relative = {}
    for key in ("G", "S", "D", "reverse_D", "fill_D", "global_excess", "motion_excess"):
        if point["E2"] <= 1e-12 or np.any(boot["E2"] <= 1e-12):
            relative[key] = None
            continue
        ci = _interval(boot[key] / boot["E2"])
        relative[key] = dict(value=float(point[key] / point["E2"]), ci=ci,
                             bands=[classify(*ci, p / 100) for p in range(21)])

    costs = []
    for percent in range(11):
        penalty = percent / 100 * copy_scale
        select_long = signal > penalty
        long = point["E10"] + penalty
        reference = min(point["E2"], long)
        chosen = long if select_long else point["E2"]
        adaptive = point["motion"] + penalty * point["motion_rate"]
        costs.append(dict(percent=percent, window=10 if select_long else 2,
                          short=float(point["E2"]), long=float(long), global_risk=float(chosen),
                          motion_risk=float(adaptive), global_excess=float(chosen - reference),
                          motion_excess=float(adaptive - reference)))
    sensitivity = []
    for percent in (2, 5, 10):
        select_long = signal > percent / 100 * copy_scale
        risk = point["E10"] if select_long else point["E2"]
        sensitivity.append(dict(percent=percent, window=10 if select_long else 2,
                                risk=float(risk), excess=float(risk - min(point["E2"], point["E10"]))))
    return dict(window=10 if long_selected else 2, point={k: float(v) for k, v in point.items()},
                intervals=intervals, relative=relative, costs=costs, sensitivity=sensitivity)
