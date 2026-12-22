"""Paired policy replay for offline timing review."""

import math

import numpy as np

_BOOT = 2000


def replay_policies(clean, units, motion_long, signal, copy_mse, *, chunk=32):
    """Replay four window policies with a paired unit bootstrap."""
    if type(clean) is not np.ndarray or clean.dtype != np.float64:
        raise ValueError("clean must be a float64 ndarray")
    if clean.ndim != 3 or clean.shape[1:] != (2, 10):
        raise ValueError("clean must have shape (N, 2, 10)")
    n = clean.shape[0]
    if not np.all(np.isfinite(clean)) or np.any(clean < 0.0) or np.any(clean > 1.0):
        raise ValueError("clean must be finite in [0, 1]")

    if type(units) is not np.ndarray:
        raise ValueError("units must be an ndarray")
    if not np.issubdtype(units.dtype, np.integer) or np.issubdtype(units.dtype, np.bool_):
        raise ValueError("units must be a non-bool integer ndarray")
    if units.ndim != 1 or units.shape[0] != n:
        raise ValueError("units must have shape (N,)")
    unique_units = np.unique(units)
    k = int(unique_units.size)
    if k < 2 or not np.array_equal(unique_units, np.arange(k)):
        raise ValueError("units must cover 0..K-1 with K >= 2")

    if type(motion_long) is not np.ndarray or motion_long.dtype != np.bool_:
        raise ValueError("motion_long must be a bool ndarray")
    if motion_long.ndim != 1 or motion_long.shape[0] != n:
        raise ValueError("motion_long must have shape (N,)")

    if type(signal) is not float or not math.isfinite(signal) or not -1.0 <= signal <= 1.0:
        raise ValueError("signal must be a finite built-in float in [-1, 1]")
    if type(copy_mse) is not float or not math.isfinite(copy_mse) or not 0.0 < copy_mse <= 1.0:
        raise ValueError("copy_mse must be a finite built-in float in (0, 1]")
    if type(chunk) is not int or not 1 <= chunk <= 128:
        raise ValueError("chunk must be a built-in int in 1..128")

    u = np.ascontiguousarray(units, dtype=np.int64)
    counts = np.bincount(u, minlength=k)
    video = clean.mean(axis=2)

    def unit_mean(values):
        weights = np.ascontiguousarray(values, dtype=np.float64)
        return np.bincount(u, weights=weights, minlength=k) / counts

    unit_short = unit_mean(video[:, 0])
    unit_long = unit_mean(video[:, 1])
    motion_video = np.where(motion_long, video[:, 1], video[:, 0])
    unit_motion = unit_mean(motion_video)
    unit_long_rate = unit_mean(motion_long.astype(np.float64))

    main_long = signal > 0.05 * copy_mse
    window = 10 if main_long else 2
    unit_main = np.column_stack((
        unit_short,
        unit_long,
        unit_long if main_long else unit_short,
        unit_motion,
    ))
    point = unit_main.mean(axis=0)
    ref = np.minimum(point[0], point[1])
    point_excess = point - ref
    gain = float(point[0] - point[1])

    # Reuse one RNG so chunked draws match the full 2000 x K order.
    rng = np.random.default_rng(731)
    boot = np.empty((_BOOT, 4), dtype=np.float64)
    for start in range(0, _BOOT, chunk):
        stop = min(start + chunk, _BOOT)
        idx = rng.integers(0, k, size=(stop - start, k), dtype=np.int64)
        boot[start:stop] = unit_main[idx].mean(axis=1)

    boot_ref = np.minimum(boot[:, 0], boot[:, 1])
    boot_excess = boot - boot_ref[:, None]
    risk_ci = np.quantile(boot, [0.025, 0.975], axis=0, method="linear").T
    excess_ci = np.quantile(boot_excess, [0.025, 0.975], axis=0, method="linear").T
    gain_ci = np.quantile(boot[:, 0] - boot[:, 1], [0.025, 0.975], method="linear")

    p_short = float(point[0])
    p_long = float(point[1])
    p_motion = float(point[3])
    long_rate = float(unit_long_rate.mean())
    costs = []
    for percent in range(11):
        c = (percent / 100) * copy_mse
        shuffle_long = signal > c
        win = 10 if shuffle_long else 2
        r_long = p_long + c
        r_shuffle = r_long if shuffle_long else p_short
        r_motion = p_motion + c * long_rate
        risk = [p_short, r_long, r_shuffle, r_motion]
        ref_cost = min(risk[0], risk[1])
        excess = [float(value - ref_cost) for value in risk]
        costs.append({
            "percent": int(percent),
            "window": int(win),
            "risk": [float(value) for value in risk],
            "excess": excess,
        })

    return {
        "window": window,
        "risk": point.tolist(),
        "excess": point_excess.tolist(),
        "risk_ci": risk_ci.tolist(),
        "excess_ci": excess_ci.tolist(),
        "gain": gain,
        "gain_ci": gain_ci.tolist(),
        "costs": costs,
    }
