"""Paired, unit-weighted summaries of clean and intervened selection errors."""
from __future__ import annotations

import math

import numpy as np

from .probe_effects import summarize

LEVELS = (0.02, 0.05, 0.10)
CONTRASTS = ("S", "G", "D")


def _check(value, field):
    if not value:
        raise ValueError(field)


def _reduce(x):
    # Columns are E2, E10, Ep, Ecopy. Subtract after aggregation.
    return np.stack((x[..., 2] - x[..., 1], x[..., 0] - x[..., 1],
                     x[..., 2] - x[..., 0]), axis=-1)


def classify(lo, hi, delta):
    """Closed practical band, strict decision outside the band."""
    _check(all(math.isfinite(t) for t in (lo, hi, delta)) and lo <= hi and delta >= 0, "interval")
    if lo > delta:
        return "positive"
    if hi < -delta:
        return "negative"
    if lo >= -delta and hi <= delta:
        return "inside"
    return "uncertain"


def _descriptive(values):
    e2, e10, ep, ref = map(float, values)
    result = dict(E2=e2, E10=e10, Ep=ep, copy=ref)
    result.update(zip(CONTRASTS, (ep - e10, e2 - e10, ep - e2), strict=True))
    return result


def _effect_report(data, draws, individuals):
    unit_mean = data.mean(axis=0)
    resampled = data[draws].mean(axis=1)
    out = _descriptive(unit_mean)
    eff = _reduce(resampled)
    raw = _reduce(data)
    _check(np.max(np.abs(eff[:, 0] - eff[:, 1] - eff[:, 2])) < 1e-12, "S-G=D")
    intervals = np.quantile(eff, [0.025, 0.975], axis=0, method="linear")
    out["intervals"] = {k: intervals[:, i].tolist() for i, k in enumerate(CONTRASTS)}
    out["positive_units"] = {k: int((raw[:, i] > 0).sum()) for i, k in enumerate(CONTRASTS)}
    out["relative"] = {}
    for i, k in enumerate(CONTRASTS):
        if out["E2"] <= 1e-12 or np.any(resampled[:, 0] <= 1e-12):
            out["relative"][k] = None
        else:
            ratios = eff[:, i] / resampled[:, 0]
            out["relative"][k] = dict(value=out[k] / out["E2"],
                                      interval=np.quantile(ratios, [.025, .975], method="linear").tolist())
    out["bands"] = {}
    for fraction in LEVELS:
        delta = fraction * out["copy"]
        out["bands"][str(fraction)] = dict(
            delta=delta, **{k: classify(*out["intervals"][k], delta) for k in CONTRASTS})
    if individuals:
        out["by_unit"] = [_descriptive(row) for row in data]
        out["omit_one"] = [_descriptive(np.delete(data, i, axis=0).mean(axis=0)) for i in range(len(data))]
    return out


def probe_summary(mse, mae, copy_mse, unit):
    """Analyze one complete pair. Units are local contiguous integer labels.

    Shapes are [clips, 9, 10], [clips, 9, 10], [clips, 10], [clips].
    Order is clean short, clean long, five shuffles, reverse, fill.
    """
    n = len(unit)
    _check(isinstance(unit, np.ndarray) and unit.dtype.kind in "iu" and unit.shape == (n,), "units")
    distinct = np.unique(unit)
    _check(len(distinct) >= 2 and np.array_equal(distinct, np.arange(len(distinct))), "unit labels")
    for arr, shape in ((mse, (n, 9, 10)), (mae, (n, 9, 10)), (copy_mse, (n, 10))):
        _check(isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.shape == shape, "error array")
        _check(np.isfinite(arr).all() and arr.min() >= 0 and arr.max() <= 1, "error range")
    _check(np.all(mae * mae <= mse + 1e-12) and np.all(mse <= mae + 1e-12), "MSE/MAE")
    groups = [np.flatnonzero(unit == k) for k in distinct]
    draws = np.random.default_rng(731).integers(0, len(groups), (2000, len(groups)))
    # Each repetition contributes equally within a clip, regardless of changed pixels.
    def collapse(arr):
        return np.stack((arr[:, 0], arr[:, 1], arr[:, 2:7].mean(axis=1),
                         arr[:, 7], arr[:, 8]), axis=1)
    by_clip = np.concatenate([collapse(mse), copy_mse[:, None, :]], axis=1)
    by_unit = np.stack([by_clip[g].mean(axis=0) for g in groups])
    clip_mae = collapse(mae)
    abs_mae = np.stack([clip_mae[g].mean(axis=0) for g in groups]).mean(axis=0)
    result = dict(clips=n, units=len(distinct), conditions={})
    for column, label in enumerate(("shuffle", "reverse", "fill"), start=2):
        paired = by_unit[:, [0, 1, column, 5], :]
        detail = _effect_report(paired.mean(axis=2), draws, len(distinct) == 4)
        detail["horizon"] = {str(h): _descriptive(paired[:, :, h - 1].mean(axis=0)) for h in (1, 5, 10)}
        detail["mae"] = dict(zip(("short", "long", "perturbed"), abs_mae[[0, 1, column]].mean(axis=1).tolist(),
                                 strict=True))
        result["conditions"][label] = detail
    # Independent scalar implementation. This also defines the threshold rule at numerical ties.
    records = [dict(clip=i, unit=str(int(unit[i])), short=math.fsum(x[0])/10, long=math.fsum(x[1])/10,
                    shuffle=[math.fsum(v)/10 for v in x[2:7]], copy=math.fsum(copy_mse[i])/10)
               for i, x in enumerate(mse)]
    main = result["conditions"]["shuffle"]
    result["choices"] = {}
    for f in LEVELS:
        check = summarize(records, fraction=f)
        _check(all(abs(check[k] - main[k]) < 1e-12 for k in ("E2", "E10", "Ep", "copy", *CONTRASTS)),
               "scalar replay")
        _check(check["window"] == (10 if main["S"] > main["bands"][str(f)]["delta"] else 2), "threshold")
        result["choices"][str(f)] = check["window"]
    result["window"] = result["choices"]["0.05"]
    return result
