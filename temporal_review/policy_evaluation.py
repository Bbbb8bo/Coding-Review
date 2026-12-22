"""Freeze decisions without scoring targets, then score paired clean errors by unit."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from .multiseed import ACTIONS, POLICIES, SEEDS, intervals, policy_summary, require
from .probe_statistics import classify


@dataclass(frozen=True)
class Rule:
    dataset: str
    family: str
    seed: int
    steps: tuple[int, int]
    threshold: float
    signal: float
    copy: float

    def __post_init__(self):
        require(self.dataset in ("MovingMNIST", "KTH") and
                self.family in ("convlstm", "simvp_lite_v1"), "model")
        require(type(self.seed) is int and self.seed in SEEDS, "seed")
        require(type(self.steps) is tuple and len(self.steps) == 2 and
                all(type(t) is int and 0 <= t <= 3000 and t % 150 == 0 for t in self.steps), "steps")
        require(all(type(t) is float and math.isfinite(t) for t in
                    (self.threshold, self.signal, self.copy)), "numeric parameters")
        require(0 <= self.threshold <= 1 and -1 <= self.signal <= 1 and 0 < self.copy <= 1, "range")

    def window(self, percent=5):
        require(type(percent) is int and 0 <= percent <= 10, "percent")
        return 10 if self.signal > percent / 100 * self.copy else 2

    def record(self):
        return dict(dataset=self.dataset, family=self.family, seed=self.seed, steps=list(self.steps),
                    motion_threshold=self.threshold, select_S=self.signal, select_C=self.copy,
                    shuffle_window=self.window(), sensitivity=[self.window(p) for p in (2, 5, 10)],
                    penalty_windows=[self.window(p) for p in range(11)])

    @classmethod
    def from_record(cls, row):
        rule = cls(row["dataset"], row["family"], row["seed"], tuple(row["steps"]),
                   row["motion_threshold"], row["select_S"], row["select_C"])
        require(json.dumps(rule.record(), sort_keys=True) == json.dumps(row, sort_keys=True), "rule binding")
        return rule


@dataclass(frozen=True)
class Assignment:
    rule: Rule
    clip_ids: tuple[str, ...]
    motion_long: tuple[bool, ...]

    def digest(self):
        data = [self.rule.record(), self.clip_ids, self.motion_long]
        return hashlib.sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def assign(rule, clip_ids, motion):
    """Only input-derived motion and the selection rule are accepted here."""
    require(isinstance(rule, Rule), "rule")
    ids = tuple(clip_ids)
    require(len(ids) > 0 and all(type(i) is str and i for i in ids) and len(set(ids)) == len(ids), "IDs")
    require(isinstance(motion, np.ndarray) and motion.dtype == np.float64 and motion.shape == (len(ids),)
            and np.all((motion >= 0) & (motion <= 1)), "motion")
    return Assignment(rule, ids, tuple((motion > rule.threshold).tolist()))


def _unit_means(x, units):
    return np.stack([x[units == k].mean(axis=0) for k in np.unique(units)])


def _valid_window(x):
    axis = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-axis ** 2 / (2 * 1.5 ** 2))
    kernel /= kernel.sum()
    for dim in (-1, -2):
        blocks = np.lib.stride_tricks.sliding_window_view(x, 11, axis=dim)
        x = np.einsum("...k,k->...", blocks, kernel)
    return x


def frame_ssim(pred, target):
    """One score per grayscale frame, valid 11x11 Gaussian, population moments."""
    require(isinstance(pred, np.ndarray) and isinstance(target, np.ndarray)
            and pred.shape == target.shape and pred.ndim >= 2 and pred.size > 0
            and min(pred.shape[-2:]) >= 11, "frame shape")
    for v in (pred, target):
        require(v.dtype.kind == "f" and np.all((v >= 0) & (v <= 1)), "frame range")
    a, b = pred.astype(np.float64), target.astype(np.float64)
    x, y = _valid_window(a), _valid_window(b)
    vx = _valid_window(a*a) - x*x
    vy = _valid_window(b*b) - y*y
    cov = _valid_window(a*b) - x*y
    value = (2*x*y + .01**2) * (2*cov + .03**2) / ((x*x + y*y + .01**2) * (vx + vy + .03**2))
    return value.mean(axis=(-2, -1))


def _relative(value, draws, base, base_draws):
    if base <= 1e-12 or np.any(base_draws <= 1e-12):
        return None
    limits = intervals(draws / base_draws)
    return dict(value=float(value / base), interval=limits,
                bands=[classify(*limits, p / 100) for p in range(21)])


def _profile(v):
    best = min(v[:2])
    return {label: dict(risk=float(x), excess=float(x - best))
            for label, x in zip(POLICIES, v, strict=True)}


def score(decision, expected_digest, clip_ids, units, mse, *, mae=None, ssim=None, actions=None):
    """Score two clean predictors using the earlier assignment. Only the caller reads data.

    The caller must first verify the independent split and paired checkpoint identities.
    Each metric array is [clips, 2, 10], with the short window first.
    """
    require(isinstance(decision, Assignment) and decision.digest() == expected_digest, "decision binding")
    ids = tuple(clip_ids)
    n = len(ids)
    require(ids == decision.clip_ids and len(set(ids)) == n and n >= 2, "order")
    require(isinstance(units, np.ndarray) and units.dtype.kind in "iu" and units.shape == (n,), "units")
    require(len(decision.motion_long) == n and all(type(v) is bool for v in decision.motion_long), "mask")
    rule = decision.rule
    mask = np.asarray(decision.motion_long)
    for label, values, lower in (("mse", mse, 0.), ("mae", mae, 0.), ("ssim", ssim, -1.)):
        if values is None and label != "mse":
            continue
        require(isinstance(values, np.ndarray) and values.shape == (n, 2, 10) and values.dtype == np.float64
                and np.all((values >= lower) & (values <= 1.)), "metric")
    if mae is not None:
        require(np.all(mae**2 <= mse + 1e-12) and np.all(mse <= mae + 1e-12), "MSE/MAE")
    paired = mse.mean(2)
    report = policy_summary(paired, units, mask, rule.signal, rule.copy)
    require(report["window"] == rule.window(), "frozen window")
    output = report["policies"]
    choose_long = np.column_stack((np.zeros(n, bool), np.ones(n, bool),
                                   np.full(n, rule.window() == 10, dtype=bool), mask))

    def select(v):
        return np.where(choose_long[:, :, None], v[:, 1:2], v[:, 0:1])

    by_unit = _unit_means(select(mse), units)
    per = by_unit.mean(2)
    point = per.mean(0)
    count = len(per)
    draws = np.random.default_rng(731).integers(0, count, (2000, count))
    sampled = per[draws].mean(1)
    gain = point[0] - point[1]
    gain_draws = sampled[:, 0] - sampled[:, 1]
    report["gain"] = dict(value=float(gain), interval=intervals(gain_draws),
                          relative=_relative(gain, gain_draws, point[0], sampled[:, 0]))
    for i, label in enumerate(POLICIES):
        item = output[label]
        require(abs(point[i] - item["risk"]) < 1e-12, "paired loss")
        item["horizons"] = {str(h): float(by_unit[:, i, h-1].mean()) for h in (1, 5, 10)}
        item["relative_excess"] = _relative(item["excess"], sampled[:, i] - sampled[:, :2].min(1),
                                            point[0], sampled[:, 0])
        item["above_threshold"] = item["excess"] > .05 * rule.copy
    for name, values in (("mae", mae), ("ssim", ssim)):
        if values is not None:
            vals = _unit_means(select(values), units).mean(axis=(0, 2))
            for label, v in zip(POLICIES, vals, strict=True):
                output[label][name] = float(v)
    levels = {}
    for p in (2, 5, 10):
        w = rule.window(p)
        risk = point[int(w == 10)]
        levels[str(p)] = dict(window=w, disagreement=bool((w == 10) != (gain > p/100*rule.copy)),
                              risk=float(risk), excess=float(risk - min(point[:2])))
    report["sensitivity"] = levels
    report["assignment"] = expected_digest
    if count == 4:
        report["individuals"] = [_profile(v) for v in per]
        report["leave_one_out"] = [_profile(np.delete(per, k, axis=0).mean(0)) for k in range(count)]
    if actions is not None:
        require(rule.dataset == "KTH" and count == 4 and actions.shape == (n,) and actions.dtype.kind in "iu"
                and np.array_equal(np.unique(actions), np.arange(len(ACTIONS))), "actions")
        report["actions"] = {}
        values = select(mse).mean(axis=2)
        for k, name in enumerate(ACTIONS):
            take = actions == k
            require(len(np.unique(units[take])) == count, "missing action/subject")
            report["actions"][name] = _profile(_unit_means(values[take], units[take]).mean(0))
    return report
