"""Fixed-roster differences in forecast MSE. No access to images or checkpoints.

A and P can overlap. Reweight the groups within each roster separately.
These are stability intervals for the selected groups, not population CIs.
"""
import re
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .speed_pairs import canonical, digest, permission

SEEDS = (2024, 2025, 2026)
MODELS = ("SimVP-Lite", "ConvLSTM")
SCORES = ("e2", "e10", "copy", "flow")
DRAWS = 20_000


def _ratio(x, reference):
    return float(x / reference) if reference > 1e-12 else None


@dataclass(frozen=True)
class Bindings:
    """External evidence: one input digest per clip and one run per model/seed.

    The run digest binds both window checkpoints, model, seed and configuration.
    The score digests come from the original producer before merging any tables.
    Never generate this index from the candidate table under review.
    """
    clips: dict
    runs: dict
    results: dict
    a_order: tuple
    p_order: tuple

    def __post_init__(self):
        object.__setattr__(self, "a_order", tuple(self.a_order))
        object.__setattr__(self, "p_order", tuple(self.p_order))
        for key in ("clips", "runs", "results"):
            object.__setattr__(self, key, MappingProxyType(dict(getattr(self, key))))


def row_id(g, speed, clip_id, model, seed, run_id):
    return digest(canonical([g, speed, clip_id, model, seed, run_id, SCORES, list(range(1, 11))]).encode())


def score_id(fingerprint, scores):
    return digest(fingerprint.encode("ascii") + scores.astype("<f8", copy=False).tobytes())


def _assemble(a, p, evidence, records):
    # A shared original has one record per model and seed, never two.
    flags = permission(len(a), len(p))
    if flags == "stop" or (flags == "A_only" and p):
        raise ValueError("incomplete A or ineligible P")
    for groups in (a, p):
        if not isinstance(groups, (list, tuple)) or len(set(groups)) != len(groups):
            raise ValueError("expected ordered unique groups")
        if any(type(g) is not str or not g for g in groups):
            raise ValueError("group")
    clips = [(g, 1) for g in dict.fromkeys([*a, *p])] + [(g, 2) for g in p]
    if not isinstance(evidence, Bindings):
        raise ValueError("external evidence required")
    if tuple(a) != evidence.a_order or tuple(p) != evidence.p_order:
        raise ValueError("roster differs from the frozen order or assignment")
    bindings = evidence.clips
    matrix = {(model, z) for model in MODELS for z in SEEDS}
    if (set(evidence.runs) != matrix or len(set(evidence.runs.values())) != len(matrix)
            or any(type(z) is not int or not re.fullmatch("[a-f0-9]{64}", h)
                   for (_, z), h in evidence.runs.items())
            or len(evidence.results) != len(clips)*len(matrix)
            or any(type(z) is not int or type(s) is not int for _, s, _, z in evidence.results)):
        raise ValueError("run or score receipt count")
    if (set(bindings) != set(clips) or len(set(bindings.values())) != len(clips)
            or any(type(s) is not int or not re.fullmatch("[a-f0-9]{64}", bindings[g, s])
                   for g, s in bindings)):
        raise ValueError("wrong physical clip bindings")
    data = np.empty((len(clips), len(MODELS), len(SEEDS), 10, len(SCORES)), np.float64)
    seen = set()
    position = {k: i for i, k in enumerate(clips)}
    for record in records:
        g, s, model, seed, fingerprint, horizons, scores = record
        if (type(s) is not int or (g, s) not in position
                or type(seed) is not int or seed not in SEEDS or model not in MODELS):
            raise ValueError("unknown clip, binding, model or seed")
        expected = row_id(g, s, bindings[g, s], model, seed, evidence.runs[model, seed])
        if type(fingerprint) is not str or fingerprint != expected:
            raise ValueError("row binding differs from input and model/seed manifest")
        if (type(horizons) not in (list, tuple) or any(type(t) is not int for t in horizons)
                or tuple(horizons) != tuple(range(1, 11))):
            raise ValueError("horizon must be steps 1..10")
        key = (position[g, s], MODELS.index(model), SEEDS.index(seed))
        if key in seen:
            raise ValueError("duplicate record")
        seen.add(key)
        if (not isinstance(scores, np.ndarray) or scores.dtype != np.float64
                or scores.shape != (10, 4) or not np.isfinite(scores).all()
                or (scores < 0).any() or (scores > 1).any()):
            raise ValueError("expected finite per-step MSE in [0,1] as float64")
        if score_id(expected, scores) != evidence.results.get((g, s, model, seed)):
            raise ValueError("score binding differs from producer receipt")
        data[key] = scores
    if len(seen) != len(clips)*len(MODELS)*len(SEEDS):
        raise ValueError("missing score")
    if not (data[..., 2:] == data[:, :1, :1, :, 2:]).all():
        raise ValueError("control errors differ across seeds or models")
    def arm(groups, s):
        return data[[position[g, s] for g in groups]]
    return flags, arm(a, 1), arm(p, 1), arm(p, 2)


def _resample(effects, seed):
    # [group, quantity, model, seed], paired columns use identical group draws.
    rng = np.random.Generator(np.random.PCG64(seed))
    n = len(effects)
    out = np.empty((DRAWS, *effects.shape[1:]), dtype=np.float64)
    for first in range(0, DRAWS, 100):
        block = out[first:first+100]
        index = rng.integers(n, size=(len(block), n))
        block[:] = effects[index].mean(axis=1)
    pooled = np.quantile(out.mean(axis=-1), [.00625, .99375], axis=0, method="linear")
    individual = np.quantile(out, [.025, .975], axis=0, method="linear")
    return pooled, individual


def _effect_report(values, reference, bounds, seed_bounds, scores=None):
    points = values.mean(axis=0)
    rows = {}
    for k, seed in enumerate(SEEDS):
        row = dict(estimate=float(points[k]), relative=_ratio(points[k], reference[k]),
                   stability95=seed_bounds[:, k].tolist())
        if scores is not None:
            steps = scores[:, k].mean(axis=0)
            mean = steps.mean(axis=0)
            copy = bool(min(mean[:2]) > mean[2])
            flow = bool(min(mean[:2]) > mean[3])
            row.update(mean=dict(zip(SCORES, mean.tolist())),
                       steps={str(t): dict(zip(SCORES, steps[t-1].tolist())) for t in (1, 5, 10)},
                       worse_than_copy=copy, worse_than_flow=flow, fit_warning=copy and flow)
        rows[str(seed)] = row
    average = float(values.mean(axis=-1).mean())
    return dict(estimate=average, relative=_ratio(average, reference.mean()),
                seed_sd=float(points.std(ddof=1)), stability98_75=bounds.tolist(), seeds=rows)


def _direction(item, sign):
    low, high = item["stability98_75"]
    return (low > 0 if sign == 1 else high < 0) and all(
        sign * r["estimate"] > 0 for r in item["seeds"].values())


def summarize(a, p, bindings, records):
    """Use ordered frozen group names and independent producer Bindings.

    Each row is (group, speed, model, seed, ID, horizons, MSE[10,4]).
    An ID binds group, condition, input, model, seed and paired run identity.
    When fewer than 256 pairs qualify, provide A alone with p=().
    """
    flags, original, slow, fast = _assemble(a, p, bindings, records)
    report = {name: {} for name in MODELS}
    def add(names, arms, seed):
        errors = [s.mean(axis=3) for s in arms]
        effects = [s[..., 0] - s[..., 1] for s in errors]
        if len(arms) == 2:
            effects.append(effects[1] - effects[0])
        pooled, per_seed = _resample(np.stack(effects, axis=1), seed)
        for j, key in enumerate(names):
            for m, name in enumerate(MODELS):
                denom = errors[0 if key == "delta" else j][:, m, :, 0].mean(axis=0)
                scores = None if key == "delta" else arms[j][:, m]
                report[name][key] = _effect_report(effects[j][:, m], denom, pooled[:, j, m],
                                                    per_seed[:, j, m], scores)
    add(["A"], [original], 41001)
    if p:
        add(["P1", "P2", "delta"], [slow, fast], 41002)
    main = report[MODELS[0]]
    same = _direction(main["A"], 1)
    flip = flags == "full" and same and all(
        _direction(main[k], s) for k, s in (("P1", 1), ("P2", -1), ("delta", -1)))
    return dict(eligibility=flags, A_positive=same, paired_reversal=flip,
                delta_negative=flags == "full" and _direction(main["delta"], -1),
                estimand="fixed_rosters_only", models=report)
