"""Unit-paired selection diagnostics for the three fixed training seeds."""
from __future__ import annotations

from collections import defaultdict
from statistics import fmean, stdev

import numpy as np

from .probe_statistics import LEVELS, CONTRASTS, probe_summary

SEEDS = (2024, 2025, 2026)
POLICIES = ("short", "long", "shuffle", "motion")
ACTIONS = ("boxing", "handclapping", "handwaving", "jogging", "running", "walking")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def intervals(draws):
    return np.quantile(draws, (0.025, 0.975), axis=0, method="linear").T.tolist()


def policy_summary(errors, units, motion_long, s, copy):
    """Score fixed decisions on select. Hold the full-sample S decision fixed in draws.

    The fixed comparator is chosen once over the complete set of sampled units in
    each draw. A negative excess for a clip-adaptive policy is valid.
    """
    n = len(units)
    require(errors.shape == (n, 2) and np.isfinite(errors).all()
            and np.all((errors >= 0) & (errors <= 1)), "clean errors")
    require(motion_long.dtype == np.bool_ and motion_long.shape == (n,), "motion mask")
    require(np.isfinite(s) and -1 <= s <= 1 and 0 < copy <= 1, "scale")
    labels = np.unique(units)
    require(units.shape == (n,) and units.dtype.kind in "iu" and len(labels) >= 2
            and np.array_equal(labels, np.arange(len(labels))), "unit labels")
    x = np.column_stack((errors, np.where(motion_long, errors[:, 1], errors[:, 0]), motion_long))
    grouped = np.stack([x[units == u].mean(0) for u in labels])
    e2, e10, adaptive, share = grouped.T
    chosen = 10 if s > .05 * copy else 2
    selected = e10 if chosen == 10 else e2
    values = np.column_stack((e2, e10, selected, adaptive))
    rates = np.array([0., 1., float(chosen == 10), share.mean()])
    draws = np.random.default_rng(731).integers(0, len(labels), (2000, len(labels)))
    draws_mse = values[draws].mean(1)
    risk = values.mean(0)
    report = {"window": chosen, "policies": {}, "cost_curve": []}
    for j, label in enumerate(POLICIES):
        item = dict(risk=float(risk[j]), interval=intervals(draws_mse[:, j]), long_rate=float(rates[j]))
        for field, base, sampled in (
            ("minus_short", risk[0], draws_mse[:, 0]),
            ("minus_long", risk[1], draws_mse[:, 1]),
            ("excess", min(risk[:2]), draws_mse[:, :2].min(1)),
        ):
            item[field] = float(risk[j] - base)
            item[field + "_interval"] = intervals(draws_mse[:, j] - sampled)
        if len(labels) == 4:
            item["by_unit"] = values[:, j].tolist()
            item["omit_one"] = [float(np.delete(values[:, j], k).mean()) for k in labels]
        report["policies"][label] = item
    for percent in range(11):
        penalty = percent / 100 * copy
        use_long = s > penalty
        short, long = risk[0], risk[1] + penalty
        row = [short, long, long if use_long else short, risk[3] + penalty * rates[3]]
        report["cost_curve"].append(dict(percent=percent, penalty=penalty,
            window=10 if use_long else 2, risk=dict(zip(POLICIES, map(float, row), strict=True)),
            excess={k: float(v - min(short, long)) for k, v in zip(POLICIES, row, strict=True)}))
    return report


def action_effects(mse, units, actions):
    """Describe each action with equal weight for each of the four KTH subjects."""
    require(len(np.unique(units)) == 4 and actions.shape == units.shape
            and np.array_equal(np.unique(actions), np.arange(6)), "actions")
    scores = np.column_stack((mse[:, 0].mean(1), mse[:, 1].mean(1), mse[:, 2:7].mean((1, 2))))
    result = {}
    for code, label in enumerate(ACTIONS):
        mask = actions == code
        require(np.array_equal(np.unique(units[mask]), np.arange(4)), "incomplete action")
        by_person = np.stack([scores[mask & (units == k)].mean(0) for k in range(4)])
        a, b, p = map(float, by_person.mean(0))
        result[label] = dict(S=p-b, G=a-b, D=p-a, E2=a, E10=b, Ep=p, units=4, clips=int(mask.sum()))
    return result


def pair_report(mse, mae, copy_mse, units, motion_long, actions=None):
    summary = probe_summary(mse, mae, copy_mse, units)
    a = summary["conditions"]["shuffle"]
    policy = policy_summary(mse[:, :2].mean(2), units, motion_long, a["S"], a["copy"])
    require(summary["window"] == policy["window"], "policy window")
    for key, label in (("E2", "short"), ("E10", "long")):
        require(abs(a[key] - policy["policies"][label]["risk"]) < 1e-12, "fixed loss")
    decisions = {}
    for frac in LEVELS:
        threshold = frac * a["copy"]
        proposed, gain = a["S"] > threshold, a["G"] > threshold
        require(summary["choices"][str(frac)] == (10 if proposed else 2), "threshold")
        decisions[str(frac)] = dict(S_long=proposed, G_above=gain, disagreement=proposed != gain)
    return dict(summary=summary, decisions=decisions, policy=policy,
                actions={} if actions is None else action_effects(mse, units, actions))


def seed_statistics(rows):
    """One equally weighted observation per training seed for each exact role."""
    grouped = defaultdict(dict)
    for r in rows:
        key = (r["group"], r["cap"], r["role"])
        seed = r["seed"]
        require(type(seed) is int and seed in SEEDS and seed not in grouped[key], "duplicate or wrong seed")
        a = r["summary"]["conditions"]["shuffle"]
        m = {k: a[k] for k in ("E2", "E10", "Ep", "copy", *CONTRASTS)}
        for k in CONTRASTS:
            m[k + "_over_E2"] = a[k] / a["E2"] if a["E2"] > 1e-12 else None
            m[k + "_over_copy"] = a[k] / a["copy"]
        for label, data in r["policy"]["policies"].items():
            for field in ("risk", "excess", "long_rate"):
                m[label + "_" + field] = data[field]
        grouped[key][seed] = m
    require(bool(grouped), "empty grid")
    statistics = []
    for (group, cap, role), block in grouped.items():
        require(set(block) == set(SEEDS), "missing seed")
        require(len({x["copy"] for x in block.values()}) == 1, "copy drift")
        stats = {}
        for k in block[2024]:
            v = [block[s][k] for s in SEEDS]
            stats[k] = None if None in v else dict(mean=fmean(v), sample_sd=stdev(v))
        statistics.append(dict(group=group, cap=cap, role=role, metrics=stats))
    return statistics


def predictions(rows):
    """Return each seed's two point predictions using only the primary comparison."""
    selected = {}
    for r in rows:
        if (r["cap"], r["role"]) != (3000, "best"):
            continue
        ds, model = r["group"].split("/")
        if model == "simvp_lite_v1":
            key = (r["seed"], ds)
            require(key not in selected, "duplicate primary")
            selected[key] = r["summary"]["conditions"]["shuffle"]
    require(set(selected) == {(seed, ds) for seed in SEEDS for ds in ("KTH", "MovingMNIST")},
            "missing primary")
    results = []
    for seed in SEEDS:
        m, k = selected[seed, "MovingMNIST"], selected[seed, "KTH"]
        delta = 0.05 * k["copy"]
        results.append(dict(seed=seed, development_anchor=seed == 2024,
                            opposite_signs=m["D"] > 0 and k["D"] < 0,
                            kth_underselection=k["S"] <= delta < k["G"]))
    return results
