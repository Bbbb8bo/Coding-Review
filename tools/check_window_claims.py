"""Post hoc checks of aggregate claims from the existing per-frame MSE logs.

Run python -I -B tools/check_window_claims.py. Nothing is fitted, selected or
scored here. All thresholds, including unfavorable partitions, are retained.
"""
import json
import math
import sys
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from temporal_review.heldout_io import SEEDS, batches, file_hash, require, rule_index
from tools.replay_heldout import MANIFEST, RULES


def unit_losses(errors, units):
    """One MSE per unit and condition. Inputs are ordered by logged sample."""
    a = np.asarray(errors, dtype=np.float64)
    u = np.asarray(units)
    require(a.ndim == 3 and u.shape == (len(a),) and a.size > 0, "sample axes")
    require(np.isfinite(a).all() and (a >= 0).all(), "MSE")
    require(u.dtype.kind in "iu" and np.array_equal(np.unique(u), np.arange(len(np.unique(u)))),
            "unit indices")
    clips = a.mean(axis=2)
    sums = np.zeros((int(u.max()) + 1, a.shape[1]))
    np.add.at(sums, u, clips)
    return sums / np.bincount(u)[:, None]


def threshold_partitions(signal, gain):
    """All distinct partitions for choose-long iff signal > cutoff.

    A tied gain cannot incur an error. Equal signals cross together.
    """
    s, g = np.asarray(signal), np.asarray(gain)
    require(s.ndim == 1 and s.size and g.shape == s.shape, "paired gains")
    require(np.isfinite(s).all() and np.isfinite(g).all(), "finite inputs")
    rows = []
    for cut in [None, *np.unique(s).tolist()]:
        long = np.ones(len(s), dtype=bool) if cut is None else s > cut
        wrong = (long & (g < 0)) | (~long & (g > 0))
        rows.append(dict(cut_lower_inclusive=cut, long=int(long.sum()), errors=int(wrong.sum())))
    return rows


def count_patterns(gain):
    """Per-unit consensus across the frozen seed columns. Separate ties."""
    g = np.asarray(gain)
    require(g.ndim == 2 and g.size and np.isfinite(g).all(), "gain matrix")
    tie = (g == 0).any(axis=1)
    votes = (g[~tie] < 0).sum(axis=1)
    return dict(any_tied=int(tie.sum()),
                short_wins_histogram=np.bincount(votes, minlength=g.shape[1]+1).tolist())


def exact_mean_interval(values):
    """Inverted CDF, all n**n ordered unit resamples with replacement, n <= 9."""
    v = np.asarray(values, dtype=float)
    require(v.ndim == 1 and 1 <= len(v) <= 9 and np.isfinite(v).all(), "small sample only")
    n = len(v)
    mass = []
    for indices in combinations_with_replacement(range(n), n):
        counts = np.bincount(indices, minlength=n)
        weight = math.factorial(n) // math.prod(math.factorial(int(k)) for k in counts)
        mass.append((float(counts @ v / n), weight))
    x, w = zip(*sorted(mass))
    require(sum(w) == n**n, "bootstrap weights")
    # Inverse empirical CDF at exactly 1/40 and 39/40, with integer ranks.
    ranks = [(k * n**n + 39)//40 for k in (1, 39)]
    return [x[i] for i in np.searchsorted(np.cumsum(w), ranks)]


def audit():
    rules = ROOT / "results/public_policy/rules.json"
    require(file_hash(rules) == RULES, "rule checksum")
    expected = rule_index(json.loads(rules.read_bytes())["rules"])
    rows, grouped = [], {}
    for rule, units, _, _, _, x in batches(ROOT / "results/public_heldout", rules, MANIFEST):
        ds, family, seed = (rule[k] for k in ("dataset", "family", "seed"))
        losses = unit_losses(x[:, :, :, 0], units)
        g = losses[:, 0] - losses[:, 1]
        grouped.setdefault((ds, family), {})[seed] = g
        c = rule["select_C"]
        s_pct = 100 * rule["select_S"] / c
        gain = float(g.mean())
        # Repeat index refers to a set of per-clip permutations, not one global permutation.
        ds_by_slot = (losses[:, 2:7] - losses[:, :1]).mean(axis=0)
        row = dict(dataset=ds, family=family, seed=seed, signal_pct_C=s_pct,
                   window=rule["shuffle_window"], test_G=gain,
                   test_G_pct_C=100*gain/c, test_G_pct_E2=100*gain/float(losses[:, 0].mean()),
                   D_by_frozen_repeat=ds_by_slot.tolist(),
                   rule_minus_long=gain if rule["shuffle_window"] == 2 else 0.0)
        if ds == "KTH":
            require(len(g) == 9, "subject count")
            row["G_pct_C_enumerated_95"] = exact_mean_interval(100*g/c)
            row["G_pct_C_omit_one_range"] = [float(100*f((g.sum()-g)/8)/c)
                                               for f in (np.min, np.max)]
        rows.append(row)
    require(len(rows) == len(expected), "matrix coverage")
    patterns = {}
    for (ds, family), matrix in grouped.items():
        require(set(matrix) == set(SEEDS), "seed coverage")
        patterns[ds+'/'+family] = count_patterns(np.column_stack([matrix[k] for k in SEEDS]))
    sweeps = {}
    for family in sorted({r["family"] for r in rows}):
        subset = [r for r in rows if r["family"] == family]
        sweeps[family] = threshold_partitions([r["signal_pct_C"] for r in subset],
                                             [r["test_G"] for r in subset])
    return dict(analysis="post_hoc_fixed_checkpoints", settings=rows,
                patterns=patterns, common_threshold_partitions=sweeps)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
