"""Action-balanced calibration when the numbers of eligible groups differ.

Only counts enter the calibration. Example order is by action, then group.
The code that supplies real examples must first verify their identities.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class CalibrationLayout:
    train_counts: tuple[int, ...]
    selection_counts: tuple[int, ...]

    def __post_init__(self):
        for counts, limit in ((self.train_counts, 14), (self.selection_counts, 3)):
            _check(type(counts) is tuple and len(counts) == 101, "101 actions required")
            _check(all(type(n) is int and 1 <= n <= limit for n in counts), "group count")

    @property
    def sizes(self):
        return sum(self.train_counts), sum(self.selection_counts)

    def payload(self):
        """Allow only the two count arrays in the synthetic calibration input."""
        return {"train_counts": list(self.train_counts), "selection_counts": list(self.selection_counts)}

    @classmethod
    def load(cls, data):
        _check(type(data) is dict and data.keys() == {"train_counts", "selection_counts"}, "unexpected fields")
        _check(all(type(values) is list for values in data.values()), "expected arrays")
        return cls(tuple(data["train_counts"]), tuple(data["selection_counts"]))

    def selection_mean(self, losses):
        """Mean over groups within each action, then over the 101 actions."""
        a = np.asarray(losses)
        _check(a.dtype.kind == "f" and a.shape == (self.sizes[1],), "selection vector")
        _check(np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1, "clipped MSE")
        a = a.astype(np.float64, copy=False)
        start = 0
        means = []
        for n in self.selection_counts:
            means.append(a[start:start+n].mean())
            start += n
        return float(np.mean(means))


def calibration_layout(audit, actions):
    """Derive counts from an independently reconciled eligibility report.

    This is a structural check only. No authorization, scoring or training is
    implied. The caller must validate report identity against the study roster.
    """
    _check(type(actions) in (list, tuple) and len(actions) == 101 and
           all(type(a) is str and a for a in actions) and len(set(actions)) == 101, "action list")
    _check(type(audit) is dict and audit.get("status") == "eligible"
           and all(audit.get(k) == [] for k in ("missing", "single", "collisions")), "eligibility hold")
    expected = {"train": 14, "selection": 3, "evaluation": 7, "engineering": 1}
    counts = {role: {} for role in expected}
    _check(type(audit.get("counts")) is list and len(audit["counts"]) == 404, "action coverage")
    for row in audit["counts"]:
        _check(type(row) is list and len(row) == 4, "expected action, role, screened, eligible")
        name, role, screened, kept = row
        _check(type(name) is str and name in actions and type(role) is str and role in expected,
               "unexpected action or role")
        _check(name not in counts[role], "duplicate bucket")
        minimum = 0 if role == "engineering" else (2 if role == "evaluation" else 1)
        _check(type(screened) is int and screened == expected[role]
               and type(kept) is int and minimum <= kept <= screened, "invalid group counts")
        counts[role][name] = kept
    order = sorted(actions)
    return CalibrationLayout(tuple(counts["train"][a] for a in order),
                             tuple(counts["selection"][a] for a in order))
