"""Nine-subject, six-action numerical profiles for KTH diagnostics.

All inputs are in-memory values.  Row metadata fixes the subject and action
membership, while ``mse`` stores nine channels over ten temporal steps for each
row.  Aggregation is always two-stage: clips are averaged within a subject
first, and subjects are then weighted equally.
"""

from __future__ import annotations

import numpy as np

SUBJECTS = (
    "person02",
    "person03",
    "person05",
    "person06",
    "person07",
    "person08",
    "person09",
    "person10",
    "person22",
)
ACTIONS = (
    "boxing",
    "handclapping",
    "handwaving",
    "jogging",
    "running",
    "walking",
)

_SUBJECT_SET = frozenset(SUBJECTS)
_ACTION_SET = frozenset(ACTIONS)
_REQUIRED_PAIRS = frozenset(
    (subject, action) for subject in SUBJECTS for action in ACTIONS
)


def _validate_rows(rows, label):
    if type(rows) is not list and type(rows) is not tuple:
        raise ValueError(f"{label} must be a built-in list or tuple")
    if len(rows) == 0:
        raise ValueError(f"{label} must be non-empty")

    normalized = []
    seen_clips = set()
    seen_pairs = set()
    for index, row in enumerate(rows):
        if type(row) is not list and type(row) is not tuple:
            raise ValueError(
                f"{label}[{index}] must be a built-in list or tuple"
            )
        if len(row) != 3:
            raise ValueError(f"{label}[{index}] must contain exactly three fields")

        clip_id, subject, action = row
        fields = (
            ("clip_id", clip_id),
            ("subject", subject),
            ("action", action),
        )
        for field_name, value in fields:
            if type(value) is not str:
                raise ValueError(
                    f"{label}[{index}].{field_name} must be a built-in str"
                )
            if value == "" or value.strip() != value:
                raise ValueError(
                    f"{label}[{index}].{field_name} must be non-empty without "
                    "leading or trailing whitespace"
                )

        if clip_id in seen_clips:
            raise ValueError(f"duplicate clip_id in {label}: {clip_id!r}")
        seen_clips.add(clip_id)

        if subject not in _SUBJECT_SET:
            raise ValueError(f"invalid subject in {label}[{index}]: {subject!r}")
        if action not in _ACTION_SET:
            raise ValueError(f"invalid action in {label}[{index}]: {action!r}")

        seen_pairs.add((subject, action))
        normalized.append((clip_id, subject, action))

    if seen_pairs != _REQUIRED_PAIRS:
        missing_count = len(_REQUIRED_PAIRS - seen_pairs)
        raise ValueError(
            f"{label} must cover all 54 subject-action combinations; "
            f"missing {missing_count}"
        )

    return normalized


def _validate_mse(mse, row_count):
    if type(mse) is not np.ndarray:
        raise ValueError("mse must be a numpy.ndarray")
    if mse.dtype != np.dtype(np.float64):
        raise ValueError("mse must have dtype float64")
    if mse.shape != (row_count, 9, 10):
        raise ValueError(f"mse must have shape ({row_count}, 9, 10)")
    if not np.isfinite(mse).all():
        raise ValueError("mse must contain only finite values")
    if np.any(mse < 0.0) or np.any(mse > 1.0):
        raise ValueError("mse values must lie in [0, 1]")


def _validate_motion_long(motion_long, row_count):
    if type(motion_long) is not np.ndarray:
        raise ValueError("motion_long must be a numpy.ndarray")
    if motion_long.dtype != np.dtype(np.bool_):
        raise ValueError("motion_long must have dtype bool")
    if motion_long.shape != (row_count,):
        raise ValueError(f"motion_long must have shape ({row_count},)")


def kth_profiles(expected, observed, mse, motion_long, shuffle_window):
    """Build overall, per-subject, leave-one-out, and per-action profiles.

    ``expected`` and ``observed`` must be identical, non-empty, row-by-row
    metadata lists covering every subject-action combination.  ``mse`` has
    shape ``(N, 9, 10)`` with channels ``short``, ``long``, ``shuffle1`` through
    ``shuffle5``, ``reverse``, and ``fill``.  The ten temporal steps are
    averaged first; ``Ep`` is the average of the five shuffle channels.
    ``reverse`` and ``fill`` never enter the main columns.

    The four aggregated columns are clean short (``E2``), clean long
    (``E10``), ``Ep``, and the per-row choice between long and short indicated
    by ``motion_long`` (``motion_risk``).  Each column is averaged within each
    subject and then averaged with equal weight over subjects.  Derived values
    are computed after each aggregation, never by selecting per clip or per
    subject beforehand.
    """
    expected_rows = _validate_rows(expected, "expected")
    observed_rows = _validate_rows(observed, "observed")
    if expected_rows != observed_rows:
        raise ValueError(
            "expected and observed must match row by row in the same order"
        )

    if type(shuffle_window) is not int or shuffle_window not in (2, 10):
        raise ValueError("shuffle_window must be the built-in int 2 or 10")

    row_count = len(expected_rows)
    _validate_mse(mse, row_count)
    _validate_motion_long(motion_long, row_count)

    step_means = mse.mean(axis=2)
    short_values = step_means[:, 0]
    long_values = step_means[:, 1]
    ep_values = step_means[:, 2:7].mean(axis=1)
    motion_values = np.where(motion_long, long_values, short_values)

    subject_indices = {subject: [] for subject in SUBJECTS}
    pair_indices = {
        (subject, action): []
        for subject in SUBJECTS
        for action in ACTIONS
    }
    for index, (_, subject, action) in enumerate(expected_rows):
        subject_indices[subject].append(index)
        pair_indices[(subject, action)].append(index)

    def component(indices):
        return (
            float(np.mean(short_values[indices])),
            float(np.mean(long_values[indices])),
            float(np.mean(ep_values[indices])),
            float(np.mean(motion_values[indices])),
        )

    subject_components = {
        subject: component(subject_indices[subject]) for subject in SUBJECTS
    }
    action_components = {
        action: {
            subject: component(pair_indices[(subject, action)])
            for subject in SUBJECTS
        }
        for action in ACTIONS
    }

    def equal_subject_average(components):
        count = len(components)
        return tuple(
            float(
                sum(component_values[column] for component_values in components)
                / count
            )
            for column in range(4)
        )

    def make_profile(values):
        e2, e10, ep, motion_risk = (float(value) for value in values)
        s_value = ep - e10
        g_value = e2 - e10
        d_value = ep - e2
        shuffle_risk = e2 if shuffle_window == 2 else e10
        best_fixed = min(e2, e10)
        shuffle_excess = shuffle_risk - best_fixed
        motion_excess = motion_risk - best_fixed
        return {
            "E2": e2,
            "E10": e10,
            "Ep": ep,
            "S": float(s_value),
            "G": float(g_value),
            "D": float(d_value),
            "shuffle_risk": float(shuffle_risk),
            "motion_risk": motion_risk,
            "best_fixed": float(best_fixed),
            "shuffle_excess": float(shuffle_excess),
            "motion_excess": float(motion_excess),
        }

    overall_component = equal_subject_average(
        [subject_components[subject] for subject in SUBJECTS]
    )
    individuals = {
        subject: make_profile(subject_components[subject])
        for subject in SUBJECTS
    }
    leave_one_out = {
        removed: make_profile(
            equal_subject_average(
                [
                    subject_components[subject]
                    for subject in SUBJECTS
                    if subject != removed
                ]
            )
        )
        for removed in SUBJECTS
    }
    actions = {
        action: make_profile(
            equal_subject_average(
                [
                    action_components[action][subject]
                    for subject in SUBJECTS
                ]
            )
        )
        for action in ACTIONS
    }

    return {
        "overall": make_profile(overall_component),
        "individuals": individuals,
        "leave_one_out": leave_one_out,
        "actions": actions,
    }
