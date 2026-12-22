"""Unit tests for nine-subject, six-action numerical profiles."""

import copy
import json
import unittest

import numpy as np

from temporal_review.kth_profiles import kth_profiles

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
PROFILE_KEYS = (
    "E2",
    "E10",
    "Ep",
    "S",
    "G",
    "D",
    "shuffle_risk",
    "motion_risk",
    "best_fixed",
    "shuffle_excess",
    "motion_excess",
)
_UNSET = object()


def _make_rows():
    rows = []
    for subject in SUBJECTS:
        for action in ACTIONS:
            rows.append((f"{subject}-{action}-0", subject, action))
    return rows


def _channel_cube(short_values, long_values, ep_values, reverse=0.99, fill=0.01):
    n = len(short_values)
    mse = np.empty((n, 9, 10), dtype=np.float64)
    offsets = (-0.02, -0.01, 0.0, 0.01, 0.02)
    for index in range(n):
        mse[index, 0, :] = short_values[index]
        mse[index, 1, :] = long_values[index]
        for offset_index, offset in enumerate(offsets):
            mse[index, 2 + offset_index, :] = ep_values[index] + offset
        mse[index, 7, :] = reverse
        mse[index, 8, :] = fill
    return mse


def _unbalanced_case():
    counts = {
        (subject, action): 1
        for subject in SUBJECTS
        for action in ACTIONS
    }
    for action, count in zip(ACTIONS, (20, 10, 10, 10, 5, 5)):
        counts[("person02", action)] = count

    rows = []
    short_values = []
    long_values = []
    ep_values = []
    flags = []
    for subject in SUBJECTS:
        for action_index, action in enumerate(ACTIONS):
            for clip_index in range(counts[(subject, action)]):
                rows.append(
                    (f"{subject}-{action}-{clip_index}", subject, action)
                )
                if subject == "person02":
                    short_values.append(0.80)
                    long_values.append(0.20)
                    ep_values.append(0.50)
                    flags.append(True)
                else:
                    short_values.append(0.20)
                    long_values.append(0.80)
                    ep_values.append(0.30)
                    if subject == "person03" and action_index < 3:
                        flags.append(True)
                    else:
                        flags.append(False)

    mse = _channel_cube(short_values, long_values, ep_values)
    return rows, short_values, long_values, ep_values, flags, mse


def _action_case():
    rows = []
    short_values = []
    long_values = []
    ep_values = []
    flags = []
    for subject_index, subject in enumerate(SUBJECTS):
        for action_index, action in enumerate(ACTIONS):
            count = 1 + (subject_index + action_index) % 3
            for clip_index in range(count):
                rows.append(
                    (f"{subject}-{action}-{clip_index}", subject, action)
                )
                short_values.append(
                    0.20
                    + 0.03 * action_index
                    + 0.01 * (subject_index % 3)
                    + 0.01 * clip_index
                )
                long_values.append(
                    0.60
                    - 0.02 * action_index
                    + 0.01 * (subject_index % 2)
                    + 0.01 * clip_index
                )
                ep_values.append(
                    0.35
                    + 0.02 * action_index
                    + 0.005 * subject_index
                    + 0.01 * clip_index
                )
                flags.append(
                    (subject_index + action_index + clip_index) % 2 == 0
                )

    mse = _channel_cube(short_values, long_values, ep_values)
    return rows, short_values, long_values, ep_values, flags, mse


def _reference_change_case():
    rows = _make_rows()
    high_subjects = set(SUBJECTS[:4])
    short_values = []
    long_values = []
    ep_values = []
    flags = []
    for _, subject, _ in rows:
        if subject in high_subjects:
            short_values.append(0.63)
            long_values.append(0.37)
        else:
            short_values.append(0.40)
            long_values.append(0.60)
        ep_values.append(0.50)
        flags.append(False)
    mse = _channel_cube(short_values, long_values, ep_values)
    return rows, mse


def _macro_value(
    rows,
    values,
    *,
    subject=None,
    action=None,
    exclude_subject=None,
):
    grouped = {}
    for (_, row_subject, row_action), value in zip(rows, values):
        if subject is not None and row_subject != subject:
            continue
        if action is not None and row_action != action:
            continue
        if exclude_subject is not None and row_subject == exclude_subject:
            continue
        grouped.setdefault(row_subject, []).append(value)
    if not grouped:
        raise AssertionError("empty reference group")
    return (
        sum(
            sum(group_values) / len(group_values)
            for group_values in grouped.values()
        )
        / len(grouped)
    )


def _expected_profile(e2, e10, ep, motion_risk, shuffle_window):
    s_value = ep - e10
    g_value = e2 - e10
    d_value = ep - e2
    shuffle_risk = e2 if shuffle_window == 2 else e10
    best_fixed = min(e2, e10)
    shuffle_excess = shuffle_risk - best_fixed
    motion_excess = motion_risk - best_fixed
    return {
        "E2": float(e2),
        "E10": float(e10),
        "Ep": float(ep),
        "S": float(s_value),
        "G": float(g_value),
        "D": float(d_value),
        "shuffle_risk": float(shuffle_risk),
        "motion_risk": float(motion_risk),
        "best_fixed": float(best_fixed),
        "shuffle_excess": float(shuffle_excess),
        "motion_excess": float(motion_excess),
    }


class KthProfileAggregationTests(unittest.TestCase):
    def assertProfileAlmostEqual(self, profile, expected):
        self.assertIsInstance(profile, dict)
        self.assertEqual(list(profile.keys()), list(PROFILE_KEYS))
        self.assertEqual(len(profile), 11)
        for key in PROFILE_KEYS:
            self.assertIs(type(profile[key]), float)
            self.assertAlmostEqual(profile[key], expected[key], places=12)

    def test_unbalanced_person_weighting_and_negative_motion_excess(self):
        rows, short_values, long_values, _, flags, mse = _unbalanced_case()
        motion_long = np.asarray(flags, dtype=bool)
        observed = [list(row) for row in rows]

        result_window_2 = kth_profiles(
            rows, observed, mse, motion_long, 2
        )
        result_window_10 = kth_profiles(
            rows, observed, mse, motion_long, 10
        )

        overall = result_window_2["overall"]
        self.assertProfileAlmostEqual(
            overall,
            _expected_profile(2.4 / 9, 6.6 / 9, 2.9 / 9, 2.1 / 9, 2),
        )

        # Pooling clips gives the opposite direction from equal-person means.
        pooled_e2 = sum(short_values) / len(rows)
        pooled_e10 = sum(long_values) / len(rows)
        self.assertGreater(pooled_e2, pooled_e10)
        self.assertLess(overall["E2"], overall["E10"])
        self.assertLess(overall["G"], 0.0)

        # motion_long picks long or short per clip; it is not a row-wise min.
        self.assertLess(overall["motion_excess"], 0.0)
        self.assertNotAlmostEqual(overall["motion_risk"], 0.2, places=6)
        self.assertNotAlmostEqual(overall["best_fixed"], 0.2, places=6)

        overall_window_10 = result_window_10["overall"]
        self.assertProfileAlmostEqual(
            overall_window_10,
            _expected_profile(2.4 / 9, 6.6 / 9, 2.9 / 9, 2.1 / 9, 10),
        )
        self.assertAlmostEqual(overall["shuffle_excess"], 0.0)
        self.assertGreater(overall_window_10["shuffle_excess"], 0.0)
        self.assertAlmostEqual(
            overall["motion_excess"], overall_window_10["motion_excess"]
        )

        individuals = result_window_2["individuals"]
        self.assertEqual(list(individuals.keys()), list(SUBJECTS))
        self.assertProfileAlmostEqual(
            individuals["person02"],
            _expected_profile(0.80, 0.20, 0.50, 0.20, 2),
        )
        self.assertProfileAlmostEqual(
            individuals["person03"],
            _expected_profile(0.20, 0.80, 0.30, 0.50, 2),
        )
        self.assertProfileAlmostEqual(
            individuals["person05"],
            _expected_profile(0.20, 0.80, 0.30, 0.20, 2),
        )

        leave_one_out = result_window_2["leave_one_out"]
        self.assertEqual(list(leave_one_out.keys()), list(SUBJECTS))
        self.assertProfileAlmostEqual(
            leave_one_out["person03"],
            _expected_profile(
                2.2 / 8, 5.8 / 8, 2.6 / 8, 1.6 / 8, 2
            ),
        )
        self.assertProfileAlmostEqual(
            leave_one_out["person02"],
            _expected_profile(
                1.6 / 8, 6.4 / 8, 2.4 / 8, 1.9 / 8, 2
            ),
        )

        actions = result_window_2["actions"]
        self.assertEqual(list(actions.keys()), list(ACTIONS))
        for action_index, action in enumerate(ACTIONS):
            expected_motion = 2.4 / 9 if action_index < 3 else 1.8 / 9
            self.assertProfileAlmostEqual(
                actions[action],
                _expected_profile(
                    2.4 / 9,
                    6.6 / 9,
                    2.9 / 9,
                    expected_motion,
                    2,
                ),
            )

    def test_time_step_channel_mapping_and_perturbation_isolation(self):
        rows = _make_rows()
        n = len(rows)
        mse = np.empty((n, 9, 10), dtype=np.float64)
        steps = np.arange(10, dtype=np.float64)
        mse[:, 0, :] = 0.10 + 0.02 * steps
        mse[:, 1, :] = 0.40 + 0.02 * steps
        for channel_index, value in enumerate(
            (0.60, 0.62, 0.64, 0.66, 0.68)
        ):
            mse[:, 2 + channel_index, :] = value
        mse[:, 7, :] = 0.0
        mse[:, 8, :] = 1.0
        motion_long = np.array(
            [index % 2 == 0 for index in range(n)], dtype=bool
        )
        observed = [list(row) for row in rows]

        result_window_2 = kth_profiles(
            rows, observed, mse, motion_long, 2
        )
        result_window_10 = kth_profiles(
            rows, observed, mse, motion_long, 10
        )

        self.assertProfileAlmostEqual(
            result_window_2["overall"],
            _expected_profile(0.19, 0.49, 0.64, 0.34, 2),
        )
        self.assertProfileAlmostEqual(
            result_window_10["overall"],
            _expected_profile(0.19, 0.49, 0.64, 0.34, 10),
        )

        for subject in SUBJECTS:
            self.assertProfileAlmostEqual(
                result_window_2["individuals"][subject],
                _expected_profile(0.19, 0.49, 0.64, 0.34, 2),
            )
        for action_index, action in enumerate(ACTIONS):
            expected_motion = 0.49 if action_index % 2 == 0 else 0.19
            self.assertProfileAlmostEqual(
                result_window_2["actions"][action],
                _expected_profile(
                    0.19, 0.49, 0.64, expected_motion, 2
                ),
            )

    def test_action_stratification_with_unbalanced_counts(self):
        rows, short_values, long_values, ep_values, flags, mse = (
            _action_case()
        )
        motion_long = np.asarray(flags, dtype=bool)
        motion_values = [
            long_values[index] if flags[index] else short_values[index]
            for index in range(len(rows))
        ]
        observed = [list(row) for row in rows]
        result = kth_profiles(rows, observed, mse, motion_long, 2)

        overall_e2 = _macro_value(rows, short_values)
        overall_e10 = _macro_value(rows, long_values)
        overall_ep = _macro_value(rows, ep_values)
        overall_motion = _macro_value(rows, motion_values)
        self.assertProfileAlmostEqual(
            result["overall"],
            _expected_profile(
                overall_e2, overall_e10, overall_ep, overall_motion, 2
            ),
        )

        for subject in SUBJECTS:
            self.assertProfileAlmostEqual(
                result["individuals"][subject],
                _expected_profile(
                    _macro_value(rows, short_values, subject=subject),
                    _macro_value(rows, long_values, subject=subject),
                    _macro_value(rows, ep_values, subject=subject),
                    _macro_value(rows, motion_values, subject=subject),
                    2,
                ),
            )

        for action in ACTIONS:
            self.assertProfileAlmostEqual(
                result["actions"][action],
                _expected_profile(
                    _macro_value(rows, short_values, action=action),
                    _macro_value(rows, long_values, action=action),
                    _macro_value(rows, ep_values, action=action),
                    _macro_value(rows, motion_values, action=action),
                    2,
                ),
            )

        for removed in SUBJECTS:
            self.assertProfileAlmostEqual(
                result["leave_one_out"][removed],
                _expected_profile(
                    _macro_value(
                        rows, short_values, exclude_subject=removed
                    ),
                    _macro_value(
                        rows, long_values, exclude_subject=removed
                    ),
                    _macro_value(rows, ep_values, exclude_subject=removed),
                    _macro_value(
                        rows, motion_values, exclude_subject=removed
                    ),
                    2,
                ),
            )

        mean_individual_e2 = (
            sum(
                result["individuals"][subject]["E2"]
                for subject in SUBJECTS
            )
            / len(SUBJECTS)
        )
        self.assertAlmostEqual(
            result["overall"]["E2"], mean_individual_e2, places=12
        )
        mean_action_e2 = (
            sum(result["actions"][action]["E2"] for action in ACTIONS)
            / len(ACTIONS)
        )
        self.assertNotAlmostEqual(
            result["overall"]["E2"], mean_action_e2, places=6
        )

    def test_leave_one_out_recomputes_fixed_reference_and_window(self):
        rows, mse = _reference_change_case()
        motion_long = np.zeros(len(rows), dtype=bool)
        observed = [list(row) for row in rows]
        result_window_2 = kth_profiles(
            rows, observed, mse, motion_long, 2
        )
        result_window_10 = kth_profiles(
            rows, observed, mse, motion_long, 10
        )

        self.assertProfileAlmostEqual(
            result_window_2["overall"],
            _expected_profile(
                4.52 / 9, 4.48 / 9, 0.50, 4.52 / 9, 2
            ),
        )
        self.assertProfileAlmostEqual(
            result_window_10["overall"],
            _expected_profile(
                4.52 / 9, 4.48 / 9, 0.50, 4.52 / 9, 10
            ),
        )
        self.assertGreater(
            result_window_2["overall"]["E2"],
            result_window_2["overall"]["E10"],
        )

        # Removing a high-short subject flips which fixed window is best.
        loo_high_window_2 = result_window_2["leave_one_out"]["person02"]
        loo_high_window_10 = result_window_10["leave_one_out"]["person02"]
        self.assertProfileAlmostEqual(
            loo_high_window_2,
            _expected_profile(
                3.89 / 8, 4.11 / 8, 0.50, 3.89 / 8, 2
            ),
        )
        self.assertProfileAlmostEqual(
            loo_high_window_10,
            _expected_profile(
                3.89 / 8, 4.11 / 8, 0.50, 3.89 / 8, 10
            ),
        )
        self.assertLess(loo_high_window_2["E2"], loo_high_window_2["E10"])
        self.assertAlmostEqual(
            loo_high_window_2["best_fixed"], 3.89 / 8, places=12
        )
        self.assertNotAlmostEqual(
            loo_high_window_2["best_fixed"],
            result_window_2["overall"]["best_fixed"],
            places=12,
        )
        self.assertAlmostEqual(
            loo_high_window_2["shuffle_excess"], 0.0, places=12
        )
        self.assertAlmostEqual(
            loo_high_window_10["shuffle_excess"], 0.22 / 8, places=12
        )

        # Removing a low-short subject keeps the other fixed reference.
        loo_low_window_2 = result_window_2["leave_one_out"]["person22"]
        loo_low_window_10 = result_window_10["leave_one_out"]["person22"]
        self.assertProfileAlmostEqual(
            loo_low_window_2,
            _expected_profile(
                4.12 / 8, 3.88 / 8, 0.50, 4.12 / 8, 2
            ),
        )
        self.assertProfileAlmostEqual(
            loo_low_window_10,
            _expected_profile(
                4.12 / 8, 3.88 / 8, 0.50, 4.12 / 8, 10
            ),
        )
        self.assertGreater(loo_low_window_2["E2"], loo_low_window_2["E10"])
        self.assertAlmostEqual(
            loo_low_window_2["shuffle_excess"], 0.24 / 8, places=12
        )
        self.assertAlmostEqual(
            loo_low_window_10["shuffle_excess"], 0.0, places=12
        )

    def test_output_contract_json_and_inputs_are_not_mutated(self):
        rows, _, _, _, flags, mse = _unbalanced_case()
        expected = tuple(list(row) for row in rows)
        observed = [tuple(row) for row in rows]
        motion_long = np.asarray(flags, dtype=bool)

        expected_before = copy.deepcopy(expected)
        observed_before = copy.deepcopy(observed)
        mse_before = mse.copy()
        motion_before = motion_long.copy()

        result = kth_profiles(
            expected, observed, mse, motion_long, 2
        )

        self.assertEqual(expected, expected_before)
        self.assertEqual(observed, observed_before)
        np.testing.assert_array_equal(mse, mse_before)
        np.testing.assert_array_equal(motion_long, motion_before)

        self.assertEqual(
            list(result.keys()),
            ["overall", "individuals", "leave_one_out", "actions"],
        )
        self.assertEqual(list(result["individuals"].keys()), list(SUBJECTS))
        self.assertEqual(
            list(result["leave_one_out"].keys()), list(SUBJECTS)
        )
        self.assertEqual(list(result["actions"].keys()), list(ACTIONS))

        profiles = [result["overall"]]
        profiles.extend(
            result["individuals"][subject] for subject in SUBJECTS
        )
        profiles.extend(
            result["leave_one_out"][subject] for subject in SUBJECTS
        )
        profiles.extend(
            result["actions"][action] for action in ACTIONS
        )
        for profile in profiles:
            self.assertEqual(list(profile.keys()), list(PROFILE_KEYS))
            self.assertEqual(len(profile), 11)
            for value in profile.values():
                self.assertIs(type(value), float)

        serialized = json.dumps(result)
        self.assertEqual(json.loads(serialized), result)


class KthProfileValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows = _make_rows()
        self.n = len(self.rows)
        self.mse = np.full(
            (self.n, 9, 10), 0.5, dtype=np.float64
        )
        self.flags = np.zeros(self.n, dtype=bool)

    def assertInvalid(
        self,
        expected=_UNSET,
        observed=_UNSET,
        mse=_UNSET,
        motion_long=_UNSET,
        shuffle_window=_UNSET,
    ):
        if expected is _UNSET:
            expected = self.rows
        if observed is _UNSET:
            observed = self.rows
        if mse is _UNSET:
            mse = self.mse
        if motion_long is _UNSET:
            motion_long = self.flags
        if shuffle_window is _UNSET:
            shuffle_window = 2
        with self.assertRaises(ValueError):
            kth_profiles(
                expected,
                observed,
                mse,
                motion_long,
                shuffle_window,
            )

    def test_rejects_malformed_rows_and_metadata(self):
        base_rows = self.rows

        empty_mse = np.empty((0, 9, 10), dtype=np.float64)
        empty_flags = np.zeros(0, dtype=bool)
        self.assertInvalid(
            expected=[],
            observed=[],
            mse=empty_mse,
            motion_long=empty_flags,
        )
        self.assertInvalid(expected=[], observed=base_rows)
        self.assertInvalid(expected=base_rows, observed=[])

        self.assertInvalid(expected=iter(base_rows))
        self.assertInvalid(expected=set(base_rows))
        self.assertInvalid(observed=set(base_rows))

        class ListSubclass(list):
            pass

        class RowTuple(tuple):
            pass

        class Text(str):
            pass

        self.assertInvalid(expected=ListSubclass(base_rows))

        row_cases = []
        row_cases.append("abc")

        bad = [list(row) for row in base_rows]
        bad[0] = bad[0][:2]
        row_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0] = bad[0] + ["extra"]
        row_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0] = RowTuple(bad[0])
        row_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0][1] = 7
        row_cases.append(bad)

        for case_index, bad_rows in enumerate(row_cases):
            with self.subTest(row_case=case_index):
                self.assertInvalid(expected=bad_rows)

        field_cases = []
        for field_index in range(3):
            bad = [list(row) for row in base_rows]
            bad[0][field_index] = ""
            field_cases.append(bad)

            bad = [list(row) for row in base_rows]
            bad[0][field_index] = " " + bad[0][field_index]
            field_cases.append(bad)

            bad = [list(row) for row in base_rows]
            bad[0][field_index] = bad[0][field_index] + " "
            field_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0][0] = "   "
        field_cases.append(bad)

        for bad_value in (None, 7, b"clip"):
            bad = [list(row) for row in base_rows]
            bad[0][0] = bad_value
            field_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0][0] = Text(bad[0][0])
        field_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0][1] = "person01"
        field_cases.append(bad)

        bad = [list(row) for row in base_rows]
        bad[0][2] = "jumping"
        field_cases.append(bad)

        for case_index, bad_rows in enumerate(field_cases):
            with self.subTest(field_case=case_index):
                self.assertInvalid(expected=bad_rows)

    def test_rejects_missing_duplicate_and_reordered_observations(self):
        base_rows = self.rows

        # Dropping the final batch still leaves all 54 combinations present.
        extended = [tuple(row) for row in base_rows]
        extended.append(
            ("tail-extra-clip", SUBJECTS[0], ACTIONS[0])
        )
        observed_tail_lost = extended[:-1]
        self.assertEqual(
            {(row[1], row[2]) for row in observed_tail_lost},
            {(subject, action) for subject in SUBJECTS for action in ACTIONS},
        )
        extended_mse = np.full(
            (len(extended), 9, 10), 0.5, dtype=np.float64
        )
        extended_flags = np.zeros(len(extended), dtype=bool)
        self.assertInvalid(
            expected=extended,
            observed=observed_tail_lost,
            mse=extended_mse,
            motion_long=extended_flags,
        )

        # Every subject-action pair must be present.
        missing_combo = [
            row
            for row in base_rows
            if (row[1], row[2]) != (SUBJECTS[-1], ACTIONS[-1])
        ]
        missing_mse = np.full(
            (len(missing_combo), 9, 10), 0.5, dtype=np.float64
        )
        missing_flags = np.zeros(len(missing_combo), dtype=bool)
        self.assertInvalid(
            expected=missing_combo,
            observed=missing_combo,
            mse=missing_mse,
            motion_long=missing_flags,
        )

        # Duplicate clip ids are rejected even when coverage is intact.
        duplicate = [list(row) for row in base_rows]
        duplicate[1][0] = duplicate[0][0]
        duplicate_observed = [tuple(row) for row in duplicate]
        self.assertInvalid(
            expected=duplicate,
            observed=duplicate_observed,
        )

        # Reordering valid rows is rejected.
        reordered = [
            base_rows[1],
            base_rows[0],
        ] + base_rows[2:]
        self.assertInvalid(
            expected=base_rows,
            observed=reordered,
        )

        self.assertInvalid(
            expected=base_rows,
            observed=base_rows
            + [("extra-clip", SUBJECTS[0], ACTIONS[0])],
        )

        changed_clip = [list(row) for row in base_rows]
        changed_clip[-1][0] = "renamed-clip"
        self.assertInvalid(
            expected=base_rows,
            observed=changed_clip,
        )

    def test_rejects_invalid_mse_type_dtype_shape_and_values(self):
        mse = self.mse
        n = self.n
        invalid_arrays = [
            mse.tolist(),
            None,
            mse.astype(np.float32),
            mse.astype(np.int64),
            mse.astype(bool),
            mse[:, :, :9],
            mse[:, :8, :],
            mse.transpose(0, 2, 1),
            mse[:-1],
            mse.reshape(n, 9, 5, 2),
            mse[0],
        ]
        for case_index, bad_mse in enumerate(invalid_arrays):
            with self.subTest(mse_case=case_index):
                self.assertInvalid(mse=bad_mse)

        value_cases = []
        for coordinates, value in (
            ((0, 0, 0), np.nan),
            ((n - 1, 8, 9), np.nan),
            ((0, 7, 0), np.inf),
            ((0, 1, 0), -np.inf),
            ((2, 3, 4), -0.0001),
            ((2, 3, 4), 1.0001),
        ):
            bad_mse = mse.copy()
            bad_mse[coordinates] = value
            value_cases.append(bad_mse)

        for case_index, bad_mse in enumerate(value_cases):
            with self.subTest(value_case=case_index):
                self.assertInvalid(mse=bad_mse)

    def test_rejects_invalid_motion_long_and_shuffle_window(self):
        n = self.n
        invalid_motion = [
            self.flags.tolist(),
            None,
            np.zeros(n, dtype=np.int8),
            np.zeros(n, dtype=np.int64),
            np.zeros(n, dtype=np.float64),
            self.flags.reshape(n, 1),
            np.zeros(n - 1, dtype=bool),
            np.zeros(n + 1, dtype=bool),
            np.bool_(False),
        ]
        for case_index, bad_motion in enumerate(invalid_motion):
            with self.subTest(motion_case=case_index):
                self.assertInvalid(motion_long=bad_motion)

        invalid_windows = (
            0,
            1,
            5,
            20,
            -2,
            2.0,
            10.0,
            "2",
            "10",
            True,
            False,
            None,
            np.int64(2),
            np.int64(10),
        )
        for bad_window in invalid_windows:
            with self.subTest(window=repr(bad_window)):
                self.assertInvalid(shuffle_window=bad_window)


if __name__ == "__main__":
    unittest.main()
