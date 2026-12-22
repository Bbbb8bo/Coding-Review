"""Tests for paired policy replay."""

import json
import unittest

import numpy as np

from temporal_review.paired_policy_replay import replay_policies


def _constant_clean(short, long):
    short = np.asarray(short, dtype=np.float64)
    long = np.asarray(long, dtype=np.float64)
    clean = np.empty((short.size, 2, 10), dtype=np.float64)
    clean[:, 0, :] = short[:, None]
    clean[:, 1, :] = long[:, None]
    return clean


def _assert_close_list(case, actual, expected, places=12):
    case.assertEqual(len(actual), len(expected))
    for a, b in zip(actual, expected):
        case.assertAlmostEqual(a, b, places=places)


class ReplayPoliciesTests(unittest.TestCase):
    def setUp(self):
        self.clean = _constant_clean([0.4, 0.8, 0.2], [0.9, 0.2, 0.6])
        self.units = np.array([1, 0, 1])
        self.motion = np.array([False, True, False])

    def test_unequal_units_motion_loss_and_gain(self):
        before_clean = self.clean.copy()
        before_units = self.units.copy()
        before_motion = self.motion.copy()
        result = replay_policies(self.clean, self.units, self.motion, 0.03, 1.0)
        np.testing.assert_array_equal(self.clean, before_clean)
        np.testing.assert_array_equal(self.units, before_units)
        np.testing.assert_array_equal(self.motion, before_motion)
        self.assertEqual(result["window"], 2)
        _assert_close_list(self, result["risk"], [0.55, 0.475, 0.55, 0.25])
        _assert_close_list(self, result["excess"], [0.075, 0.0, 0.075, -0.225])
        self.assertLess(result["excess"][3], 0.0)
        self.assertAlmostEqual(result["gain"], 0.075, places=12)
        self.assertEqual(np.shape(result["risk_ci"]), (4, 2))
        self.assertEqual(np.shape(result["excess_ci"]), (4, 2))
        self.assertEqual(len(result["gain_ci"]), 2)

    def test_cost_curve_thresholds_and_reference(self):
        result = replay_policies(self.clean, self.units, self.motion, 0.03, 1.0)
        costs = result["costs"]
        self.assertEqual(len(costs), 11)
        expected_windows = [10, 10, 10, 2, 2, 2, 2, 2, 2, 2, 2]
        for p, row in enumerate(costs):
            self.assertEqual(row["percent"], p)
            self.assertEqual(row["window"], expected_windows[p])
            c = (p / 100) * 1.0
            long_risk = 0.475 + c
            shuffle_long = 0.03 > c
            shuffle_risk = long_risk if shuffle_long else 0.55
            motion_risk = 0.25 + 0.5 * c
            risk = [0.55, long_risk, shuffle_risk, motion_risk]
            ref = min(0.55, long_risk)
            excess = [value - ref for value in risk]
            _assert_close_list(self, row["risk"], risk)
            _assert_close_list(self, row["excess"], excess)
        self.assertNotEqual(costs[0]["window"], result["window"])
        self.assertNotEqual(costs[0]["risk"][2], result["risk"][2])
        # At p=3, c equals signal, so the strict threshold keeps short.
        self.assertEqual(costs[3]["window"], 2)
        self.assertAlmostEqual(costs[3]["risk"][2], 0.55, places=12)
        # At p=8, the costed long window is worse than short.
        self.assertGreater(costs[8]["risk"][1], costs[8]["risk"][0])
        self.assertAlmostEqual(costs[8]["risk"][0] - costs[8]["excess"][0], 0.55, places=12)

    def test_bootstrap_reference_switch_and_chunk_consistency(self):
        clean = _constant_clean([0.0, 0.7], [0.9, 0.0])
        units = np.array([0, 1], dtype=np.int64)
        motion = np.array([False, False], dtype=bool)
        signal, copy_mse = -1.0, 1.0

        before = np.random.get_state()
        base = replay_policies(clean, units, motion, signal, copy_mse)
        after = np.random.get_state()
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

        unit_risk = np.array([
            [0.0, 0.9, 0.0, 0.0],
            [0.7, 0.0, 0.7, 0.7],
        ])
        idx = np.random.default_rng(731).integers(0, 2, size=(2000, 2))
        boot = unit_risk[idx].mean(axis=1)
        self.assertTrue(np.any(boot[:, 0] < boot[:, 1]))
        self.assertTrue(np.any(boot[:, 1] < boot[:, 0]))
        ref = np.minimum(boot[:, 0], boot[:, 1])
        boot_excess = boot - ref[:, None]
        np.testing.assert_allclose(
            base["risk_ci"],
            np.quantile(boot, [0.025, 0.975], axis=0, method="linear").T,
        )
        np.testing.assert_allclose(
            base["excess_ci"],
            np.quantile(boot_excess, [0.025, 0.975], axis=0, method="linear").T,
        )
        np.testing.assert_allclose(
            base["gain_ci"],
            np.quantile(boot[:, 0] - boot[:, 1], [0.025, 0.975], method="linear"),
        )
        for chunk in (1, 7, 128):
            other = replay_policies(clean, units, motion, signal, copy_mse, chunk=chunk)
            self.assertEqual(other, base)

    def test_ten_step_average(self):
        clean = np.zeros((2, 2, 10), dtype=np.float64)
        clean[0, 0, 0] = 1.0
        clean[1, 0, :] = 0.5
        clean[0, 1, :] = 0.2
        clean[1, 1, :5] = 0.8
        units = np.array([0, 1])
        motion = np.array([True, False])
        result = replay_policies(clean, units, motion, 0.9, 0.5)
        _assert_close_list(self, result["risk"], [0.3, 0.3, 0.3, 0.35])
        self.assertEqual(result["window"], 10)

    def test_schema_types_and_json(self):
        result = replay_policies(self.clean, self.units, self.motion, 0.03, 1.0)
        self.assertEqual(set(result), {
            "window", "risk", "excess", "risk_ci", "excess_ci",
            "gain", "gain_ci", "costs",
        })
        self.assertIs(type(result["window"]), int)
        self.assertIn(result["window"], (2, 10))
        for key in ("risk", "excess"):
            self.assertEqual(len(result[key]), 4)
            for value in result[key]:
                self.assertIs(type(value), float)
        for key in ("risk_ci", "excess_ci"):
            self.assertEqual(len(result[key]), 4)
            for pair in result[key]:
                self.assertEqual(len(pair), 2)
                for value in pair:
                    self.assertIs(type(value), float)
        self.assertIs(type(result["gain"]), float)
        self.assertEqual(len(result["gain_ci"]), 2)
        for value in result["gain_ci"]:
            self.assertIs(type(value), float)
        self.assertEqual(len(result["costs"]), 11)
        for percent, row in enumerate(result["costs"]):
            self.assertEqual(set(row), {"percent", "window", "risk", "excess"})
            self.assertIs(type(row["percent"]), int)
            self.assertEqual(row["percent"], percent)
            self.assertIs(type(row["window"]), int)
            self.assertIn(row["window"], (2, 10))
            for key in ("risk", "excess"):
                self.assertEqual(len(row[key]), 4)
                for value in row[key]:
                    self.assertIs(type(value), float)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_invalid_inputs_raise_value_error(self):
        clean = np.zeros((2, 2, 10), dtype=np.float64)
        units = np.array([0, 1], dtype=np.int64)
        motion = np.array([False, True], dtype=bool)

        def call(**kwargs):
            args = {
                "clean": clean,
                "units": units,
                "motion_long": motion,
                "signal": 0.0,
                "copy_mse": 1.0,
                "chunk": 32,
            }
            args.update(kwargs)
            replay_policies(
                args["clean"], args["units"], args["motion_long"],
                args["signal"], args["copy_mse"], chunk=args["chunk"],
            )

        call()
        bad_clean = [
            clean.tolist(),
            clean.astype(np.float32),
            clean.astype(np.int64),
            clean[:, :1, :],
        ]
        for value in (np.nan, np.inf, -0.1, 1.1):
            bad = clean.copy()
            bad[0, 0, 0] = value
            bad_clean.append(bad)
        for bad in bad_clean:
            with self.subTest(clean=repr(bad)):
                with self.assertRaises(ValueError):
                    call(clean=bad)

        bad_units = [
            units.tolist(),
            units.astype(np.float64),
            units.astype(bool),
            units.astype(object),
            units[:, None],
            np.array([1, 0, 1]),
            np.array([0, 0]),
            np.array([0, 2]),
            np.array([-1, 0]),
            np.array([0, 10**12]),
        ]
        for bad in bad_units:
            with self.subTest(units=repr(bad)):
                with self.assertRaises(ValueError):
                    call(units=bad)

        bad_motion = [
            motion.tolist(),
            motion.astype(np.int8),
            motion[:, None],
            np.array([False]),
        ]
        for bad in bad_motion:
            with self.subTest(motion=repr(bad)):
                with self.assertRaises(ValueError):
                    call(motion_long=bad)

        for bad in (0, np.float64(0.0), float("nan"), float("inf"), -1.01, 1.01):
            with self.subTest(signal=repr(bad)):
                with self.assertRaises(ValueError):
                    call(signal=bad)
        for bad in (1, np.float64(1.0), float("nan"), float("inf"), 0.0, -0.1, 1.01):
            with self.subTest(copy_mse=repr(bad)):
                with self.assertRaises(ValueError):
                    call(copy_mse=bad)
        for bad in (True, 1.0, np.int64(1), 0, 129):
            with self.subTest(chunk=repr(bad)):
                with self.assertRaises(ValueError):
                    call(chunk=bad)

        call(signal=-1.0, copy_mse=1.0, chunk=1)
        call(signal=1.0, copy_mse=1.0, chunk=128)


if __name__ == "__main__":
    unittest.main()
