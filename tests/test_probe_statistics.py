import unittest

import numpy as np

from temporal_review.probe_statistics import classify, probe_summary


class TestProbeStatistics(unittest.TestCase):
    def setUp(self):
        self.unit = np.array([0, 0, 1, 2, 3])
        self.mse = np.zeros((5, 9, 10))
        self.mse[:, 0] = 0.25
        self.mse[:, 1] = 0.125
        self.mse[2:, 2:7] = 0.5
        self.mse[:2, 2:7] = 0.125
        self.mse[:, 7] = 0.25
        self.mse[:, 8] = 0.125
        self.copy = np.full((5, 10), 0.5)

    def run_case(self, order):
        return probe_summary(self.mse[order], self.mse[order], self.copy[order], self.unit[order])

    def test_replay_units_and_controls(self):
        result = self.run_case(np.arange(5))
        self.assertEqual(result, self.run_case(np.array([4, 1, 0, 3, 2])))
        row = result["conditions"]["shuffle"]
        self.assertEqual(row["Ep"], 0.40625)
        self.assertEqual(row["G"], 0.125)
        self.assertEqual(row["S"], 0.28125)
        self.assertEqual(row["D"], 0.15625)
        self.assertEqual(row["relative"]["G"]["value"], 0.5)
        self.assertEqual(row["omit_one"][0]["Ep"], 0.5)
        self.assertEqual(row["positive_units"]["D"], 3)
        self.assertEqual(row["by_unit"][0]["D"], -0.125)
        self.assertEqual(result["conditions"]["fill"]["S"], 0)
        self.assertEqual(result["conditions"]["reverse"]["D"], 0)
        self.assertEqual(result["window"], 10)

    def test_threshold_ties_and_bounds(self):
        self.mse[:] = 0
        self.mse[:, 7:] = 1
        row = self.run_case(np.arange(5))
        self.assertEqual(row["window"], 2)
        self.assertIsNone(row["conditions"]["shuffle"]["relative"]["D"])
        self.assertEqual(classify(-.1, .1, .1), "inside")
        self.assertEqual(classify(.1, .2, .1), "uncertain")
        self.assertEqual(classify(.1001, .2, .1), "positive")
        self.assertEqual(classify(-.2, -.1001, .1), "negative")
        with self.assertRaises(ValueError):
            classify(.1, .09, .1)

    def test_horizon_and_equal_repetitions(self):
        self.mse[:] = 0
        self.mse[:, 6, 9] = 1
        row = self.run_case(np.arange(5))["conditions"]["shuffle"]
        self.assertAlmostEqual(row["S"], .02)
        self.assertEqual(row["horizon"]["10"]["S"], .2)
        self.assertEqual(row["horizon"]["1"]["S"], 0)

    def test_validation(self):
        for u in [np.array([0, 0, 0, 0, 0]), self.unit + 1, self.unit.astype(float)]:
            with self.assertRaises(ValueError):
                probe_summary(self.mse, self.mse, self.copy, u)
        for bad in [self.mse[:, :8], self.mse[:, :, :9], self.mse.astype("f4"),
                    self.mse * np.nan, self.mse + 1]:
            with self.assertRaises(ValueError):
                probe_summary(bad, self.mse, self.copy, self.unit)
        with self.assertRaises(ValueError):
            probe_summary(self.mse, self.mse * 0, self.copy, self.unit)
