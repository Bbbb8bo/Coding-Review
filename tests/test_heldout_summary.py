import unittest

import numpy as np

from temporal_review.heldout_summary import components, report, unit_means


class PairedEvaluation(unittest.TestCase):
    def setUp(self):
        self.mse = np.zeros((3, 9, 10), dtype=np.float64)
        self.mse[:, 0] = np.array([0.2, 0.2, 0.4])[:, None]
        self.mse[:, 1] = np.array([0.3, 0.3, 0.2])[:, None]
        self.mse[:, 2:7] = np.arange(1, 6)[None, :, None] / 10
        self.mse[:, 7:] = 0.99
        self.controls = np.full((3, 2, 10), 0.5)
        self.units = np.array([0, 0, 1])
        self.motion = np.array([False, False, True])

    def rows(self):
        return components(self.mse, self.controls, self.units, self.motion)

    def test_subject_weighting_shuffle_order_and_adaptation(self):
        p = report(self.rows(), 0.01, 0.4)["point"]
        self.assertAlmostEqual(p["E2"], 0.3)
        self.assertAlmostEqual(p["E10"], 0.25)
        self.assertAlmostEqual(p["Ep"], 0.3)
        self.assertAlmostEqual(p["S"] - p["G"], p["D"])
        self.assertAlmostEqual(p["global_excess"], 0.05)
        self.assertAlmostEqual(p["motion_excess"], -0.05)
        self.assertEqual(p["motion_rate"], 0.5)

    def test_fixed_reference_is_reselected_within_each_draw(self):
        v = report(self.rows(), 0.0, 0.4)
        np.testing.assert_allclose(v["intervals"]["global_excess"], [0, 0.2], atol=1e-14)
        np.testing.assert_allclose(v["relative"]["G"]["ci"], [-0.5, 0.5], atol=1e-14)

    def test_selection_tie_and_zero_penalty_differ(self):
        v = report(self.rows(), 0.05 * 0.4, 0.4)
        self.assertEqual(v["window"], 2)
        self.assertEqual(v["costs"][0]["window"], 10)
        self.assertEqual(v["costs"][5]["window"], 2)
        self.assertEqual([x["window"] for x in v["sensitivity"]], [10, 2, 2])
        self.assertAlmostEqual(v["costs"][5]["global_excess"], 0.03)

    def test_missing_ratios_if_any_bootstrap_baseline_is_zero(self):
        self.mse[-1, 0] = 0
        self.assertIsNone(report(self.rows(), 0.0, 0.4)["relative"]["D"])

    def test_independent_control_and_intervention_channels(self):
        v = report(self.rows(), 0.02, 0.4)["point"]
        self.mse[:, 7] = 0
        self.controls[:, 1] = 0.75
        u = report(self.rows(), 0.02, 0.4)["point"]
        for field in ("E2", "E10", "S", "G", "D", "global_excess", "fill_D"):
            self.assertEqual(v[field], u[field])
        self.assertNotEqual(v["reverse_D"], u["reverse_D"])
        self.assertNotEqual(v["flow"], u["flow"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            unit_means(self.mse, np.array([1, 2, 3]))
        with self.assertRaises(ValueError):
            report(self.rows(), 0.2, float("nan"))
        with self.assertRaises(ValueError):
            report(self.rows(), 0.2, 0.0)
        self.mse[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.rows()

    def test_reordered_unit_means(self):
        a = np.array([[1.0], [0.0], [2.0]])
        np.testing.assert_array_equal(unit_means(a, np.array([1, 0, 2])), [[0.0], [1.0], [2.0]])
