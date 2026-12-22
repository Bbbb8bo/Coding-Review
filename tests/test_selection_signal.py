"""Boundary cases for the retrospective fixed-fit calculation."""
import unittest
from tools.check_selection_signal import omitted, partitions


class SelectionSignal(unittest.TestCase):
    def test_tied_scores_switch_together(self):
        summaries = partitions([(1, 0.3), (1, 0.1), (2, -0.5), (2, -0.1)])
        self.assertEqual([r["errors"] for r in summaries], [2, 4, 2])
        for r, expected in zip(summaries, (15, 25, 10)):
            self.assertAlmostEqual(r["mean_pct"], expected)

    def test_zero_gain(self):
        for r in partitions([(0.7, 0)]):
            self.assertEqual((r["errors"], r["mean_pct"]), (0, 0))

    def test_ratio_after_paired_omission_and_strict_threshold(self):
        checks = omitted([dict(S=0., copy=1.), dict(S=0., copy=1.),
                          dict(S=1., copy=18.), dict(S=0., copy=0.5)])
        self.assertEqual(checks[3]["choice"], 2)
        self.assertAlmostEqual(checks[3]["pct"], 5.)
        self.assertEqual(checks[2]["choice"], 2)
        self.assertEqual(checks[1]["choice"], 10)

    def test_incomplete_inputs(self):
        with self.assertRaises(ValueError):
            omitted([dict(S=1., copy=1.)] * 3)
        with self.assertRaises(ValueError):
            partitions([(1., float("nan"))])
