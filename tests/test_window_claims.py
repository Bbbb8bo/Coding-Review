"""Synthetic checks for the post hoc comparisons."""
import itertools
import unittest

import numpy as np

from tools.check_window_claims import (
    count_patterns, exact_mean_interval, threshold_partitions, unit_losses,
)


class WindowClaimTests(unittest.TestCase):
    def test_equal_unit_weight_after_horizon_average(self):
        a = np.array([[[0., 0.]], [[0., 2.]], [[0., 0.]]])
        loss = unit_losses(a, [0, 1, 0])
        np.testing.assert_array_equal(loss, [[0.], [1.]])
        self.assertEqual(loss.mean(), 0.5)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            unit_losses(np.zeros((2, 1, 1)), [0, 2])
        with self.assertRaises(ValueError):
            unit_losses(np.array([[[np.nan]]]), [0])
        with self.assertRaises(ValueError):
            count_patterns(np.zeros(3))
        with self.assertRaises(ValueError):
            threshold_partitions([1.], [0., 1.])
        with self.assertRaises(ValueError):
            exact_mean_interval(range(10))

    def test_all_partitions_include_extremes_and_group_ties(self):
        rows = threshold_partitions([4., 1., 4., 8.], [-1., 3., 9., 0.])
        self.assertEqual([r["cut_lower_inclusive"] for r in rows], [None, 1., 4., 8.])
        self.assertEqual([r["long"] for r in rows], [4, 3, 1, 0])
        self.assertEqual([r["errors"] for r in rows], [1, 2, 2, 2])

    def test_negative_means_short_wins(self):
        out = count_patterns([[1, 1], [-1, 1], [-1, -1], [0, 1]])
        self.assertEqual(out, dict(any_tied=1, short_wins_histogram=[1, 1, 1]))

    def test_multinomial_weights_against_ordered_draws(self):
        v = [-7., -2., 3., 8.]
        draws = [np.mean(t) for t in itertools.product(v, repeat=4)]
        ref = np.quantile(draws, [.025, .975], method="inverted_cdf")
        np.testing.assert_allclose(exact_mean_interval(v), ref)
        self.assertEqual(exact_mean_interval([5]), [5., 5.])
        self.assertEqual(exact_mean_interval([1, 1, 1]), [1., 1.])


if __name__ == "__main__":
    unittest.main()
