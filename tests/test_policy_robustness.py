"""Hand-calculated fixtures for the paired resampling cross-check."""
import itertools
import unittest

import numpy as np

from tools.check_policy_robustness import evaluate, bands, verify


class NumericalChecks(unittest.TestCase):
    def setUp(self):
        self.values = [[.5, .125, .5, .125]] + [[.125, .5, .125, .125]] * 3
        self.all_draws = list(itertools.product(range(4), repeat=4))

    def test_exact_four_unit_distribution(self):
        # k copies of unit 0 have multiplicities 81,108,54,12,1 for k=0..4.
        # Gain is -.375 + k*.1875. Fixed loss is reselected within each draw.
        result = evaluate(self.values, self.all_draws)
        self.assertEqual(result["gain"]["interval"], [-.375, .1875])
        self.assertEqual(result["short"]["interval"], [0., .1875])
        self.assertEqual(result["long"]["interval"], [0., .375])
        self.assertEqual(result["motion"]["interval"], [-.1875, 0.])
        self.assertEqual(result["short"], result["shuffle"])

    def test_paired_permutation_and_repeatability(self):
        draws = np.random.default_rng(731).integers(0, 4, (2000, 4))
        a = evaluate(self.values, draws)
        self.assertEqual(a, evaluate(self.values, np.random.default_rng(731).integers(0, 4, (2000, 4))))
        self.assertEqual(a, evaluate(self.values[::-1], 3-draws))
        # Misaligning one policy changes its excess distribution.
        v = np.asarray(self.values)
        v[:, 2] = v[::-1, 2]
        self.assertNotEqual(a["shuffle"], evaluate(v, draws)["shuffle"])

    def test_missing_unit_and_undefined_relative_error(self):
        for bad in ([], [[0, 1, 2]], [[0, 1, 2, 4]], [[0, 1, 2, .5]]):
            with self.assertRaises(ValueError):
                evaluate(self.values, bad)
        with self.assertRaises(ValueError):
            evaluate(np.empty((0, 4)), self.all_draws)
        values = np.asarray(self.values)
        values[0, 0] = 0
        self.assertIsNone(evaluate(values, self.all_draws)["gain"]["relative"])

    def test_practical_band_boundaries(self):
        self.assertEqual(bands([.05, .1])[4], "positive")
        self.assertEqual(bands([.05, .1])[5], "uncertain")
        self.assertEqual(bands([.05, .1])[10], "inside")
        self.assertEqual(bands([-.1, -.05])[4], "negative")
        self.assertEqual(bands([-.1, -.05])[5], "uncertain")
        self.assertEqual(bands([0, 0]), ["inside"] * 21)
        with self.assertRaises(ValueError):
            bands([.05, -.05])

    def test_fixed_policy_zero_is_exact_in_public_replay(self):
        results = verify()
        for p, count in [("2", 0), ("5", 3), ("10", 6)]:
            values = [row["scenarios"][p]["excess"] for row in results["rows"]]
            self.assertEqual(sum(x > 0 for x in values), count)
            self.assertEqual(sum(x == 0 for x in values), 12 - count)


if __name__ == "__main__":
    unittest.main()
