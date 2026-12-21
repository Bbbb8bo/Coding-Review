import unittest

import numpy as np

from temporal_review.selection_replay import rebuild, review_pair, unit_scores


def chain(before, end, future=0.0):
    values = [0.7] * 21
    values[8], values[10], values[20] = before, end, future
    return [dict(step=i*150, mse=mse, ready_s=i+1) for i, mse in enumerate(values)]


class TestSelectionReplay(unittest.TestCase):
    def test_rebuild_uses_unit_weights(self):
        x = np.array([[0.0]*10, [1.0]*10, [1.0]*10])
        journal = [dict(step=150*i, mse=0.75, ready_s=i+1) for i in range(21)]
        result, units = rebuild(journal, ["b", "a", "b"], lambda _: x)
        self.assertEqual(result, journal)
        self.assertEqual(units[150], {"a": 1.0, "b": 0.5})
        with self.assertRaisesRegex(ValueError, "step 3000"):
            rebuild(journal, ["b", "a", "b"], lambda step: x if step < 3000 else x[::-1] * 0)
        with self.assertRaises(ValueError):
            rebuild(journal[:-1], ["b", "a", "b"], lambda _: x)

    def test_rejects_invalid_errors(self):
        for a in (np.zeros((1, 10), dtype="f4"), np.zeros((1, 9)),
                  np.zeros((2, 10)), np.full((1, 10), np.nan),
                  np.full((1, 10), 1.001), np.full((1, 10), -0.001)):
            with self.assertRaises(ValueError):
                unit_scores(a, ["unit"])
        with self.assertRaises(ValueError):
            unit_scores(np.zeros((1, 10)), [" "])

    def test_exact_boundary_and_prefix(self):
        a, b = chain(.2, .19), chain(.2, .18999999999999997)
        picks, (short, long) = review_pair(a, b, 1500)
        self.assertEqual(picks["best"], [1500, 1500])
        self.assertEqual(short["last_300_gain"], .05)
        self.assertFalse(short["budget_limited"])
        self.assertTrue(long["budget_limited"])
        self.assertEqual(review_pair(a, b, 1500), review_pair(chain(.2, .19, .99), b, 1500))
        self.assertEqual(review_pair(a, b, 3000)[0]["best"], [3000, 3000])

    def test_zero_and_worse(self):
        _, (short, long) = review_pair(chain(0, .2), chain(.1, .2), 1500)
        self.assertIsNone(short["last_300_gain"])
        self.assertIsNone(short["budget_limited"])
        self.assertIsNone(short["relative_gap"])
        self.assertTrue(short["worsened"])
        self.assertEqual(long["relative_gap"], 1)
        self.assertFalse(long["budget_limited"])
        self.assertEqual(long["endpoint_minus_best"], .1)
