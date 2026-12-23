"""Separate prefix choices from the risks of delivered models."""
import unittest
from tools.replay_matched_prefix import screen, score


class PrefixTests(unittest.TestCase):
    def test_both_caps_and_ties(self):
        a = {0: {1: .45}, 150: {1: .4}, 300: {1: .4}}
        b = {0: {1: .6}, 150: {1: .49}, 300: {1: .2}}
        self.assertEqual(screen(a, b, 1., 150)["choice"], 2)
        self.assertEqual(screen(a, b, 1., 150)["long_prefix_step"], 150)
        self.assertEqual(screen(a, b, 1., 300)["choice"], 10)
        self.assertEqual(screen(a, b, 1., 300)["short_prefix_step"], 150)
        self.assertEqual(screen({0: {1: .05}}, {0: {1: 0.}}, 1., 150)["choice"], 2)

    def test_selection_precedes_scoring(self):
        decision = dict(dataset="toy", family="one", seed=1, cap=150, choice=2,
                        short_prefix_step=0, long_prefix_step=150)
        test = dict(rule={"steps": [750, 2100]}, point={"G": .02, "E2": .1})
        a, = score([decision], {"toy_one_1": test})
        test["point"]["G"] = -.02
        b, = score([decision], {"toy_one_1": test})
        self.assertEqual(a["choice"], b["choice"])
        self.assertEqual(a["full_short_step"], 750)
        self.assertAlmostEqual(a["excess_pct_E2"], 20.)
        self.assertEqual(b["excess_pct_E2"], 0.)
