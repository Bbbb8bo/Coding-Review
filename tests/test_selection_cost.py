"""Selection decisions and the retrospective short-fit diagnostic."""
import unittest
from tools.compare_selection_cost import decide, regret, pick


class CostTests(unittest.TestCase):
    def test_unpriced_loss_and_strict_gate(self):
        self.assertEqual(decide(.05, 1.), 2)
        self.assertEqual(decide(.05, 1., 0.), 10)
        self.assertEqual(regret(10, -.3), .3)
        self.assertEqual(regret(2, .08), .08)
        self.assertEqual(regret(10, .11), 0.)

    def test_reselect_then_recompute(self):
        scores = {0: {"a": .40, "b": .1}, 150: {"a": .2, "b": .12},
                  300: {"a": .1, "b": .11}}
        self.assertEqual(pick(scores, 150)[0], 150)
        self.assertEqual(pick(scores, 150, "a")[0], 0)
        self.assertEqual(pick(scores, 300)[0], 300)
