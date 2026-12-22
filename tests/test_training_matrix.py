import copy
import unittest

from tools.verify_training_matrix import ROOT, bind_actions, compute, read_rules


class TrainingMatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = compute()
        cls.rules = read_rules(ROOT / "results/public_policy/rules.json")

    def test_grid(self):
        self.assertEqual(len(self.rows), 24)
        self.assertEqual(sum(r["updates"] for r in self.rows), 72000)
        self.assertEqual(sum(r["candidates"] for r in self.rows), 504)
        self.assertEqual(sum(r["policy_window"] == 2 for r in self.rows[::2]), 3)

    def test_order_and_duplicates(self):
        self.assertEqual(bind_actions(self.rows[::-1], self.rules[::-1]), self.rows)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bind_actions(self.rows[:-1] + self.rows[:1], self.rules)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bind_actions(self.rows[2:], self.rules)

    def test_changed_best_or_copy_rejected(self):
        for field, delta, message in (("step", 150, "checkpoint"), ("copy_mse", 0.001, "copy")):
            rows = copy.deepcopy(self.rows)
            rows[0][field] += delta
            with self.assertRaisesRegex(ValueError, message):
                bind_actions(rows, self.rules)

    def test_tie_selects_short(self):
        rules = copy.deepcopy(self.rules)
        rules[0]["select_S"] = 0.05 * rules[0]["select_C"]
        rules[0]["shuffle_window"] = 2
        bind_actions(self.rows, rules)
        rules[0]["shuffle_window"] = 10
        with self.assertRaisesRegex(ValueError, "threshold"):
            bind_actions(self.rows, rules)
