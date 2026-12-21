import unittest
from unittest.mock import patch

import numpy as np

from tools import replay_budget_probe as budget
from tools.replay_budget_probe import ROLES, check_extra, compare, group_errors


class SupplementalRecords(unittest.TestCase):
    def setUp(self):
        self.units = np.array([0, 0, 1])
        self.base = np.full((3, 10), 0.0625)

    def rows(self, width):
        q = 1 if width == 2 else 8
        a = np.zeros((q*3, 25))
        a[:, :2] = (6, 1200)
        a[:, 2] = np.repeat(np.arange(3), q)
        a[:, 3] = np.repeat(self.units, q)
        a[:, 4] = np.tile(np.arange(q) + int(width == 10), 3)
        a[:, 5:15] = 0.0625
        a[:, 15:] = 0.25
        return a

    def decode(self, array, width=10):
        return check_extra(array, 6, 1200, width, self.units, self.base)

    def test_each_window(self):
        for width, count in ((2, 1), (10, 8)):
            a = self.rows(width)
            mse, mae = self.decode(a, width)
            self.assertEqual(mse.shape, (3, count, 10))
            self.assertTrue(np.array_equal(mae**2, mse))

    def test_bad_binding_and_metric(self):
        for col, val in enumerate([7, 1500, 2, 1, 2, 0.063, float("nan"), -0.5, 1.01]):
            x = self.rows(10)
            x[0, col] = val
            with self.subTest(column=col), self.assertRaises(ValueError):
                self.decode(x)
        x = self.rows(10)
        x[-1, -1] = .35
        with self.assertRaises(ValueError):
            self.decode(x)

    def test_missing_or_swapped(self):
        x = self.rows(10)
        for bad in [x[:-1], np.vstack((x, x[-1])), x[::-1]]:
            with self.assertRaises(ValueError):
                self.decode(bad)
        x[[1, 2]] = x[[2, 1]]
        with self.assertRaises(ValueError):
            self.decode(x)
        with self.assertRaises(ValueError):
            self.decode(self.rows(2), 10)

    def test_triplets_are_means_within_unit(self):
        m = np.zeros((3, 9, 10))
        m[:, 7:] = 1
        m[1, 0] = .5
        m[0, 1] = .25
        m[2, 2:7] = .5
        m[1, 3] = 1
        got = group_errors(m, self.units)
        self.assertEqual(got, {0: (.25, .125, .1), 1: (0., 0., .5)})


class DecisionDiagnostics(unittest.TestCase):
    def make(self, s, g, window):
        a = dict(S=s, G=g, D=s-g, copy=.5, bands={"0.05": dict(delta=.025, D="uncertain")})
        return dict(conditions={"shuffle": a}, window=window)

    def test_equal_threshold_and_opposite_direction(self):
        ref = self.make(.125, .1, 10)
        other = self.make(.025, .1, 2)
        shift = {k: {"change": v} for k, v in dict(S=-.1, G=0, D=-.1).items()}
        r = compare(other, ref, shift)
        self.assertTrue(r["threshold_disagreement"])
        self.assertFalse(r["same_D_sign"])
        self.assertFalse(r["same_window"])

    def test_policy_cannot_use_the_retraining_gain(self):
        bad = self.make(.01, .1, 10)
        same = {k: {"change": 0} for k in "SGD"}
        with self.assertRaises(ValueError):
            compare(bad, bad, same)

    def test_nonzero_shift_for_same_pair_rejected(self):
        ref = self.make(.125, .1, 10)
        wrong = {k: {"change": .02} for k in "SGD"}
        with self.assertRaises(ValueError):
            compare(ref, ref, wrong)


class ArtificialGrid(unittest.TestCase):
    """Exercise all roles in memory without putting artificial data into the logs."""

    def make_grid(self):
        tables, runs = {}, {}
        for group, count in enumerate((7, 7, 5, 8)):
            ids = [2*group+1, 2*group+2]
            plan = []
            for i in range(8):
                pair = i % count
                cap = "1500" if i < 4 else "3000"
                steps = [150 * (pair+1), 150 * (pair+1)]
                plan.append((cap, ROLES[i % 4], steps))
                x = np.full((4, 1, 10), .125)
                y = np.full((4, 8, 10), .0625)
                y[:, 1:6] = .0625 + pair / 64
                tables[ids[0], steps[0]] = x, x.copy()
                tables[ids[1], steps[1]] = y, y.copy()
            runs[str(group)] = dict(ids=ids, ref=plan[4][2], plan=plan, unit=np.arange(4),
                                    baseline=np.full((4, 10), .5))
        return [], {}, tables, [], runs

    def replay(self, grid):
        with patch.object(budget, "selection", return_value=grid), patch.object(budget, "read_extra"):
            return budget.replay()

    def test_grid_pairing_and_reuse(self):
        report = self.replay(self.make_grid())
        flat = list(budget.flat_rows(report))
        self.assertEqual(len(flat), 32)
        for group in report.values():
            for j, row in enumerate(group):
                z = row["comparison"]
                pair = row["steps"][1] // 150 - 1
                self.assertEqual(z["shifts"]["D"]["interval"], [(pair-4)/64]*2)
                self.assertEqual(row["summary"]["window"], 10 if pair >= 2 else 2)
                self.assertEqual(z["threshold_disagreement"], pair < 2)
                self.assertEqual(z["same_D_sign"], pair == 4)
        self.assertEqual(report["0"][0]["summary"], report["0"][-1]["summary"])

    def test_incomplete_grid(self):
        grid = self.make_grid()
        grid[-1]["0"]["plan"].pop()
        with self.assertRaises(ValueError):
            self.replay(grid)
