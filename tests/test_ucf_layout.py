"""Arithmetic and isolation checks with invented counts and losses only."""
import copy
import unittest
from fractions import Fraction

import numpy as np

from temporal_review.group_comparison import selection
from temporal_review.ucf_layout import CalibrationLayout, calibration_layout

ACTIONS = [f"Act{i:03}" for i in range(101)]


def synthetic_report():
    rows = []
    for i, a in enumerate(ACTIONS):
        rows.extend([[a, "selection", 3, 1+i%3], [a, "train", 14, 14-i%4],
                     [a, "evaluation", 7, 2+i%6], [a, "engineering", 1, i%2]])
    return dict(status="eligible", single=[], collisions=[], missing=[], counts=rows)


class TestCalibrationLayout(unittest.TestCase):
    def setUp(self):
        self.report = synthetic_report()
        self.layout = calibration_layout(self.report, ACTIONS)

    def test_unequal_selection_counts(self):
        layout = CalibrationLayout((14,)*101, (1,)+(3,)*100)
        losses = np.zeros(301)
        losses[0] = 1
        self.assertEqual(layout.selection_mean(losses), 1/101)
        self.assertNotEqual(layout.selection_mean(losses), losses.mean())

    def test_rational_reference(self):
        layout = self.layout
        n = layout.sizes[1]
        vec = [Fraction(i%23, 32) for i in range(n)]
        expected, start = 0, 0
        for count in layout.selection_counts:
            expected += sum(vec[start:start+count]) / count
            start += count
        self.assertAlmostEqual(layout.selection_mean(np.array(vec, dtype=float)), float(expected/101), places=14)

    def test_existing_selection_aggregation(self):
        ids = [(a, j+8) for a, k in zip(ACTIONS, self.layout.selection_counts) for j in range(k)]
        gen = np.random.default_rng(121)
        n = len(ids)
        v = gen.random(n)
        s = gen.random((n, 3))
        l = gen.random((n, 3))
        draws = gen.random((n, 3, 5))
        ref = selection(ids, ACTIONS, v, s, l, draws)
        mean = self.layout.selection_mean
        self.assertAlmostEqual(mean(v), ref["copy"], places=14)
        for i in range(3):
            self.assertAlmostEqual(mean(s[:, i])-mean(l[:, i]), ref["direct"][i], places=14)
            self.assertAlmostEqual(mean(draws[:, i].mean(1))-mean(l[:, i]), ref["shuffle"][i], places=14)

    def test_full_coverage(self):
        layout = CalibrationLayout((14,)*101, (3,)*101)
        self.assertEqual(layout.sizes, (1414, 303))
        v = np.random.default_rng(1).random(303)
        self.assertEqual(layout.selection_mean(v), v.reshape(101, 3).mean(1).mean())

    def test_payload_excludes_identity_and_evaluation(self):
        ref = self.layout.payload()
        self.assertEqual(set(ref), {"train_counts", "selection_counts"})
        self.assertEqual(CalibrationLayout.load(ref), self.layout)
        r = copy.deepcopy(self.report)
        for a in r["counts"]:
            if a[1] == "evaluation":
                a[3] = 7
        r["counts"].reverse()
        self.assertEqual(calibration_layout(r, ACTIONS[::-1]).payload(), ref)
        for item in [dict(ref, evaluation_counts=[7]*101), dict(ref, filename="a"),
                     dict(ref, train_counts=[True]*101), dict(ref, selection_counts=[2.0]*101),
                     dict(ref, train_counts=[0]*101), dict(ref, selection_counts=[4]*101)]:
            with self.assertRaises(ValueError):
                CalibrationLayout.load(item)

    def test_refuse_bad_vectors(self):
        n = self.layout.sizes[1]
        for v in [np.zeros(n+1), np.zeros((n, 1)), np.ones(n, dtype=int),
                  np.full(n, 1.01), np.full(n, -1e-4), np.full(n, np.nan), np.full(n, np.inf)]:
            with self.assertRaises(ValueError):
                self.layout.selection_mean(v)

    def test_refuse_stale_or_incomplete_audits(self):
        for key in ["single", "missing", "collisions", "status"]:
            with self.assertRaises(ValueError):
                calibration_layout({**self.report, key: ["hold"]}, ACTIONS)
        for row in [[ACTIONS[0], "selection", 3, 0], [ACTIONS[0], "evaluation", 7, 1],
                    [ACTIONS[0], "selection", 3, True], [ACTIONS[0], "train", 14, 2],
                    [ACTIONS[0], "selection", 4, 3], ["Other", "selection", 3, 2]]:
            r = copy.deepcopy(self.report)
            r["counts"][0] = row
            with self.assertRaises(ValueError):
                calibration_layout(r, ACTIONS)
        with self.assertRaises(ValueError):
            calibration_layout(self.report, ACTIONS[:-1])
