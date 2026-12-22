import unittest
from dataclasses import replace

import numpy as np

from temporal_review.policy_evaluation import Rule, assign, frame_ssim, score


class Rules(unittest.TestCase):
    def setUp(self):
        self.rule = Rule("KTH", "simvp_lite_v1", 2025, (3000, 2850), .5, .05, 1.)
        self.ids = ("a", "b", "c", "d", "e")
        self.units = np.array([0, 0, 1, 2, 3])
        self.motion = np.array([.1, .5, .8, .2, 1.])
        self.d = assign(self.rule, self.ids, self.motion)
        self.m = np.repeat(np.array([[.25, .75], [.25, .75], [.75, .25],
                                     [.25, .75], [.75, .25]])[:, :, None], 10, -1)

    def test_freeze_before_labels_and_strict_ties(self):
        self.assertEqual(self.d.motion_long, (False, False, True, False, True))
        self.assertEqual(self.rule.window(), 2)
        self.assertEqual(self.rule.window(0), 10)
        self.assertEqual(Rule.from_record(self.rule.record()), self.rule)
        for bad in (dict(steps=(3000, 3150)), dict(seed=2025.), dict(signal=float("nan")),
                    dict(threshold=1.2), dict(copy=0.), dict(family="unknown")):
            with self.assertRaises(ValueError):
                replace(self.rule, **bad)
        with self.assertRaises(ValueError):
            Rule.from_record(dict(self.rule.record(), shuffle_window=10))
        with self.assertRaises(TypeError):
            assign(self.rule, self.ids, self.motion, self.m)

    def test_macro_and_reselect_fixed_comparator_after_omission(self):
        report = score(self.d, self.d.digest(), self.ids, self.units, self.m, mae=self.m, ssim=1-self.m)
        p = report["policies"]
        self.assertEqual(p["motion"]["excess"], -.25)
        self.assertEqual(p["shuffle"]["risk"], .5)
        self.assertEqual(p["motion"]["mae"], .25)
        self.assertEqual(p["motion"]["ssim"], .75)
        self.assertEqual(p["short"]["horizons"]["5"], .5)
        self.assertEqual(report["cost_curve"][0]["window"], 10)
        self.assertEqual(report["sensitivity"]["5"]["window"], 2)
        for row in report["leave_one_out"]:
            self.assertAlmostEqual(row["motion"]["excess"], -1/6)
        self.assertEqual(report["individuals"][0]["motion"]["excess"], 0.)

    def test_no_target_feedback(self):
        w = [score(self.d, self.d.digest(), self.ids, self.units, m)["window"]
             for m in (self.m, 1-self.m, np.zeros_like(self.m))]
        self.assertEqual(w, [2, 2, 2])

    def test_binding_and_numerical_rejections(self):
        with self.assertRaises(ValueError):
            score(self.d, self.d.digest(), self.ids[::-1], self.units, self.m)
        d = replace(self.d, rule=replace(self.rule, seed=2026))
        with self.assertRaises(ValueError):
            score(d, self.d.digest(), self.ids, self.units, self.m)
        for bad in (None, self.m[:, :, :9], self.m.astype(np.float32), self.m * np.nan,
                    np.full_like(self.m, -1.), self.m[:-1]):
            with self.assertRaises(ValueError):
                score(self.d, self.d.digest(), self.ids, self.units, bad)
        with self.assertRaises(ValueError):
            score(self.d, self.d.digest(), self.ids, self.units, self.m, mae=np.zeros_like(self.m))
        with self.assertRaises(ValueError):
            assign(self.rule, ["x"]*5, self.motion)
        with self.assertRaises(ValueError):
            assign(self.rule, self.ids, self.motion * np.nan)

    def test_gain_comparison_and_loss_are_distinct(self):
        a = np.full_like(self.m, .5)
        a[:, 1] -= .015
        result = score(self.d, self.d.digest(), self.ids, self.units, a)
        self.assertFalse(result["sensitivity"]["5"]["disagreement"])
        self.assertAlmostEqual(result["policies"]["shuffle"]["excess"], .015)
        self.assertEqual(len(result["gain"]["relative"]["bands"]), 21)
        zero = score(self.d, self.d.digest(), self.ids, self.units, 0*a)
        self.assertIsNone(zero["gain"]["relative"])

    def test_action_units_and_coverage(self):
        units = np.repeat(np.arange(4), 6)
        acts = np.tile(np.arange(6), 4)
        ids = [str(j) for j in range(24)]
        chosen = assign(self.rule, ids, np.ones(24))
        x = np.zeros((24, 2, 10))
        r = score(chosen, chosen.digest(), ids, units, x, actions=acts)
        self.assertEqual(len(r["actions"]), 6)
        acts[0] = 1
        with self.assertRaises(ValueError):
            score(chosen, chosen.digest(), ids, units, x, actions=acts)


class StructuralSimilarity(unittest.TestCase):
    def test_constants_and_identity(self):
        x = np.zeros((2, 11, 11))
        np.testing.assert_allclose(frame_ssim(x, x), 1., atol=1e-12)
        np.testing.assert_allclose(frame_ssim(x, x+1), .0001/1.0001, rtol=1e-10)
        x = np.random.default_rng(1).random((2, 10, 64, 64))
        np.testing.assert_allclose(frame_ssim(x, x), 1., rtol=0., atol=1e-12)

    def test_independent_valid_weighted_moments(self):
        x, y = np.random.default_rng(8).random((2, 13, 15))
        xx, yy = np.mgrid[-5:6, -5:6]
        weights = np.exp(-(xx**2 + yy**2) / 4.5)
        weights /= weights.sum()
        ref = []
        for i in range(3):
            for j in range(5):
                a, b = x[i:i+11, j:j+11], y[i:i+11, j:j+11]
                m, n = (a*weights).sum(), (b*weights).sum()
                ca, cb = a-m, b-n
                va, vb = (weights*ca**2).sum(), (weights*cb**2).sum()
                cov = (weights*ca*cb).sum()
                ref.append((2*m*n+.0001)*(2*cov+.0009)/((m*m+n*n+.0001)*(va+vb+.0009)))
        self.assertAlmostEqual(float(frame_ssim(x, y)), np.mean(ref), places=12)

    def test_rejects_invalid_frame(self):
        x = np.zeros((11, 11))
        for bad in (x[:10], x-1, x*np.nan, x+2):
            with self.assertRaises(ValueError):
                frame_ssim(bad, bad)
