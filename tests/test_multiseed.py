import copy
import unittest

import numpy as np

from temporal_review.multiseed import (action_effects, pair_report, policy_summary, predictions,
                                       seed_statistics)


def synthetic_pair():
    units = np.array([0, 0, 1])
    errors = np.zeros((3, 9, 10), dtype=np.float64)
    errors[:, 0] = np.array([.75, .75, .25])[:, None]
    errors[:, 1] = np.array([.25, .25, .5])[:, None]
    errors[:, 2:7] = .5
    errors[:, 7:] = .75
    return pair_report(errors, errors.copy(), np.ones((3, 10)), units,
                       np.array([True, True, False]))


class DecisionTest(unittest.TestCase):
    def test_macro_policy_loss_and_negative_excess(self):
        result = synthetic_pair()
        main = result["summary"]["conditions"]["shuffle"]
        self.assertEqual((main["S"], main["G"], main["D"]), (.125, .125, 0.))
        self.assertEqual(main["relative"]["D"]["value"], 0.)
        p = result["policy"]["policies"]
        self.assertEqual(p["short"]["risk"], .5)
        self.assertEqual(p["long"]["risk"], .375)
        self.assertEqual(p["motion"]["risk"], .25)
        self.assertEqual(p["motion"]["long_rate"], .5)
        self.assertEqual(p["motion"]["excess"], -.125)
        self.assertEqual(p["shuffle"]["excess"], 0.)

    def test_strict_threshold_and_recompute_fixed_comparator(self):
        scores = np.array([[.5, .48], [.5, .48]])
        report = policy_summary(scores, np.arange(2), np.array([False, True]), .05, 1.)
        self.assertEqual(report["window"], 2)
        self.assertAlmostEqual(report["policies"]["shuffle"]["excess"], .02)
        curve = report["cost_curve"]
        self.assertEqual([k["window"] for k in curve], [10]*5 + [2]*6)
        self.assertEqual(curve[5]["excess"]["short"], 0.)
        self.assertAlmostEqual(curve[5]["excess"]["long"], .03)
        self.assertAlmostEqual(curve[5]["excess"]["motion"], .015)
        self.assertAlmostEqual(curve[0]["excess"]["shuffle"], 0.)

    def test_malformed_mask_and_units(self):
        for labels, mask in [(np.array([1, 2]), np.array([True, False])),
                             (np.arange(2), np.array([0, 1]))]:
            with self.assertRaises(ValueError):
                policy_summary(np.ones((2, 2)), labels, mask, 0., .5)

    def test_paired_draws_for_perfectly_constant_gain(self):
        clean = np.array([[.75, .5], [.375, .125], [.5, .25], [.75, .5]])
        p = policy_summary(clean, np.arange(4), np.ones(4, dtype=bool), 0., .5)
        self.assertEqual(p["policies"]["short"]["excess_interval"], [.25, .25])
        self.assertEqual(len(p["policies"]["long"]["omit_one"]), 4)

    def test_action_requires_each_person(self):
        actions = np.repeat(np.arange(6), 4)
        units = np.tile(np.arange(4), 6)
        errors = np.zeros((24, 9, 10))
        self.assertEqual(len(action_effects(errors, units, actions)), 6)
        with self.assertRaises(ValueError):
            action_effects(errors[1:], units[1:], actions[1:])


class MultiSeedTest(unittest.TestCase):
    def setUp(self):
        example = synthetic_pair()
        self.rows = [dict(group=ds + "/simvp_lite_v1", seed=s, cap=3000, role="best",
                          **copy.deepcopy(example))
                     for ds in ("KTH", "MovingMNIST") for s in (2024, 2025, 2026)]
        for j, row in enumerate(self.rows):
            a = row["summary"]["conditions"]["shuffle"]
            a.update(S=.05 if j < 3 else .3, G=.1, D=-.05 if j < 3 else .2)

    def test_predictions_can_fail_independently_and_secondary_does_not_rescue(self):
        self.rows[1]["summary"]["conditions"]["shuffle"].update(S=.07, D=-.03)
        self.rows[-1]["summary"]["conditions"]["shuffle"].update(S=.1, D=0.)
        other = copy.deepcopy(self.rows[0])
        other.update(seed=2025, role="latest")
        flags = predictions(self.rows + [other])
        self.assertEqual([r["opposite_signs"] for r in flags], [True, True, False])
        self.assertEqual([r["kth_underselection"] for r in flags], [True, False, True])

    def test_uses_seed_sample_sd_and_equal_weights(self):
        for r, v in zip(self.rows[:3], [.25, .5, .75], strict=True):
            r["summary"]["conditions"]["shuffle"]["G"] = v
        result = seed_statistics(self.rows)
        self.assertEqual(result[0]["metrics"]["G"], dict(mean=.5, sample_sd=.25))

    def test_refuses_duplicate_missing_or_different_reference(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[0]]):
            for fn in (seed_statistics, predictions):
                with self.assertRaises(ValueError):
                    fn(rows)
        self.rows[0]["summary"]["conditions"]["shuffle"]["copy"] = .25
        with self.assertRaises(ValueError):
            seed_statistics(self.rows)
