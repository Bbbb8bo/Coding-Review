"""Synthetic tests for the frozen-rule interface. No evaluation files are used."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from tools import freeze_policy
from temporal_review.policy_evaluation import Rule, assign, score


class GridAndPairing(unittest.TestCase):
    def test_fixture_decisions_across_all_seeds(self):
        for ds, n, count, tail in (("MovingMNIST", 63, 63, 7), ("KTH", 1634, 4, 2)):
            ids = tuple(f"fixture-{i}" for i in range(n))
            units = np.arange(n) % count
            actions = np.arange(n) // count % 6 if count == 4 else None
            motion = (np.arange(n) % 3).astype(np.float64) * .25
            orders = [slice(i, min(n, i+8)) for i in range(0, n, 8)]
            self.assertEqual(orders[-1].stop - orders[-1].start, tail)
            for family in ("convlstm", "simvp_lite_v1"):
                for seed in (2024, 2025, 2026):
                    rule = Rule(ds, family, seed, (1500, 3000), .25, .04, .5)
                    before = assign(rule, ids, motion)
                    applied = [assign(rule, ids[i], motion[i]) for i in orders]
                    self.assertEqual(before.motion_long, sum((x.motion_long for x in applied), ()))
                    values = np.random.default_rng(seed).random((n, 2, 10))
                    out = score(before, before.digest(), ids, units, values, mae=values, ssim=1-values,
                                actions=actions)
                    self.assertEqual(out["window"], 10)
                    self.assertEqual(out["policies"]["shuffle"]["risk"], out["policies"]["long"]["risk"])
                    self.assertEqual(out["policies"]["shuffle"]["risk"], out["cost_curve"][0]["risk"]["long"])

    def test_recompute_reference_for_every_draw(self):
        # Different people prefer opposite windows. The pooled risks tie.
        rule = Rule("KTH", "convlstm", 2024, (1500, 1500), .1, .0, .5)
        ids = ("A", "B", "C", "D")
        decision = assign(rule, ids, np.zeros(4))
        x = np.array([[.25, .75], [.25, .75], [.75, .25], [.75, .25]])
        report = score(decision, decision.digest(), ids, np.arange(4), np.repeat(x[:, :, None], 10, axis=2))
        draws = np.random.default_rng(731).integers(0, 4, size=(2000, 4))
        means = x[draws].mean(1)
        expected = np.quantile(means[:, 0] - means.min(1), [.025, .975])
        self.assertGreater(expected[1], 0.)
        np.testing.assert_array_equal(report["policies"]["short"]["excess_interval"], expected)
        self.assertEqual(report["leave_one_out"][0]["long"]["excess"], 0.)
        self.assertEqual(report["leave_one_out"][2]["short"]["excess"], 0.)

    def test_only_selection_quantities_may_determine_window(self):
        rows = []
        for seed in freeze_policy.replay.SEEDS:
            for ds, family in freeze_policy.replay.prior.PAIR_ORDER:
                rows.append(dict(group=ds + "/" + family, cap=3000, role="best", seed=seed,
                                 steps=[1500, 3000], summary={"window": 2,
                                 "conditions": {"shuffle": {"S": .025, "copy": .5}}}))
        meta = {"thresholds": {"KTH": .25, "MovingMNIST": .5}, "clean": {}, "anchor": ["fixture"]}
        with patch.object(freeze_policy.replay, "manifest", return_value=meta), \
             patch.object(freeze_policy.replay, "replay", return_value={"rows": rows}):
            a = freeze_policy.freeze()
            self.assertEqual(len(a["rules"]), 12)
            rows[0]["summary"]["conditions"]["shuffle"]["G"] = -.9
            self.assertEqual(a, freeze_policy.freeze())
            original = copy.deepcopy(rows[0])
            rows[0]["role"] = "latest"
            with self.assertRaises(ValueError):
                freeze_policy.freeze()
            rows[0] = original
            rows.pop()
            with self.assertRaises(ValueError):
                freeze_policy.freeze()
