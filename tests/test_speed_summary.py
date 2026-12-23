import unittest
from unittest.mock import patch

import numpy as np

from temporal_review import speed_summary as ss
from temporal_review.speed_fixture import fake_index, toy_records


class TestPairedStability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.p, cls.pins, cls.rows = toy_records()

    def test_two_valid_seed_labels_cannot_trade_places(self):
        a, p, proof, rows = toy_records(seed_attack=True)
        with patch.object(ss, "DRAWS", 100):
            original = ss.summarize(a, p, proof, rows)
        self.assertFalse(original["paired_reversal"])
        group = [i for i, r in enumerate(rows) if r[0] == "toy-33"
                 and r[2] == "SimVP-Lite" and r[3] in (2024, 2025)]
        self.assertEqual(len(group), 2)
        i, j = group
        for fields, reason in (((3,), "row binding"), ((6,), "score binding"),
                               ((3, 4), "score binding"), ((2,), "row binding")):
            x, y = list(rows[i]), list(rows[j])
            for k in fields:
                x[k], y[k] = y[k], x[k]
            if fields == (2,):
                x[2] = "ConvLSTM"
            bad = rows.copy()
            bad[i], bad[j] = x, y
            with self.assertRaisesRegex(ValueError, reason):
                ss.summarize(a, p, proof, bad)

    def test_ordered_rows_and_shared_references(self):
        self.assertEqual(len(self.rows), 1503*6)
        _, a, p, f = ss._assemble(self.a, self.p, self.pins, reversed(self.rows))
        np.testing.assert_array_equal(a[:33], p[:33])
        self.assertEqual((a.shape, p.shape, f.shape), ((512, 2, 3, 10, 4),)*3)
        self.assertAlmostEqual(p[0, 0, 1, 0, 0], .06)
        self.assertAlmostEqual(f[0, 0, 1, 0, 0], .08)

    def test_missing_duplicate_and_substituted(self):
        for records in [self.rows[:-1], self.rows+[self.rows[0]], self.rows[:1]*2]:
            with self.assertRaises(ValueError):
                ss._assemble(self.a, self.p, self.pins, records)
        for i, bad in enumerate((self.a[3], 2, "new", 2025.0, self.rows[6][4], tuple(range(10)),
                                 np.full((10, 4), np.nan))):
            row = list(self.rows[0])
            row[i] = bad
            with self.assertRaises(ValueError):
                ss._assemble(self.a, self.p, self.pins, [row]+self.rows[1:])

    def test_same_clips_but_wrong_shared_groups_or_order(self):
        # Swapping one shared group with a P-only group preserves all clip IDs.
        shifted = [self.p[-1]] + self.a[1:]
        for group in (shifted, self.a[::-1]):
            with self.assertRaisesRegex(ValueError, "roster"):
                ss._assemble(group, self.p, self.pins, self.rows)

    def test_bulk_checks(self):
        for n, limit in ((511, 512), (512, 255)):
            with self.assertRaises(ValueError):
                ss._assemble(self.a[:n], self.p[:limit], self.pins, self.rows)
        with self.assertRaises(ValueError):
            ss._assemble(self.a[:-1]+self.a[:1], self.p, self.pins, self.rows)
        with self.assertRaises(ValueError):
            ss._assemble(self.a, self.p, self.pins, self.rows[:-1]+[self.rows[0]])

    def test_frozen_controls(self):
        row = list(self.rows[0])
        row[-1] = row[-1].copy()
        row[-1][0, 3] = .9
        with self.assertRaisesRegex(ValueError, "control"):
            changed = [tuple(row)]+self.rows[1:]
            ss._assemble(self.a, self.p, fake_index(self.pins.clips, changed, self.a, self.p), changed)

    def test_one_seed_can_veto_and_threshold_is_strict(self):
        item = dict(stability98_75=(.01, .05), seeds={k: dict(estimate=v)
                     for k, v in zip(ss.SEEDS, (.001, .002, -.0001))})
        self.assertFalse(ss._direction(item, 1))
        item["seeds"][2026]["estimate"] = .01
        self.assertTrue(ss._direction(item, 1))
        item["stability98_75"] = (0., .05)
        self.assertFalse(ss._direction(item, 1))
        self.assertIsNone(ss._ratio(.1, 1e-12))
        self.assertIsNone(ss._ratio(.1, 0))

    def test_selected_subset_alone_cannot_establish_reversal(self):
        # Leave the A effect positive but remove the stable P1 sign in one seed.
        rows = []
        for r in self.rows:
            if r[0].startswith("extra-") and r[1:4] == (1, "SimVP-Lite", 2026):
                v = r[-1].copy()
                v[:, 1] = .07
                r = (*r[:-1], v)
            rows.append(r)
        with patch.object(ss, "DRAWS", 90):
            proof = fake_index(self.pins.clips, rows, self.a, self.p)
            result = ss.summarize(self.a, self.p, proof, rows)
        self.assertTrue(result["A_positive"])
        self.assertTrue(result["delta_negative"])
        self.assertFalse(result["paired_reversal"])

    def test_fallback_no_flip(self):
        for count, flag in ((0, "A_only"), (256, "exploratory"), (511, "exploratory")):
            p = self.p[:count]
            keys = {(g, 1) for g in self.a+p} | {(g, 2) for g in p}
            with patch.object(ss, "DRAWS", 45):
                rows = [r for r in self.rows if r[:2] in keys]
                proof = fake_index({k:self.pins.clips[k] for k in keys}, rows, self.a, p)
                result = ss.summarize(self.a, p, proof, rows)
            self.assertEqual(result["eligibility"], flag)
            self.assertTrue(result["A_positive"])
            self.assertFalse(result["paired_reversal"])

    def test_paired_draws_agree_with_direct_reweighting(self):
        x = np.random.default_rng(25).normal(size=(7, 3, 2, 3))
        x[:, 2] = x[:, 1] - x[:, 0]
        with patch.object(ss, "DRAWS", 213):
            pooled, per_seed = ss._resample(x, 41002)
        rng = np.random.Generator(np.random.PCG64(41002))
        indices = rng.integers(7, size=(213, 7))
        weights = np.stack([np.bincount(r, minlength=7) / 7 for r in indices])
        y = np.tensordot(weights, x, axes=(1, 0))
        np.testing.assert_allclose(pooled, np.quantile(y.mean(axis=-1), [.00625,.99375], axis=0))
        np.testing.assert_allclose(per_seed, np.quantile(y, [.025,.975], axis=0))
