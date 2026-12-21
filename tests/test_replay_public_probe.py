import unittest

import numpy as np

from tools.replay_public_probe import check_binding, checked_pair


class TestProbeTable(unittest.TestCase):
    def setUp(self):
        self.units = np.array([0, 1])
        self.baseline = np.zeros((2, 2, 10))
        self.raw = np.zeros((18, 26))
        self.raw[:, 0:2] = (2, 1)
        self.raw[:, 2] = self.raw[:, 3] = np.repeat([0, 1], 9)
        self.raw[:, 4] = np.tile(np.arange(9), 2)

    def decode(self, x):
        return checked_pair(x, 2, 1, self.units, self.baseline)

    def test_reject_unrelated_archive_or_relabelled_steps(self):
        steps = {"ds/model": [150, 300]}
        meta = dict(source_return="source", steps=steps)
        check_binding(meta, "source", steps)
        with self.assertRaises(ValueError):
            check_binding(meta, "new", steps)
        for value in ({}, {"ds/model": [300, 150]}, {"ds/model": [150, 450]}):
            with self.subTest(steps=value), self.assertRaises(ValueError):
                check_binding(meta, "source", value)

    def test_zero_change_rows_kept(self):
        mse, mae, count = self.decode(self.raw)
        self.assertEqual(mse.shape, (2, 9, 10))
        self.assertEqual(mae.shape, (2, 9, 10))
        self.assertEqual(count.shape, (2, 7))
        self.assertEqual(count.sum(), 0)

    def test_row_scope(self):
        for col, value in enumerate([1, 2, 1, 1, 4, 1, .001]):
            with self.subTest(column=col):
                bad = self.raw.copy()
                bad[0, col] = value
                with self.assertRaises(ValueError):
                    self.decode(bad)
        with self.assertRaises(ValueError):
            self.decode(self.raw[:-1])
        for value in (0.5, -1, 32769):
            bad = self.raw.copy()
            bad[3, 5] = value
            with self.assertRaises(ValueError):
                self.decode(bad)
