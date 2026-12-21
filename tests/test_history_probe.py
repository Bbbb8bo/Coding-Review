import unittest
from types import SimpleNamespace

import numpy as np
import torch

from temporal_review.history_probe import last_motion, plans, probe_batch, variants


class Copy:
    training = False

    def __init__(self, window):
        self.spec = SimpleNamespace(dataset="fixture", family="copy", seed=2024, window=window)

    def __call__(self, x):
        if x.shape[1] != self.spec.window:
            raise AssertionError("wrong window")
        return x[:, -1:].expand(-1, 10, -1, -1, -1)


class TestHistoryProbe(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(dataset="fixture", split="dev", role="select", unit="u",
                          sample_id=f"s{i}", origin=9) for i in range(3)]
        self.frames = np.zeros((3, 20, 1, 64, 64), dtype=np.float32)
        self.frames[:2] = (np.arange(20) / 32).reshape(1, 20, 1, 1, 1)

    def test_reordering_and_zero_change(self):
        before = self.frames.copy()
        a = probe_batch(self.frames, self.rows, Copy(2), Copy(10))
        self.assertEqual(a["mse"].shape, (3, 9, 10))
        self.assertEqual(a["mae"].shape, (3, 9, 10))
        self.assertTrue(np.array_equal(self.frames, before))
        self.assertTrue(np.all(a["changed"][2] == 0))
        self.assertTrue(np.all(a["changed"][:2] > 0))
        self.assertTrue(np.all(a["mse"][0] == (np.arange(1, 11) / 32) ** 2))
        self.assertTrue(np.all(a["mae"][0] == np.arange(1, 11) / 32))
        self.assertTrue(np.array_equal(a["permutations"], plans(self.rows[::-1]).numpy()[::-1]))
        for i in range(3):
            b = probe_batch(self.frames[i:i+1], [self.rows[i]], Copy(2), Copy(10))
            for k in a:
                self.assertTrue(np.array_equal(b[k][0], a[k][i]))

    def test_unseen_target_and_controls(self):
        old = last_motion(self.frames)
        self.frames[:, 10:] = .99
        self.assertTrue(np.array_equal(last_motion(self.frames), old))
        x = torch.from_numpy(self.frames[:, :10].copy())
        v, counts = variants(x, plans(self.rows))
        self.assertTrue(torch.equal(v[5][:, :8], x[:, :8].flip(1)))
        self.assertTrue(torch.equal(v[6][:, :8], x[:, 8:9].expand(-1, 8, -1, -1, -1)))
        for j in range(7):
            self.assertTrue(torch.equal(v[j][:, 8:], x[:, 8:]))
            self.assertEqual(counts[0, j], int(torch.count_nonzero(v[j][0] != x[0])))

    def test_bad_roles_and_pairs(self):
        with self.assertRaises(ValueError):
            plans([self.rows[0], self.rows[0]])
        with self.assertRaises(ValueError):
            plans([dict(self.rows[0], role="assess")])
        with self.assertRaises(ValueError):
            probe_batch(self.frames, self.rows, Copy(10), Copy(2))
        original = plans(self.rows)
        original[0, 1] = original[0, 0]
        with self.assertRaises(ValueError):
            variants(torch.from_numpy(self.frames[:, :10]), original)
