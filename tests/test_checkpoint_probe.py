import unittest
from types import SimpleNamespace

import numpy as np
import torch

from temporal_review.checkpoint_probe import checkpoint_errors
from temporal_review.history_probe import probe_batch


class FirstAndLast:
    training = False

    def __init__(self, width):
        self.spec = SimpleNamespace(dataset="fixture", family="toy", window=width, seed=2024)
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        assert not torch.is_grad_enabled() and x.shape[1] == self.spec.window
        return ((x[:, :1] + x[:, -1:]) / 2).expand(-1, 10, -1, -1, -1)


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        self.frames = np.random.default_rng(12).random((3, 20, 1, 64, 64), dtype=np.float32)
        self.frames[-1] = .5
        self.rows = [dict(dataset="fixture", sample_id=str(k), origin=9, split="dev",
                          role="select", unit=str(k // 2)) for k in range(3)]
        self.primary = probe_batch(self.frames, self.rows, FirstAndLast(2), FirstAndLast(10))

    def test_split_inference_same_errors(self):
        x = self.frames.copy()
        short, long = FirstAndLast(2), FirstAndLast(10)
        a = checkpoint_errors(short, x, self.rows, self.primary)
        b = checkpoint_errors(long, x, self.rows, self.primary)
        for k, label in enumerate(("mse", "mae")):
            np.testing.assert_array_equal(np.concatenate((a[k], b[k]), axis=1), self.primary[label])
        np.testing.assert_array_equal(x, self.frames)
        self.assertEqual((short.calls, long.calls), (1, 8))

    def test_input_checks(self):
        for field in ("motion", "permutations", "changed"):
            bad = {key: v.copy() for key, v in self.primary.items()}
            bad[field].flat[0] += 1
            model = FirstAndLast(10)
            with self.subTest(field=field), self.assertRaises(ValueError):
                checkpoint_errors(model, self.frames, self.rows, bad)
            self.assertEqual(model.calls, 0)

    def test_binding_on_both_widths(self):
        for width in (2, 10):
            for label in ("dataset", "role", "split"):
                wrong = [dict(self.rows[0], **{label: "other"}), *self.rows[1:]]
                with self.assertRaises(ValueError):
                    checkpoint_errors(FirstAndLast(width), self.frames, wrong, self.primary)
            model = FirstAndLast(width)
            model.spec.seed = 2025
            with self.assertRaises(ValueError):
                checkpoint_errors(model, self.frames, self.rows, self.primary)

    def test_incomplete_last_batch_keeps_zero_changes(self):
        final = {k: v[-1:] for k, v in self.primary.items()}
        for y in checkpoint_errors(FirstAndLast(10), self.frames[-1:], self.rows[-1:], final):
            self.assertTrue(np.array_equal(y, np.zeros((1, 8, 10))))
