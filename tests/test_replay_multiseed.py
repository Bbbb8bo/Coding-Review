import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.replay_multiseed import DATA, context_rows, manifest


class ContextTest(unittest.TestCase):
    def test_digest_rejects_altered_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = (DATA / "context.json").read_bytes()
            (root / "context.json").write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "manifest"):
                manifest(root, "context")
        self.assertEqual(manifest(DATA, "context")["permutation_base"], 2024)

    def setUp(self):
        self.train = np.array([[0., 0., .25], [0., 1., .75]])
        self.units = np.array([0, 1])
        orders = np.concatenate([np.roll(np.arange(8), t) for t in range(1, 6)])
        self.data = np.array([[0, j, j, -1, v, *orders, *([0]*7)] for j, v in enumerate((.5, .75))])

    def test_zero_pixel_changes_and_tie_are_retained(self):
        c = context_rows(self.data, self.train, 0, self.units, .5)
        self.assertEqual(c["motion_long"].tolist(), [False, True])
        self.assertEqual(c["changes"].shape, (2, 7))

    def test_wrong_reference_or_repeated_orders(self):
        for a in (np.arange(8), self.data[0, 13:21], np.arange(1, 9)):
            x = self.data.copy()
            x[0, 5:13] = a
            with self.assertRaises(ValueError):
                context_rows(x, self.train, 0, self.units, .5)
        with self.assertRaises(ValueError):
            context_rows(self.data, self.train, 0, self.units, .25)
