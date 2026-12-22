"""Synthetic fixtures for the numeric replay interface. No video or model is required."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools import replay_independent as replay


def make_table():
    rows = []
    for i, r in enumerate(replay.rules()):
        n = replay.SIZES[r.dataset][0]
        a = np.zeros((n*2, len(replay.COLUMNS)))
        a[:, 0] = i
        clip = np.repeat(np.arange(n), 2)
        a[:, 1] = clip
        kth = r.dataset == "KTH"
        a[:, 2] = clip % 4 if kth else clip
        a[:, 3] = clip // 4 % 6 if kth else -1
        a[:, 4] = clip % 2
        a[:, 5] = np.tile((2, 10), n)
        a[:, 6] = np.tile(r.steps, n)
        a[::2, 7:17] = .1
        a[1::2, 7:17] = .05
        a[:, 17:27] = .2
        a[:, 27:] = .7
        rows.append(a)
    return np.vstack(rows)


class IndependentReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = make_table()

    def test_grid(self):
        with patch.object(replay, "load_table", return_value=self.raw):
            result = replay.replay()
        self.assertEqual(len(result["rows"]), 12)
        self.assertEqual(result["video_forwards"], 20364)
        for row in result["rows"]:
            s = row["metrics"]
            self.assertNotIn("assignment", s)
            self.assertAlmostEqual(s["gain"]["relative"]["value"], .5)
            self.assertAlmostEqual(s["policies"]["shuffle"]["excess"],
                                   .05 if s["window"] == 2 else 0)
            self.assertAlmostEqual(s["policies"]["long"]["ssim"], .7)
        for g in result["statistics"].values():
            self.assertAlmostEqual(g["G"]["mean"], .05)
            self.assertAlmostEqual(g["G"]["sample_sd"], 0)
        copy = result["rows"][:-1]
        with self.assertRaisesRegex(ValueError, "seeds"):
            replay.seed_statistics(copy)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            replay.seed_statistics(copy + [copy[-1]])

    def test_invalid_clip_or_checkpoint(self):
        rule = replay.rules()[0]
        for col, value in [(0, 1), (1, 2), (2, .25), (3, 2), (4, .4), (5, 10), (6, -1)]:
            with self.subTest(column=col):
                block = self.raw[:126].copy()
                block[0, col] = value
                with self.assertRaises(ValueError):
                    replay.decode(block, 0, rule)
        with self.assertRaisesRegex(ValueError, "case rows"):
            replay.decode(block[:-2], 0, rule)

    def test_consistent_invalid_metadata(self):
        rule = replay.rules()[2]
        rows = self.raw[self.raw[:, 0] == 2]
        for column, value in [(2, 1.01), (3, -1)]:
            block = rows.copy()
            block[:2, column] = value
            with self.assertRaises(ValueError):
                replay.decode(block, 2, rule)
        data = self.raw.copy()
        data[126:128, 4] = .321
        with patch.object(replay, "load_table", return_value=data):
            with self.assertRaisesRegex(ValueError, "shared clips"):
                replay.replay()

    def test_equal_unit_weight_and_resampled_comparator(self):
        # Five clips from one person and one clip each from three others.
        # Pooling clips would reverse which fixed window has lower MSE.
        rule = replay.Rule("KTH", "convlstm", 2024, (1500, 3000), .5, .02, .5)
        labels = np.array([0]*5 + [1, 2, 3])
        keys = [str(k) for k in range(len(labels))]
        assignment = replay.assign(rule, keys, (labels == 0).astype(np.float64))
        paired = np.array([[.5, .125]]*5 + [[.125, .5]]*3)
        errors = np.repeat(paired[:, :, None], 10, axis=2)
        s = replay.score(assignment, assignment.digest(), keys, labels, errors)
        p = s["policies"]
        self.assertEqual(s["window"], 2)
        self.assertEqual(s["gain"]["value"], -.1875)
        self.assertEqual(p["short"]["risk"], .21875)
        self.assertEqual(p["long"]["risk"], .40625)
        self.assertEqual(p["motion"]["long_rate"], .25)
        self.assertEqual(p["motion"]["excess"], -.09375)
        # Each draw has k copies of person 0. Its signed gain is -.375 + k*.1875.
        # In the frozen draws the 2.5th and 97.5th percentiles of k are 0 and 3.
        self.assertEqual(s["gain"]["interval"], [-.375, .1875])
        self.assertEqual(p["shuffle"]["excess_interval"], [0., .1875])
        self.assertEqual(s["cost_curve"][0]["window"], 10)
        self.assertAlmostEqual(s["cost_curve"][10]["risk"]["motion"], .1375)
        self.assertEqual(s["leave_one_out"][0]["motion"]["excess"], 0.)
        with self.assertRaises(ValueError):
            replay.score(assignment, assignment.digest(), keys, labels, errors[:0])

    def test_file_checks(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            file = folder / replay.FILE
            for header, message in [("wrong", "header"), (",".join(replay.COLUMNS), "shape")]:
                with gzip.open(file, "wt", encoding="ascii") as stream:
                    stream.write(header + "\n1,2\n")
                meta = dict(scope="independent development", rows=20364,
                            rules_sha256=replay.RULES_SHA, file=replay.FILE, sha256=replay.sha(file))
                (folder / "manifest.json").write_text(json.dumps(meta), encoding="ascii")
                with self.assertRaisesRegex(ValueError, message):
                    replay.load_table(folder)
                with file.open("ab") as f:
                    f.write(b"0")
                with self.assertRaisesRegex(ValueError, "digest"):
                    replay.load_table(folder)


if __name__ == "__main__":
    unittest.main()
