"""Synthetic replay checks. No checkpoint, data download or GPU required."""

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from temporal_review.heldout_io import (
    CHANNELS, CONTROLS, MODELS, SEEDS, SETS, VALUE_HEADER,
    batches, file_hash, read_block, read_units, rule_index,
)


class TestHeldoutIO(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.values = np.zeros((3, 2, 10, 3), dtype="<f8")
        self.values[:] = (0.1, 0.25, 0.77)
        self.values[-1, 1, -1, 2] = np.nextafter(0.77, 1.0)
        self.name = "synthetic.csv.gz"

    def make_table(self, name, header, rows):
        with gzip.open(self.folder / name, "wt", encoding="ascii", newline="\n") as stream:
            stream.write(",".join(header) + "\n")
            for row in rows:
                stream.write(",".join(map(str, row)) + "\n")
        return {"rows": len(rows), "file": name, "sha256": file_hash(self.folder / name)}

    def block(self, order=None):
        rows = [[k // 2, k % 2, *v] for k, v in enumerate(self.values.reshape(6, 30).tolist())]
        meta = self.make_table(self.name, VALUE_HEADER, [rows[i] for i in (order or range(6))])
        meta["binary64"] = hashlib.sha256(self.values.tobytes()).hexdigest()
        return meta

    def read(self, meta):
        return read_block(self.folder, meta, self.name, 3, 2)

    def test_binary64_roundtrip(self):
        self.assertEqual(self.read(self.block()).tobytes(), self.values.tobytes())

    def test_same_length_swaps(self):
        for swap in ([1, 0, 2, 3, 4, 5], [2, 3, 0, 1, 4, 5]):
            with self.assertRaisesRegex(ValueError, "order"):
                self.read(self.block(swap))

    def test_changed_bytes_and_changed_values(self):
        meta = self.block()
        with (self.folder / self.name).open("ab") as stream:
            stream.write(b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.read(meta)
        self.values[-1, 1, -1, 2] = 0.77
        changed = self.block()
        changed["binary64"] = meta["binary64"]
        with self.assertRaisesRegex(ValueError, "binary64"):
            self.read(changed)

    def test_finite_range_and_consistency(self):
        for triple in ((np.nan, 0.1, 0.3), (0.7, 0.1, 0.8), (0.1, 0.7, 0.8), (0.1, 0.2, 1.5)):
            self.values[0, 0, 0] = triple
            with self.assertRaises(ValueError):
                self.read(self.block())

    def test_invalid_relative_name(self):
        meta = self.block()
        meta["file"] = "../synthetic.csv.gz"
        with self.assertRaisesRegex(ValueError, "binding"):
            self.read(meta)

    def test_subject_action_coverage(self):
        rows = [[j, j // 6, j % 6, int(j < 15)] for j in range(54)]

        def check():
            meta = self.make_table("KTH-units.csv.gz", ["row", "unit", "action", "motion_long"], rows)
            meta["units"] = 9
            return read_units(self.folder, meta, "KTH", 54)

        units, actions, motion = check()
        self.assertEqual(len(set(zip(units, actions))), 54)
        self.assertEqual(motion.sum(), 15)
        rows[0][2] = 1
        with self.assertRaisesRegex(ValueError, "coverage"):
            check()

    def test_wrong_motion_or_video_units(self):
        for row in ([0, 0, -1, 2], [0, 1, -1, 0], [0, 0, -1, .25]):
            meta = self.make_table("MovingMNIST-units.csv.gz", ["row", "unit", "action", "motion_long"],
                                   [row, [1, 1, -1, 0]])
            meta["units"] = 2
            with self.assertRaises(ValueError):
                read_units(self.folder, meta, "MovingMNIST", 2)

    def test_rule_binding_and_strict_tie(self):
        rows = [dict(dataset=ds, family=family, seed=seed, steps=[150, 300],
                     select_S=0.05, select_C=1.0, shuffle_window=2)
                for ds in SETS for family in MODELS for seed in SEEDS]
        self.assertEqual(len(rule_index(rows)), 12)
        with self.assertRaisesRegex(ValueError, "rules"):
            rule_index(rows[:-1] + rows[:1])
        rows[-1]["shuffle_window"] = 10
        with self.assertRaisesRegex(ValueError, "window"):
            rule_index(rows)

    def test_manifest_must_be_pinned(self):
        meta = self.folder / "manifest.json"
        meta.write_text(json.dumps({"channels": CHANNELS, "controls": CONTROLS}), encoding="ascii")
        with self.assertRaisesRegex(ValueError, "manifest"):
            next(batches(self.folder, self.folder / "missing.json", "0" * 64))
