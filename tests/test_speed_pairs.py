"""All pixels here are generated procedurally, never read from MNIST."""
import dataclasses
import random
import unittest
from unittest.mock import patch

from temporal_review import moving_mnist as mm
from temporal_review import speed_pairs as sp


def artificial():
    r = random.Random(772)
    data = [r.randbytes(784) for _ in range(1800)]
    data.append(data[0])
    labels = [j % 10 for j in range(1800)] + [7]
    pool = mm.build_source_pools(
        data, labels, image_file_sha256="0"*64, label_file_sha256="1"*64,
        image_file_md5="2"*32, label_file_md5="3"*32)
    records = [{"digest": sp.digest(b), "label": str(k), "index": str(i),
                "split": mm.source_split_for_digest(sp.digest(b))}
               for i, (b, k) in enumerate(zip(data, labels))]
    return pool, records


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pool, cls.records = artificial()
        cls.ids = sp.identity_pool(reversed(cls.records), len(cls.records))
        cls.dev = [sp.draw(cls.ids, "dev", i) for i in range(128, 138)]

    def test_replay_original_generator_with_synthetic_bytes(self):
        for s, i in [("train", 11), ("dev", 128), ("dev", 4224)]:
            native = mm.generate_sample(self.pool, s, i)
            scene = sp.draw(self.ids, s, i)
            sp.check_native(scene, mm.split_row_for_sample(native))
            self.assertEqual(scene.identity(), sp.draw(self.pool, s, i).identity())
            self.assertTrue(all(a.pixels == b"" for a in scene.sources))

    def test_canonical_duplicate(self):
        for s, labels in self.ids.by_split_label.items():
            for k, items in labels.items():
                expected = self.pool.by_split_label[s][k]
                self.assertEqual(items, tuple(dataclasses.replace(x, pixels=b"") for x in expected))

    def test_bad_source_or_missing_history(self):
        for records in (self.records[1:], self.records+[self.records[0]],
                        [{**self.records[0], "split": "other"}]+self.records[1:]):
            with self.assertRaises(ValueError):
                sp.identity_pool(records, len(self.records))
        with self.assertRaises(ValueError):
            sp.history(self.ids, [])

    def test_bad_bindings(self):
        row = mm.split_row_for_sample(mm.generate_sample(self.pool, "dev", 128))
        for field, value in (("candidate_index", False), ("sample_seed", -1)):
            with self.assertRaises(ValueError):
                sp.check_native(self.dev[0], {**row, "parameters": {**row["parameters"], field: value}})
        row["parameters"]["trajectory"][0]["velocity_quarter_units_per_frame"][0] += 1
        with self.assertRaises(ValueError):
            sp.check_native(self.dev[0], row)

    def test_single_track_or_source_blocks_whole_draw(self):
        first, second = self.dev[:2]
        reg = sp.Reservations([first])
        unique = next(x for x in self.dev[1:] if not set(x.hashes).intersection(first.hashes))
        shared = dataclasses.replace(second, sources=(first.sources[0], second.sources[1]))
        self.assertEqual(reg.add(shared, "A"), "source")
        reused = dataclasses.replace(unique, tracks=(first.tracks[0], unique.tracks[1]))
        self.assertEqual(reg.add(reused, "A"), "original_track")
        self.assertEqual(reg.add(unique, "A"), "accepted")

    def test_rejected_extra_does_not_reserve_and_shared_keeps_A(self):
        group = next(s for s in self.dev if None in s.twice())
        reg = sp.Reservations([])
        self.assertEqual(reg.add(group, "extra"), "bounds")
        self.assertFalse(reg.sources or reg.paths or reg.p)
        self.assertEqual(reg.add(group, "A"), "accepted")
        self.assertEqual(reg.add(group, "shared"), "bounds")
        self.assertEqual(list(reg.a.values()), [group])
        with self.assertRaises(ValueError):
            reg.add(dataclasses.replace(group, candidate=-1), "shared")

    def test_shared_and_supplemental_track_conflicts(self):
        s = self.dev[0]
        x, y = self.dev[1].tracks
        reg = sp.Reservations([])
        with patch.object(sp.Scene, "twice", return_value=(s.tracks[0], y)):
            self.assertEqual(reg.add(s, "extra"), "within_pair")
        with patch.object(sp.Scene, "twice", return_value=(x, y)):
            reg.paths.add(x)
            self.assertEqual(reg.add(s, "extra"), "fast_track")
            self.assertEqual(reg.paths, {x})
            self.assertFalse(reg.sources or reg.p)
            reg.paths.clear()
            self.assertEqual(reg.add(s, "A"), "accepted")
            self.assertEqual(reg.add(s, "shared"), "accepted")
            self.assertEqual(len(reg.sources), 2)
            self.assertEqual(len(reg.paths), 4)

    def test_fixed_limits(self):
        for a, p, result in [(511, 512, "stop"), (512, 255, "A_only"), (512, 256, "exploratory"),
                             (512, 511, "exploratory"), (512, 512, "full")]:
            self.assertEqual(sp.permission(a, p), result)
        for bad in (-1, 513, True, 2.0):
            with self.assertRaises(ValueError):
                sp.permission(512, bad)
