"""Tests of the published, anonymized clean selection traces."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools import replay_public_select as replay


class TestPublicSelectReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = replay.load_tables(replay.LOGS)

    def test_exact_pair_selections(self):
        report = replay.compute()
        self.assertEqual(len(report["timings"]), 8)
        expected = {
            ("MovingMNIST", "convlstm"): ([1350, 1200], [2850, 3000], [2850, 2700]),
            ("MovingMNIST", "simvp_lite_v1"): ([1200, 1500], [1200, 2550], [1200, 2550]),
            ("KTH", "convlstm"): ([1350, 1200], [3000, 2550], [3000, 2550]),
            ("KTH", "simvp_lite_v1"): ([1350, 1500], [2850, 3000], [2850, 2850]),
        }
        flags = []
        for (ds, family), (mid, main, timed) in expected.items():
            pair = report["data"][ds]["models"][family]
            self.assertEqual(pair["1500"]["selected"]["best"], mid)
            self.assertEqual(pair["3000"]["selected"]["best"], main)
            self.assertEqual(pair["3000"]["selected"]["time_best"], timed)
            for cap, info in pair.items():
                for side in ("short", "long"):
                    if info[side]["budget_limited"]:
                        flags.append((ds, family, cap, side))
        self.assertEqual(flags, [("MovingMNIST", "simvp_lite_v1", "1500", "long"),
                                 ("KTH", "simvp_lite_v1", "3000", "long")])

    def test_repeat_seed_selections(self):
        logs = replay.ROOT / "results/public_select_2025"
        report = replay.compute(logs, seed=2025)
        expected = {
            ("MovingMNIST", "convlstm"): ([2700, 3000], [2700, 2700]),
            ("MovingMNIST", "simvp_lite_v1"): ([1500, 2400], [1500, 2400]),
            ("KTH", "convlstm"): ([2700, 3000], [2700, 2400]),
            ("KTH", "simvp_lite_v1"): ([3000, 3000], [3000, 2550]),
        }
        flags = set()
        for (ds, family), (best, timed) in expected.items():
            fit = report["data"][ds]["models"][family]
            self.assertEqual(fit["1500"]["selected"]["best"], [1500, 1500])
            self.assertEqual(fit["3000"]["selected"]["best"], best)
            self.assertEqual(fit["3000"]["selected"]["time_best"], timed)
            for cap, info in fit.items():
                for side in ("short", "long"):
                    if info[side]["budget_limited"]:
                        flags.add((ds, family, cap, side))
        self.assertEqual(flags, {("KTH", "convlstm", "1500", "short"),
                                 ("KTH", "simvp_lite_v1", "3000", "long")})

    def test_seed_2026_preserves_endpoint_reversals(self):
        logs = replay.ROOT / "results/public_select_2026"
        report = replay.compute(logs, seed=2026)
        expected = {
            ("MovingMNIST", "convlstm"): ([1350, 1350], [3000, 3000], [3000, 1950]),
            ("MovingMNIST", "simvp_lite_v1"): ([1200, 1500], [1200, 1950], [1200, 1950]),
            ("KTH", "convlstm"): ([1350, 1350], [2850, 2850], [2850, 2550]),
            ("KTH", "simvp_lite_v1"): ([1500, 1200], [2700, 3000], [2700, 2550]),
        }
        flags = set()
        for (ds, family), (mid, best, timed) in expected.items():
            fit = report["data"][ds]["models"][family]
            self.assertEqual(fit["1500"]["selected"]["best"], mid)
            self.assertEqual(fit["3000"]["selected"]["best"], best)
            self.assertEqual(fit["3000"]["selected"]["time_best"], timed)
            for cap, info in fit.items():
                for side in ("short", "long"):
                    if info[side]["budget_limited"]:
                        flags.add((ds, family, cap, side))
        self.assertEqual(flags, {("KTH", "convlstm", "3000", "long")})
        secondary = report["data"]["KTH"]["models"]["convlstm"]["1500"]["roles"]
        self.assertGreater(secondary["best"]["G"], 0)
        self.assertLess(secondary["latest"]["G"], 0)
        self.assertLess(secondary["time_latest"]["G"], 0)

    def test_wrong_seed_and_manifest_rejected(self):
        other = replay.ROOT / "results/public_select_2025"
        third = replay.ROOT / "results/public_select_2026"
        for source, seed in [(other, 2024), (replay.LOGS, 2025), (third, 2025), (other, 2026)]:
            with self.assertRaisesRegex(ValueError, "manifest digest"):
                replay.load_tables(source, seed=seed)
        for seed in (True, 2025.0, "2025", 0):
            with self.assertRaisesRegex(ValueError, "unknown training seed"):
                replay.load_tables(other, seed=seed)

    def test_same_units_and_copy_reference_across_seeds(self):
        left, first_units = replay.decode_errors(self.tables[0], self.tables[-1])
        for seed in (2025, 2026):
            with self.subTest(seed=seed):
                tables = replay.load_tables(replay.ROOT / f"results/public_select_{seed}", seed=seed)
                right, units = replay.decode_errors(tables[0], tables[-1])
                self.assertEqual(first_units, units)
                for case in replay.COPY:
                    np.testing.assert_array_equal(left[case, 0], right[case, 0])

    def test_anonymous_unit_mapping_is_necessary(self):
        cases, train, ready, table = self.tables
        segments, units = replay.decode_errors(cases, table)
        raw_best = min(replay.STEPS, key=lambda t: segments[3, t].mean())
        self.assertEqual(raw_best, 1950)
        chain, _, _ = replay.chain_data(3, train, ready, segments, units["MovingMNIST"])
        self.assertEqual(min(chain, key=lambda e: e["mse"])["step"], 2550)

    def test_reject_identity_and_time_errors(self):
        cases, train, ready, table = self.tables
        segments, units = replay.decode_errors(cases, table)
        broken = table.copy()
        broken[-1, 2] -= 1
        with self.assertRaisesRegex(ValueError, "clip order"):
            replay.decode_errors(cases, broken)
        broken[-1] = table[-1]
        broken[-1, 3] = (broken[-1, 3] + 1) % 4
        with self.assertRaisesRegex(ValueError, "identity drift"):
            replay.decode_errors(cases, broken)
        future = ready.copy()
        future[0, 4] = train[0, 5]
        with self.assertRaisesRegex(ValueError, "future record"):
            replay.chain_data(1, train, future, segments, units["MovingMNIST"])
        bad = train.copy()
        bad[0, 2] = -1
        with self.assertRaisesRegex(ValueError, "training trace"):
            replay.chain_data(1, bad, ready, segments, units["MovingMNIST"])

    def test_bad_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "bad.csv.gz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "digest"):
                replay.read_table(Path(folder), {"bad.csv.gz": {"sha256": "0" * 64}}, "bad", 1, "h1")

    def test_four_unit_effects(self):
        x = {str(k): float(k) for k in range(4)}
        y = {k: 1.0 for k in x}
        draws = np.arange(4).reshape(1, 4)
        out = replay.contrast(x, y, draws)
        self.assertEqual(out["G"], 0.5)
        self.assertEqual(out["positive_units"], 2)
        self.assertEqual(out["leave_one_out_G"], [1.0, 2 / 3, 1 / 3, 0.0])
        self.assertEqual(out["conditional_percentiles"], [0.5, 0.5])
        with self.assertRaisesRegex(ValueError, "unpaired"):
            replay.contrast(x, {"0": 1.0}, draws)
