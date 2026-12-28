from __future__ import annotations

import unittest
from pathlib import Path

from tools.analyze_g5_five_shuffle_stability import analyze


class FixedShuffleStabilityTest(unittest.TestCase):
    def test_audit_has_three_seeds_four_pairs_and_five_slots(self) -> None:
        root = Path(__file__).resolve().parents[1]
        rows = analyze(root)
        self.assertEqual(len(rows), 60)
        self.assertEqual({int(row["seed"]) for row in rows}, {2024, 2025, 2026})
        self.assertEqual({(row["dataset"], row["family"]) for row in rows}, {
            ("MovingMNIST", "convlstm"),
            ("MovingMNIST", "simvp_lite_v1"),
            ("KTH", "convlstm"),
            ("KTH", "simvp_lite_v1"),
        })
        for seed in (2024, 2025, 2026):
            for dataset, family in {
                ("MovingMNIST", "convlstm"),
                ("MovingMNIST", "simvp_lite_v1"),
                ("KTH", "convlstm"),
                ("KTH", "simvp_lite_v1"),
            }:
                slots = [row for row in rows if int(row["seed"]) == seed and
                         row["dataset"] == dataset and row["family"] == family]
                self.assertEqual([int(row["shuffle_slot"]) for row in slots], [1, 2, 3, 4, 5])
                self.assertTrue(all(int(row["choice"]) in (2, 10) for row in slots))


if __name__ == "__main__":
    unittest.main()
