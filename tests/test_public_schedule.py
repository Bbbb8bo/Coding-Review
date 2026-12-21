"""Tests for the frozen public training schedule."""

import hashlib
import struct
import unittest

from temporal_review.public_schedule import training_order, validate_order

SIZES = {"MovingMNIST": 512, "KTH": 3415}
SEEDS = (2024, 2025, 2026)
TOTAL, BATCH = 24000, 8


def _independent_epoch(dataset, seed, epoch):
    count = SIZES[dataset]
    def key(i):
        payload = f"public-v2.1|{dataset}|{seed}|{epoch}|{i}".encode("utf-8")
        return (hashlib.sha256(payload).digest(), i)
    return sorted(range(count), key=key)


class PublicScheduleTest(unittest.TestCase):
    def test_complete_order_matches_locked_bytes(self):
        # 2024 reproduces the original input. The other schedules were
        # calculated independently before training, using the same format.
        expected = {
            "MovingMNIST": (
                "8c15d0a5b0a4695f1776e19aac20fff3625a681c3a1a0520baefd32494cdb325",
                "eefabd3b825138f97f9d9ffd71ae64e51811abaa96661adc6ec25f569d17aec2",
                "c6418d0cbcefae2261ef37be080016b58079d74b3b68d7e45eb4a459e933d9fc",
            ),
            "KTH": (
                "0398fc7f15f0223d6f07be0149621f0dec35c75a36fb3b317085533fd3a8d96e",
                "466aa1e25bf6a1fe14d7ed878062fb166e236e11f3cb3e6e0177554b886f65a0",
                "77b9cfef06bfcbeb3405da9a025e449c53e36887f7ea262a24ccc5da11549a47",
            ),
        }
        for dataset, hashes in expected.items():
            for seed, reference in zip(SEEDS, hashes, strict=True):
                with self.subTest(dataset=dataset, seed=seed):
                    payload = struct.pack("<24000H", *training_order(dataset, seed))
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), reference)

    def test_both_datasets_all_seeds(self):
        for dataset, count in SIZES.items():
            for seed in SEEDS:
                with self.subTest(dataset=dataset, seed=seed):
                    order = training_order(dataset, seed)
                    self.assertIs(type(order), list)
                    self.assertEqual(len(order), TOTAL)
                    self.assertTrue(all(type(x) is int and 0 <= x < count for x in order))
                    for start in range(0, TOTAL, BATCH):
                        self.assertEqual(len(set(order[start:start + BATCH])), BATCH)
                    snapshot = list(order)
                    self.assertIsNone(validate_order(dataset, seed, order))
                    self.assertEqual(order, snapshot)

    def test_first_epoch_matches_independent_sort(self):
        for dataset in SIZES:
            for seed in SEEDS:
                with self.subTest(dataset=dataset, seed=seed):
                    expected = _independent_epoch(dataset, seed, 0)
                    actual = training_order(dataset, seed)
                    self.assertEqual(actual[:SIZES[dataset]], expected)

    def test_cross_epoch_boundary(self):
        for dataset, count in SIZES.items():
            seed = 2025
            with self.subTest(dataset=dataset):
                limit = min(3 * count, TOTAL)
                expected, epoch = [], 0
                while len(expected) < limit:
                    expected.extend(_independent_epoch(dataset, seed, epoch))
                    epoch += 1
                order = training_order(dataset, seed)
                self.assertEqual(order[:limit], expected[:limit])

    def test_validate_rejects_duplicates_and_wrong_seed(self):
        order = training_order("KTH", 2024)
        with self.assertRaises(ValueError):
            validate_order("KTH", 2025, order)
        bad = list(order)
        bad[1] = bad[0]
        with self.assertRaises(ValueError):
            validate_order("KTH", 2024, bad)

    def test_training_rejects_bad_arguments(self):
        class Text(str):
            pass
        class Number(int):
            pass
        bad_datasets = ["movingmnist", "Kinetics", "", 512, None, b"KTH", Text("KTH")]
        for dataset in bad_datasets:
            with self.subTest(dataset=repr(dataset)), self.assertRaises(ValueError):
                training_order(dataset, 2024)
        bad_seeds = [2023, 2027, "2024", 2024.0, None, True, Number(2024)]
        for seed in bad_seeds:
            with self.subTest(seed=repr(seed)), self.assertRaises(ValueError):
                training_order("KTH", seed)

    def test_validate_rejects_container_elements_flip_and_length(self):
        class List(list):
            pass
        order = training_order("MovingMNIST", 2025)
        for bad in (tuple(order), List(order), order[:-1], order + [0], order[::-1]):
            with self.subTest(kind=type(bad).__name__), self.assertRaises(ValueError):
                validate_order("MovingMNIST", 2025, bad)
        for value in (-1, 512, True, 0.0, "0"):
            bad = list(order)
            bad[0] = value
            with self.assertRaises(ValueError):
                validate_order("MovingMNIST", 2025, bad)
        snapshot = list(order)
        validate_order("MovingMNIST", 2025, order)
        self.assertEqual(order, snapshot)
