"""Unit tests for discrete selection cost helpers."""

import unittest

from temporal_review.screen_cost import (
    break_even_batches,
    feasible_prefix,
    total_ns,
)


class BreakEvenBatchesTests(unittest.TestCase):
    def test_strict_savings_and_exact_tie(self):
        self.assertEqual(break_even_batches(12, 10, 4), 3)
        self.assertEqual(break_even_batches(11, 10, 4), 2)
        self.assertEqual(break_even_batches(6, 10, 4), 2)
        self.assertEqual(break_even_batches(5, 10, 4), 1)
        self.assertEqual(break_even_batches(0, 10, 4), 1)

    def test_no_per_batch_savings(self):
        self.assertIsNone(break_even_batches(0, 5, 5))
        self.assertIsNone(break_even_batches(100, 5, 7))
        self.assertIsNone(break_even_batches(0, 0, 0))
        self.assertIsNone(break_even_batches(10 ** 100, 3, 3))

    def test_large_integers(self):
        self.assertEqual(
            break_even_batches(10 ** 100, 5 * 10 ** 80, 4 * 10 ** 80),
            10 ** 20 + 1,
        )
        self.assertEqual(
            break_even_batches(10 ** 100 - 1, 5 * 10 ** 80, 4 * 10 ** 80),
            10 ** 20,
        )

    def test_invalid_arguments(self):
        bad_values = (True, False, -1, 1.0, "1", None, [1])
        for position in range(3):
            for value in bad_values:
                arguments = [1, 2, 1]
                arguments[position] = value
                with self.subTest(position=position, value=value):
                    with self.assertRaises(ValueError):
                        break_even_batches(*arguments)


class FeasiblePrefixTests(unittest.TestCase):
    def test_exact_hit_returns_latest_complete_step(self):
        checkpoints = [[150, 10], [300, 25], [450, 50]]
        self.assertEqual(feasible_prefix(9, checkpoints), None)
        self.assertEqual(feasible_prefix(10, checkpoints), 150)
        self.assertEqual(feasible_prefix(24, checkpoints), 150)
        self.assertEqual(feasible_prefix(25, checkpoints), 300)
        self.assertEqual(feasible_prefix(49, checkpoints), 300)
        self.assertEqual(feasible_prefix(50, checkpoints), 450)
        self.assertEqual(feasible_prefix(10 ** 50, checkpoints), 450)

    def test_unexecutable_prefix_returns_none(self):
        self.assertIsNone(feasible_prefix(0, [[150, 1]]))
        self.assertIsNone(feasible_prefix(99, [[150, 100], [300, 200]]))

    def test_tuple_checkpoints_are_accepted(self):
        checkpoints = ((150, 10), [300, 25])
        self.assertEqual(feasible_prefix(25, checkpoints), 300)

    def test_large_cumulative_times(self):
        checkpoints = [
            [150, 10 ** 150],
            [300, 2 * 10 ** 150],
            [450, 3 * 10 ** 150],
        ]
        self.assertEqual(feasible_prefix(2 * 10 ** 150 - 1, checkpoints), 150)
        self.assertEqual(feasible_prefix(2 * 10 ** 150, checkpoints), 300)
        self.assertEqual(feasible_prefix(3 * 10 ** 150, checkpoints), 450)

    def test_invalid_suffix_after_budget_is_still_rejected(self):
        invalid_suffixes = (
            [[150, 100], [999, 200]],
            [[150, 100], [300, 100]],
            [[150, 100], [300, 99]],
            [[150, 100], [300]],
            [[150, 100], [300, 200, 999]],
            [[150, 100], [300, 200.0]],
            [[150, 100], [300, True]],
            [[150, 100], [300, False]],
            [[150, 100], [300, -1]],
            [[150, 100], "bad"],
        )
        for checkpoints in invalid_suffixes:
            with self.subTest(checkpoints=checkpoints):
                with self.assertRaises(ValueError):
                    feasible_prefix(0, checkpoints)

    def test_step_limit_and_sequential_steps(self):
        checkpoints = [[150 * (index + 1), index + 1] for index in range(20)]
        self.assertEqual(feasible_prefix(20, checkpoints), 3000)

        too_many = checkpoints + [[3150, 21]]
        with self.assertRaises(ValueError):
            feasible_prefix(20, too_many)
        with self.assertRaises(ValueError):
            feasible_prefix(0, too_many)

        for checkpoints in (
            [[300, 10]],
            [[149, 10]],
            [[150, 10], [450, 20]],
            [[150, 10], [300, 10]],
            [[150, 10], [300, 9]],
        ):
            with self.subTest(checkpoints=checkpoints):
                with self.assertRaises(ValueError):
                    feasible_prefix(1000, checkpoints)

    def test_invalid_probe(self):
        checkpoints = [[150, 10]]
        for probe in (True, False, -1, 1.0, "10", None, [10]):
            with self.subTest(probe=probe):
                with self.assertRaises(ValueError):
                    feasible_prefix(probe, checkpoints)

    def test_invalid_checkpoint_containers_and_entries(self):
        for checkpoints in ([], (), "bad", 42, None, {}, set()):
            with self.subTest(checkpoints=checkpoints):
                with self.assertRaises(ValueError):
                    feasible_prefix(10, checkpoints)

        invalid_entries = (
            [[150]],
            [[150, 10, 20]],
            [("bad",)],
            [[150.0, 10]],
            [[150, 10.0]],
            [[True, 10]],
            [[150, True]],
            [[False, 10]],
            [[150, False]],
            [[150, 0]],
            [[150, -1]],
            [[None, 10]],
            [[150, None]],
            [[150, 10], None],
            [[150, 10], "bad"],
            [[150, 10], (300,)],
            [[150, 10], (300, 20, 30)],
        )
        for checkpoints in invalid_entries:
            with self.subTest(checkpoints=checkpoints):
                with self.assertRaises(ValueError):
                    feasible_prefix(1000, checkpoints)

    def test_inputs_are_not_mutated(self):
        checkpoints = [[150, 10], [300, 25], [450, 50]]
        snapshot = [[150, 10], [300, 25], [450, 50]]
        self.assertEqual(feasible_prefix(25, checkpoints), 300)
        self.assertEqual(checkpoints, snapshot)
        self.assertIsInstance(checkpoints, list)
        for entry in checkpoints:
            self.assertIsInstance(entry, list)

        tuple_checkpoints = ((150, 10), (300, 25))
        tuple_snapshot = ((150, 10), (300, 25))
        self.assertEqual(feasible_prefix(25, tuple_checkpoints), 300)
        self.assertEqual(tuple_checkpoints, tuple_snapshot)
        self.assertIsInstance(tuple_checkpoints, tuple)
        for entry in tuple_checkpoints:
            self.assertIsInstance(entry, tuple)

        invalid = [[150, 10], [300, 10]]
        invalid_snapshot = [[150, 10], [300, 10]]
        with self.assertRaises(ValueError):
            feasible_prefix(0, invalid)
        self.assertEqual(invalid, invalid_snapshot)


class TotalNsTests(unittest.TestCase):
    def test_components_and_inference_time_sum(self):
        self.assertEqual(total_ns(7, 11, 5, 3, 4), 35)
        self.assertEqual(total_ns(5, 0, 0, 2, 3), 11)
        self.assertEqual(total_ns(0, 0, 0, 0, 1), 0)

    def test_large_integers(self):
        self.assertEqual(
            total_ns(10 ** 100, 10 ** 90, 10 ** 80, 10 ** 70, 10 ** 30),
            10 ** 100 + 10 ** 90 + 10 ** 80 + 10 ** 100,
        )

    def test_invalid_nonnegative_arguments(self):
        bad_values = (True, False, -1, 1.0, "1", None, [1])
        for position in range(4):
            for value in bad_values:
                arguments = [1, 2, 3, 4, 1]
                arguments[position] = value
                with self.subTest(position=position, value=value):
                    with self.assertRaises(ValueError):
                        total_ns(*arguments)

    def test_invalid_batches(self):
        for batches in (0, -1, True, False, 1.0, "1", None, [1]):
            with self.subTest(batches=batches):
                with self.assertRaises(ValueError):
                    total_ns(1, 2, 3, 4, batches)


if __name__ == "__main__":
    unittest.main()
