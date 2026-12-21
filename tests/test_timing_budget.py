"""Unit tests for the D-SPEED 4090D timing budget projection."""

import copy
import math
import pathlib
import random
import sys
import unittest

try:
    from temporal_review.timing_budget import project
except ModuleNotFoundError:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from temporal_review.timing_budget import project

DATASETS = ("MovingMNIST", "KTH")
FAMILIES = ("convlstm", "simvp_lite_v1")
WINDOWS = (2, 10)
OUTPUT_KEYS = {
    "updates",
    "sweeps",
    "seconds_low",
    "seconds",
    "seconds_high",
    "cny_low",
    "cny",
    "cny_high",
}
_SENTINEL = object()


def make_rows(pattern="varied"):
    """Build the eight configurations in canonical Cartesian-product order."""
    rows = []
    index = 0
    for dataset in DATASETS:
        for family in FAMILIES:
            for window in WINDOWS:
                if pattern == "flat":
                    updates = (
                        [1.0] * 10
                        + [2.0] * 10
                        + [3.0] * 10
                        + [4.0] * 10
                        + [5.0] * 10
                    )
                    select_s = 2
                else:
                    base = 0.2 + 0.011 * index
                    updates = [
                        base + 0.0007 * (sample % 10) + 0.002 * (sample // 10)
                        for sample in range(50)
                    ]
                    select_s = 0.07 + 0.013 * index
                rows.append(
                    {
                        "dataset": dataset,
                        "family": family,
                        "window": window,
                        "update_s": updates,
                        "select_s": select_s,
                    }
                )
                index += 1
    return rows


def find_row(rows, dataset, family, window):
    for row in rows:
        if (
            row["dataset"] == dataset
            and row["family"] == family
            and row["window"] == window
        ):
            return row
    raise AssertionError("configuration not found")


def independent_budget(rows, steps, seeds, price):
    """Independent reference calculation from the stated specification."""
    sweeps_per_config = steps // 150 + 1
    low = 0.0
    mid = 0.0
    high = 0.0
    for row in rows:
        samples = row["update_s"]
        segment_means = [
            sum(samples[start : start + 10]) / 10.0
            for start in range(0, 50, 10)
        ]
        select_time = sweeps_per_config * row["select_s"]
        low += min(segment_means) * steps + select_time
        mid += (sum(samples) / 50.0) * steps + select_time
        high += max(segment_means) * steps + select_time

    seconds_low = low * seeds
    seconds = mid * seeds
    seconds_high = high * seeds
    price_per_second = price / 3600.0
    return {
        "updates": 8 * steps * seeds,
        "sweeps": 8 * sweeps_per_config * seeds,
        "seconds_low": seconds_low,
        "seconds": seconds,
        "seconds_high": seconds_high,
        "cny_low": seconds_low * price_per_second,
        "cny": seconds * price_per_second,
        "cny_high": seconds_high * price_per_second,
    }


class TimingBudgetProjectTests(unittest.TestCase):
    def test_hand_computed_both_step_tiers_and_seed_sizes(self):
        rows = make_rows(pattern="flat")
        cases = (
            (
                1500,
                1,
                12000,
                88,
                12176.0,
                36176.0,
                60176.0,
            ),
            (
                3000,
                3,
                72000,
                504,
                73008.0,
                217008.0,
                361008.0,
            ),
        )
        for steps, seeds, updates, sweeps, low, mid, high in cases:
            with self.subTest(steps=steps, seeds=seeds):
                result = project(rows, steps, seeds, 1.98)
                self.assertEqual(set(result), OUTPUT_KEYS)
                self.assertEqual(result["updates"], updates)
                self.assertEqual(result["sweeps"], sweeps)
                self.assertEqual(result["seconds_low"], low)
                self.assertEqual(result["seconds"], mid)
                self.assertEqual(result["seconds_high"], high)

                rate = 1.98 / 3600.0
                self.assertAlmostEqual(result["cny_low"], low * rate)
                self.assertAlmostEqual(result["cny"], mid * rate)
                self.assertAlmostEqual(result["cny_high"], high * rate)
                self.assertLess(result["seconds_low"], result["seconds"])
                self.assertLess(result["seconds"], result["seconds_high"])

    def test_step_zero_select_is_included_in_sweep_count(self):
        rows = make_rows(pattern="flat")
        for steps, expected_per_config in ((1500, 11), (3000, 21)):
            with self.subTest(steps=steps):
                for seeds in (1, 3):
                    result = project(rows, steps, seeds, 1.0)
                    self.assertEqual(
                        result["sweeps"], 8 * expected_per_config * seeds
                    )
                    # Baseline: flat rows have means 1,2,3,4,5 and select_s=2.
                    expected_low = (
                        8 * (1.0 * steps + expected_per_config * 2) * seeds
                    )
                    self.assertEqual(result["seconds_low"], expected_low)

    def test_contiguous_segment_means_control_the_range(self):
        rows = make_rows(pattern="flat")
        for row in rows:
            row["update_s"] = [10.0] * 50
            row["select_s"] = 1
        target = find_row(rows, "KTH", "simvp_lite_v1", 10)
        target["update_s"] = (
            [10.0] * 9
            + [0.1]
            + [5.0] * 40
        )
        result = project(rows, 1500, 1, 1.0)
        expected = independent_budget(rows, 1500, 1, 1.0)
        for key in ("seconds_low", "seconds", "seconds_high", "cny_low", "cny", "cny_high"):
            self.assertAlmostEqual(result[key], expected[key])
        self.assertEqual(result["updates"], 12000)
        self.assertEqual(result["sweeps"], 88)

        # The smallest individual sample is 0.1, but its segment mean is
        # 9.01.  The minimum segment mean is 5.0 from the other segments.
        target_means = [
            sum(target["update_s"][i : i + 10]) / 10.0 for i in range(0, 50, 10)
        ]
        self.assertAlmostEqual(min(target_means), 5.0)
        self.assertAlmostEqual(max(target_means), 9.01)
        self.assertLess(result["seconds_low"], result["seconds"])
        self.assertLess(result["seconds"], result["seconds_high"])
        # Recompute the target row's low contribution explicitly.
        total_low_without_target = sum(
            10.0 * 1500 + 11 * 1 for _ in range(7)
        )
        expected_target_low = 5.0 * 1500 + 11 * 1
        self.assertAlmostEqual(
            result["seconds_low"], total_low_without_target + expected_target_low
        )

    def test_heterogeneous_inputs_and_row_order_invariance(self):
        rows = make_rows(pattern="varied")
        for index, row in enumerate(rows):
            if index % 2 == 0:
                row["update_s"] = [
                    0.1 + 0.02 * index + 0.01 * (sample // 10)
                    for sample in range(50)
                ]
                row["select_s"] = index + 1
            else:
                row["update_s"] = [
                    0.05 * (index + 1) + 0.03 * ((sample + index) % 10)
                    for sample in range(50)
                ]
                row["select_s"] = 0.25 + 0.01 * index

        result = project(rows, 3000, 3, 1.5)
        expected = independent_budget(rows, 3000, 3, 1.5)
        self.assertEqual(result, expected)

        shuffled = copy.deepcopy(rows)
        random.Random(20240517).shuffle(shuffled)
        self.assertNotEqual(
            [row["dataset"] for row in shuffled],
            [row["dataset"] for row in rows],
        )
        self.assertEqual(project(shuffled, 3000, 3, 1.5), result)

        reversed_rows = list(reversed(copy.deepcopy(rows)))
        self.assertEqual(project(reversed_rows, 3000, 3, 1.5), result)

    def test_input_is_not_modified(self):
        rows = make_rows(pattern="varied")
        snapshot = copy.deepcopy(rows)
        update_list_ids = [id(row["update_s"]) for row in rows]
        result = project(rows, 1500, 3, 1.98)
        self.assertEqual(rows, snapshot)
        self.assertEqual([id(row["update_s"]) for row in rows], update_list_ids)
        self.assertEqual(set(result), OUTPUT_KEYS)

    def test_boundaries_and_flat_output_contract(self):
        rows = make_rows(pattern="varied")
        result = project(rows, 3000, 3, 1.98)
        self.assertEqual(len(result), 8)
        self.assertEqual(set(result), OUTPUT_KEYS)
        self.assertIs(type(result["updates"]), int)
        self.assertIs(type(result["sweeps"]), int)
        for key in (
            "seconds_low",
            "seconds",
            "seconds_high",
            "cny_low",
            "cny",
            "cny_high",
        ):
            self.assertIs(type(result[key]), float)
            self.assertTrue(math.isfinite(result[key]))
            self.assertGreater(result[key], 0.0)
        self.assertLessEqual(result["seconds_low"], result["seconds"])
        self.assertLessEqual(result["seconds"], result["seconds_high"])
        self.assertLessEqual(result["cny_low"], result["cny"])
        self.assertLessEqual(result["cny"], result["cny_high"])

        # Strictly integer numeric inputs are accepted.
        int_rows = make_rows(pattern="flat")
        for row in int_rows:
            row["update_s"] = (
                [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10 + [5] * 10
            )
            row["select_s"] = 1
        int_result = project(int_rows, 1500, 1, 1)
        self.assertEqual(int_result["seconds_low"], 8 * (1500 + 11))
        self.assertEqual(int_result["sweeps"], 88)
        self.assertEqual(int_result["updates"], 12000)
        self.assertTrue(math.isfinite(int_result["cny"]))

        # Very small positive values are not silently clamped to zero.
        tiny_rows = make_rows(pattern="varied")
        for row in tiny_rows:
            row["update_s"] = [1e-9] * 50
            row["select_s"] = 1e-9
        tiny_result = project(tiny_rows, 1500, 1, 0.01)
        self.assertGreater(tiny_result["seconds_low"], 0.0)
        self.assertTrue(math.isfinite(tiny_result["seconds_high"]))

    def test_shuffled_rows_keep_exact_same_values_for_all_tiers(self):
        rows = make_rows(pattern="varied")
        for steps, seeds, price in ((1500, 1, 0.5), (3000, 3, 1.98)):
            base = project(rows, steps, seeds, price)
            for seed in range(5):
                shuffled = copy.deepcopy(rows)
                random.Random(seed).shuffle(shuffled)
                self.assertEqual(project(shuffled, steps, seeds, price), base)


class TimingBudgetFailureTests(unittest.TestCase):
    def assert_rejected(self, *, rows=_SENTINEL, steps=1500, seeds=1, price=1.0):
        if rows is _SENTINEL:
            rows = make_rows()
        with self.assertRaises(ValueError):
            project(rows, steps, seeds, price)

    def test_rejects_invalid_rows_container_length_and_entry_types(self):
        rows = make_rows()
        for bad_rows in (None, tuple(rows), {}, "rows", 8, object()):
            self.assert_rejected(rows=bad_rows)
        self.assert_rejected(rows=[])
        self.assert_rejected(rows=rows[:-1])
        self.assert_rejected(rows=rows + [copy.deepcopy(rows[0])])

        for bad_entry in (None, [], "row", 1, tuple(rows[0].items())):
            damaged = copy.deepcopy(rows)
            damaged[0] = bad_entry
            self.assert_rejected(rows=damaged)

    def test_rejects_missing_extra_or_renamed_row_fields(self):
        rows = make_rows()
        for key in (
            "dataset",
            "family",
            "window",
            "update_s",
            "select_s",
        ):
            damaged = copy.deepcopy(rows)
            del damaged[0][key]
            self.assert_rejected(rows=damaged)

        for extra_key, extra_value in (
            ("extra", 1),
            ("select", 1.0),
            ("update", []),
            (0, "non-string key"),
        ):
            damaged = copy.deepcopy(rows)
            damaged[0][extra_key] = extra_value
            self.assert_rejected(rows=damaged)

        renamed = copy.deepcopy(rows)
        renamed[0]["select"] = renamed[0].pop("select_s")
        self.assert_rejected(rows=renamed)

    def test_rejects_invalid_dataset_family_and_window(self):
        rows = make_rows()
        for bad_dataset in ("movingmnist", "CIFAR", "", None, 1, True):
            damaged = copy.deepcopy(rows)
            damaged[0]["dataset"] = bad_dataset
            self.assert_rejected(rows=damaged)

        for bad_family in ("simvp", "ConvLSTM", "", None, 1, True):
            damaged = copy.deepcopy(rows)
            damaged[0]["family"] = bad_family
            self.assert_rejected(rows=damaged)

        for bad_window in (4, 0, 20, "2", 2.0, 10.0, True, False, None):
            damaged = copy.deepcopy(rows)
            damaged[0]["window"] = bad_window
            self.assert_rejected(rows=damaged)

    def test_rejects_duplicate_and_incomplete_cartesian_product(self):
        rows = make_rows()
        duplicate = copy.deepcopy(rows)
        duplicate[1] = copy.deepcopy(duplicate[0])
        self.assert_rejected(rows=duplicate)

        duplicate_last = copy.deepcopy(rows)
        duplicate_last[-1] = copy.deepcopy(duplicate_last[0])
        self.assert_rejected(rows=duplicate_last)

        # Every individual row is valid, but the set is not the full grid.
        incomplete = copy.deepcopy(rows)
        incomplete[-1]["dataset"] = "KTH"
        incomplete[-1]["family"] = "convlstm"
        incomplete[-1]["window"] = 10
        self.assert_rejected(rows=incomplete)

    def test_rejects_invalid_update_s_containers_and_lengths(self):
        rows = make_rows()
        for bad_container in (
            tuple([1.0] * 50),
            "1" * 50,
            None,
            {},
            [1.0] * 49,
            [1.0] * 51,
            [],
        ):
            damaged = copy.deepcopy(rows)
            damaged[0]["update_s"] = bad_container
            self.assert_rejected(rows=damaged)

    def test_rejects_invalid_update_s_entries(self):
        class IntSubclass(int):
            pass

        class FloatSubclass(float):
            pass

        rows = make_rows()
        bad_values = (
            True,
            False,
            0,
            0.0,
            -1,
            -0.25,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1",
            None,
            [1],
            {"x": 1},
            1 + 2j,
            10**400,
            IntSubclass(1),
            FloatSubclass(1.0),
        )
        for bad_value in bad_values:
            damaged = copy.deepcopy(rows)
            damaged[3]["update_s"][17] = bad_value
            self.assert_rejected(rows=damaged)

    def test_rejects_invalid_select_s_values(self):
        rows = make_rows()
        bad_values = (
            True,
            False,
            0,
            0.0,
            -1,
            -0.25,
            float("nan"),
            float("inf"),
            float("-inf"),
            "1",
            None,
            [1],
            {"x": 1},
            1 + 2j,
            10**400,
        )
        for bad_value in bad_values:
            damaged = copy.deepcopy(rows)
            damaged[5]["select_s"] = bad_value
            self.assert_rejected(rows=damaged)

    def test_rejects_invalid_steps(self):
        for bad_steps in (
            True,
            False,
            1500.0,
            3000.0,
            "1500",
            None,
            0,
            1499,
            3001,
            -1500,
            [1500],
        ):
            with self.subTest(steps=bad_steps):
                self.assert_rejected(steps=bad_steps)

    def test_rejects_invalid_seeds(self):
        for bad_seeds in (
            True,
            False,
            1.0,
            3.0,
            "1",
            None,
            0,
            2,
            4,
            -1,
            [1],
        ):
            with self.subTest(seeds=bad_seeds):
                self.assert_rejected(seeds=bad_seeds)

    def test_rejects_invalid_price(self):
        bad_prices = (
            True,
            False,
            0,
            0.0,
            -0.01,
            2,
            1.9800001,
            math.nextafter(1.98, math.inf),
            float("inf"),
            float("nan"),
            float("-inf"),
            "1.98",
            None,
            10**400,
            [1.98],
        )
        for bad_price in bad_prices:
            with self.subTest(price=bad_price):
                self.assert_rejected(price=bad_price)

    def test_rejects_overflowing_or_non_finite_outputs(self):
        rows = make_rows()
        overflow_updates = copy.deepcopy(rows)
        overflow_updates[0]["update_s"] = [1e308] * 50
        self.assert_rejected(rows=overflow_updates)

        huge_int_updates = copy.deepcopy(rows)
        huge_int_updates[0]["update_s"] = [10**308] * 50
        self.assert_rejected(rows=huge_int_updates)

        overflow_select = copy.deepcopy(rows)
        overflow_select[0]["select_s"] = 1e308
        self.assert_rejected(rows=overflow_select)

        huge_int_select = copy.deepcopy(rows)
        huge_int_select[0]["select_s"] = 10**308
        self.assert_rejected(rows=huge_int_select)

    def test_failed_calls_do_not_modify_inputs(self):
        rows = make_rows(pattern="varied")
        snapshot = copy.deepcopy(rows)
        failed_cases = (
            {"steps": 1500.0},
            {"seeds": 2},
            {"price": 1.9800001},
            {"price": True},
        )
        for kwargs in failed_cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    project(
                        rows,
                        kwargs.get("steps", 1500),
                        kwargs.get("seeds", 1),
                        kwargs.get("price", 1.0),
                    )
                self.assertEqual(rows, snapshot)

        damaged = copy.deepcopy(rows)
        damaged[0]["update_s"][0] = -1
        damaged_snapshot = copy.deepcopy(damaged)
        with self.assertRaises(ValueError):
            project(damaged, 1500, 1, 1.0)
        self.assertEqual(damaged, damaged_snapshot)


if __name__ == "__main__":
    unittest.main()
