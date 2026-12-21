"""Tests for pure probe effect aggregation."""

import copy
import unittest

from temporal_review.probe_effects import unit_effects, summarize


def _row(clip, unit, short, long, shuffle, copied):
    return {"clip": clip, "unit": unit, "short": short, "long": long,
            "shuffle": shuffle, "copy": copied}


def _video(clip, unit, short, long, shuffle_value, copied):
    return _row(clip, unit, short, long, [shuffle_value] * 5, copied)


def _fixture():
    return [
        _video(3, "gamma", 0.25, 0.75, 0.25, 0.25),
        _row(0, "alpha", 0.25, 0.5, [0.0, 0.25, 0.25, 0.5, 0.25], 0.25),
        _video(2, "beta", 0.5, 0.25, 0.75, 0.5),
        _video(1, "alpha", 0.75, 0.5, 0.75, 0.75),
        _video(4, "delta", 0.75, 0.5, 0.25, 1.0),
    ]


class ProbeEffectsTests(unittest.TestCase):
    def test_unit_effects_means_formulas_and_order(self):
        rows = _fixture()
        snapshot = copy.deepcopy(rows)
        effects = unit_effects(rows)
        self.assertEqual(rows, snapshot)
        expected = {
            "alpha": {"E2": 0.5, "E10": 0.5, "Ep": 0.5, "copy": 0.5, "S": 0.0, "G": 0.0, "D": 0.0},
            "beta": {"E2": 0.5, "E10": 0.25, "Ep": 0.75, "copy": 0.5, "S": 0.5, "G": 0.25, "D": 0.25},
            "delta": {"E2": 0.75, "E10": 0.5, "Ep": 0.25, "copy": 1.0, "S": -0.25, "G": 0.25, "D": -0.5},
            "gamma": {"E2": 0.25, "E10": 0.75, "Ep": 0.25, "copy": 0.25, "S": -0.5, "G": -0.5, "D": 0.0},
        }
        self.assertEqual(effects, expected)
        self.assertEqual(list(effects), list(expected))
        self.assertEqual(list(effects["alpha"]), ["E2", "E10", "Ep", "copy", "S", "G", "D"])
        self.assertEqual(unit_effects(list(reversed(rows))), effects)

    def test_summarize_equal_units_and_strict_keys(self):
        rows = _fixture()
        snapshot = copy.deepcopy(rows)
        summary = summarize(rows)
        self.assertEqual(rows, snapshot)
        expected = {
            "E2": 0.5, "E10": 0.5, "Ep": 0.4375, "copy": 0.5625,
            "S": -0.0625, "G": 0.0, "D": -0.0625, "delta": 0.05 * 0.5625,
            "window": 2, "units": 4,
        }
        self.assertEqual(summary, expected)
        self.assertEqual(list(summary), list(expected))
        self.assertEqual(summarize(list(reversed(rows))), summary)
        self.assertEqual(summarize(rows, 0.10)["delta"], 0.10 * 0.5625)

    def test_strict_threshold_and_inclusive_error_bounds(self):
        equal = [_row(0, "u", 0.25, 0.0, [0.25, 0.0, 0.0, 0.0, 0.0], 1.0)]
        summary = summarize(equal, 0.05)
        self.assertEqual((summary["S"], summary["delta"], summary["window"]), (0.05, 0.05, 2))
        above = [_row(0, "u", 0.25, 0.0, [0.5, 0.0, 0.0, 0.0, 0.0], 1.0)]
        self.assertEqual(summarize(above, 0.05)["window"], 10)
        self.assertEqual(summarize(equal, 0.10)["window"], 2)
        for fraction in (0.02, 0.05, 0.10):
            self.assertEqual(summarize(above, fraction)["delta"], fraction * 1.0)
        bounds = [_row(0, "u", 0, 1.0, [0, 1.0, 0.0, 1, -0.0], 1)]
        result = unit_effects(bounds)["u"]
        self.assertEqual((result["E2"], result["E10"], result["Ep"], result["copy"]),
                         (0.0, 1.0, 0.4, 1.0))

    def test_duplicate_values_and_zero_change_rows_are_kept(self):
        rows = [
            _video(0, "u", 0.25, 0.25, 0.25, 0.25),
            _video(1, "u", 0.25, 0.25, 0.25, 0.25),
            _video(2, "u", 0.75, 0.75, 0.75, 0.75),
            _video(3, "z", 0.5, 0.5, 0.5, 0.5),
        ]
        result = unit_effects(rows)
        self.assertEqual(result["u"]["E2"], (0.25 + 0.25 + 0.75) / 3)
        self.assertEqual(result["u"]["S"], 0.0)
        self.assertEqual(result["z"], {"E2": 0.5, "E10": 0.5, "Ep": 0.5, "copy": 0.5,
                                       "S": 0.0, "G": 0.0, "D": 0.0})

    def test_invalid_shapes_fields_duplicates_and_missing_keys(self):
        base = _video(0, "u", 0.25, 0.5, 0.25, 0.25)
        missing = dict(base)
        missing.pop("copy")
        cases = [[], (), None, [None], [{}], [{**base, "extra": 1}], [missing]]
        for clip, unit in ((-1, "u"), (True, "u"), (0.0, "u"), (0, " u"),
                           (0, "u "), (0, ""), (0, "   "), (0, 7)):
            cases.append([_video(clip, unit, 0.25, 0.5, 0.25, 0.25)])
        cases.append([base, _video(0, "v", 0.25, 0.5, 0.25, 0.25)])
        for rows in cases:
            with self.subTest(rows=rows):
                with self.assertRaises(ValueError):
                    unit_effects(rows)

    def test_invalid_error_and_shuffle_values(self):
        bad_values = [True, False, -0.01, 1.01, 2, 10**400, float("nan"),
                      float("inf"), float("-inf"), "0.5", None, 1 + 0j]
        for value in bad_values:
            for field in ("short", "long", "copy"):
                row = _video(0, "u", 0.25, 0.5, 0.25, 0.25)
                row[field] = value
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        unit_effects([row])
            row = _row(0, "u", 0.25, 0.5, [value, 0.25, 0.25, 0.25, 0.25], 0.25)
            with self.subTest(shuffle=value):
                with self.assertRaises(ValueError):
                    unit_effects([row])
        for shuffle in (tuple([0.25] * 5), [0.25] * 4, [0.25] * 6, None, "0.25" * 5):
            with self.subTest(shuffle=shuffle):
                with self.assertRaises(ValueError):
                    unit_effects([_row(0, "u", 0.25, 0.5, shuffle, 0.25)])

    def test_invalid_fraction_and_strict_builtin_types(self):
        rows = [_video(0, "u", 0.25, 0.5, 0.25, 0.25)]
        for fraction in (0.01, 0.2, 0.05000000000000001, 1, 0, True, None, "0.05"):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    summarize(rows, fraction)
        with self.assertRaises(ValueError):
            summarize([], 0.05)
        class FloatSubclass(float):
            pass
        class IntSubclass(int):
            pass
        with self.assertRaises(ValueError):
            summarize(rows, FloatSubclass(0.05))
        for field, value in (("short", FloatSubclass(0.25)), ("clip", IntSubclass(0))):
            row = dict(rows[0])
            row[field] = value
            with self.assertRaises(ValueError):
                unit_effects([row])


if __name__ == "__main__":
    unittest.main()
