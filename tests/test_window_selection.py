"""Tests for shared-deadline checkpoint selection."""

import copy
import unittest

from temporal_review.window_selection import choose_pair

STEPS = list(range(0, 3001, 150))


def chain(ready=None, mses=None):
    if ready is None:
        ready = list(range(1, 22))
    if mses is None:
        mses = [0.5] * 21
    return [
        {"step": step, "mse": mse, "ready_s": ready_s}
        for step, mse, ready_s in zip(STEPS, mses, ready)
    ]


class ChoosePairTests(unittest.TestCase):
    def test_both_budgets_ties_and_no_lookahead(self):
        short_mse = [0.5] * 21
        long_mse = [0.5] * 21
        short_mse[0], short_mse[4], short_mse[10], short_mse[15] = (
            0.8, 0.2, 0.3, 0.01,
        )
        long_mse[2] = long_mse[5] = 0.15
        long_mse[0], long_mse[10], long_mse[18] = 0.7, 0.25, 0.0
        short = chain([10 * (i + 1) for i in range(21)], short_mse)
        long = chain([i + 1 for i in range(21)], long_mse)
        before = copy.deepcopy((short, long))
        self.assertEqual(choose_pair(short, long, 1500), {
            "cutoff_s": 11, "best": [600, 300], "latest": [1500, 1500],
            "time_best": [0, 300], "time_latest": [0, 1500]})
        self.assertEqual(choose_pair(short, long, 3000), {
            "cutoff_s": 21, "best": [2250, 2700], "latest": [3000, 3000],
            "time_best": [150, 2700], "time_latest": [150, 3000]})
        self.assertEqual((short, long), before)

    def test_tie_earliest_and_unrounded_mse(self):
        short = chain(mses=[0.9] * 21)
        long = chain(mses=[0.9] * 21)
        short[1]["mse"] = short[2]["mse"] = 0.25
        long[3]["mse"] = 0.1 + 0.2
        long[4]["mse"] = 0.3
        result = choose_pair(short, long, 1500)
        self.assertEqual(result["best"], [150, 600])
        self.assertEqual(result["time_best"], [150, 600])
        self.assertEqual(result["time_latest"], [1500, 1500])

    def test_exact_boundaries(self):
        short_mse = [1.0] * 21
        long_mse = [1] * 21
        short_mse[10] = 0
        long_mse[0] = 0.0
        short = chain([0.5 + i for i in range(21)], short_mse)
        long = chain([1.25 + i for i in range(21)], long_mse)
        self.assertEqual(choose_pair(short, long, 1500), {
            "cutoff_s": 10.5, "best": [1500, 0], "latest": [1500, 1500],
            "time_best": [1500, 0], "time_latest": [1500, 1350]})

    def test_no_common_time_candidate(self):
        short = chain([i + 1 for i in range(21)])
        long = chain([20 + i for i in range(21)])
        self.assertEqual(choose_pair(short, long, 1500), {
            "cutoff_s": 11, "best": [0, 0], "latest": [1500, 1500],
            "time_best": None, "time_latest": None})

    def test_full_chain_rejected_beyond_cap(self):
        for index, field, value in ((20, "mse", 1.5), (15, "ready_s", 0)):
            bad = chain()
            bad[index][field] = value
            for side, args in (("short", (bad, chain())), ("long", (chain(), bad))):
                with self.subTest(field=field, side=side):
                    with self.assertRaises(ValueError):
                        choose_pair(*args, 1500)

    def test_invalid_shapes_and_rows(self):
        for bad in (tuple(chain()), chain()[:-1], chain() + [chain()[0]]):
            for args in ((bad, chain()), (chain(), bad)):
                with self.assertRaises(ValueError):
                    choose_pair(*args, 1500)
        missing = chain()
        del missing[0]["mse"]
        extra = chain()
        extra[0]["extra"] = 1
        nonrow = chain()
        nonrow[0] = ("step", 0, 0.5, 1)
        for bad in (missing, extra, nonrow):
            for args in ((bad, chain()), (chain(), bad)):
                with self.assertRaises(ValueError):
                    choose_pair(*args, 1500)

    def test_invalid_values(self):
        cases = [
            ("step", 0, False), ("step", 1, 150.0), ("step", 1, 151),
            ("mse", 0, True), ("mse", 0, "0.5"), ("mse", 0, float("nan")),
            ("mse", 0, float("inf")), ("mse", 0, -0.01), ("mse", 20, 1.01),
            ("mse", 0, 10**400), ("ready_s", 0, False), ("ready_s", 0, 0),
            ("ready_s", 0, -1.0), ("ready_s", 0, float("nan")),
            ("ready_s", 0, float("inf")), ("ready_s", 0, 10**400),
            ("ready_s", 1, 1), ("ready_s", 1, 0.5),
        ]
        for field, index, value in cases:
            with self.subTest(field=field, index=index, value=value):
                bad = chain()
                bad[index][field] = value
                with self.assertRaises(ValueError):
                    choose_pair(bad, chain(), 1500)

        class IntSubclass(int):
            pass

        class FloatSubclass(float):
            pass

        for field, value in (
            ("step", IntSubclass(0)),
            ("mse", IntSubclass(0)),
            ("ready_s", FloatSubclass(1.0)),
        ):
            with self.subTest(field=field, subclass=True):
                bad = chain()
                bad[0][field] = value
                with self.assertRaises(ValueError):
                    choose_pair(bad, chain(), 1500)
        for cap in (
            True, False, 0, 1500.0, 1501, 4500, "3000", 10**400, None,
            IntSubclass(1500),
        ):
            with self.subTest(cap=cap):
                with self.assertRaises(ValueError):
                    choose_pair(chain(), chain(), cap)


if __name__ == "__main__":
    unittest.main()
