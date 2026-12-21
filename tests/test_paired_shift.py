import copy
import unittest

from temporal_review.paired_shift import paired_shift


REF = {0: (0.25, 0.5, 0.75), 1: (0.5, 0.25, 0.25)}
CAND = {0: (0.25, 0.25, 0.75), 1: (0.25, 0.5, 0.25)}
DRAWS = [[0, 0], [1, 1], [0, 1]]
EXPECTED = {
    "S": (0.0, -0.2375, 0.2375),
    "G": (-0.125, -0.48125, 0.23125),
    "D": (0.125, 0.00625, 0.24375),
}


def check(case, got, expected):
    for key, values in expected.items():
        part = got[key]
        case.assertEqual(set(part), {"change", "interval"})
        case.assertAlmostEqual(part["change"], values[0])
        case.assertAlmostEqual(part["interval"][0], values[1])
        case.assertAlmostEqual(part["interval"][1], values[2])


class PairedShiftTest(unittest.TestCase):
    def test_direction_sign_and_quantiles(self):
        got = paired_shift(REF, CAND, DRAWS)
        self.assertEqual(set(got), {"S", "G", "D"})
        for part in got.values():
            self.assertEqual(set(part), {"change", "interval"})
            self.assertIs(type(part["change"]), float)
            self.assertEqual(len(part["interval"]), 2)
            self.assertTrue(all(type(x) is float for x in part["interval"]))
        check(self, got, EXPECTED)

    def test_shared_error_cancels(self):
        ref = {0: (0.5, 0.75, 1.0), 1: (0.625, 0.375, 0.375)}
        cand = {0: (0.5, 0.5, 1.0), 1: (0.375, 0.625, 0.375)}
        check(self, paired_shift(ref, cand, DRAWS), EXPECTED)

    def test_single_draw(self):
        check(self, paired_shift(REF, CAND, [[1, 1]]), {
            "S": (0.0, -0.25, -0.25),
            "G": (-0.125, -0.5, -0.5),
            "D": (0.125, 0.25, 0.25),
        })

    def test_tied_draw_means(self):
        ref = {0: (0.0, 0.0, 0.0), 1: (0.0, 0.0, 0.0)}
        cand = {0: (0.25, 0.0, 0.5), 1: (0.25, 0.0, 0.5)}
        check(self, paired_shift(ref, cand, [[0, 0], [1, 1], [1, 0]]), {
            "S": (0.5, 0.5, 0.5),
            "G": (0.25, 0.25, 0.25),
            "D": (0.25, 0.25, 0.25),
        })

    def test_dict_order_and_invariance(self):
        ref = {1: REF[1], 0: REF[0]}
        cand = {0: CAND[0], 1: CAND[1]}
        draws = [[1, 1], [0, 0], [0, 1]]
        before = copy.deepcopy((ref, cand, draws))
        check(self, paired_shift(ref, cand, draws), EXPECTED)
        self.assertEqual(list(ref), [1, 0])
        self.assertEqual((ref, cand, draws), before)
        cand_rev = {1: CAND[1], 0: CAND[0]}
        check(self, paired_shift(REF, cand_rev, draws), EXPECTED)
        self.assertEqual(list(cand_rev), [1, 0])

    def test_invalid_inputs(self):
        sub_dict = type("SubDict", (dict,), {})
        sub_tuple = type("SubTuple", (tuple,), {})
        sub_list = type("SubList", (list,), {})
        sub_int = type("SubInt", (int,), {})
        cases = [
            ([], CAND, DRAWS),
            (REF, None, DRAWS),
            ({0: REF[0]}, {0: CAND[0]}, [[0]]),
            ({0: REF[0], 2: REF[1]}, CAND, DRAWS),
            ({0: REF[0], 1: REF[1], 2: REF[0]}, CAND, DRAWS),
            ({True: REF[1], 0: REF[0]}, CAND, DRAWS),
            ({0: REF[0], 1: (0.25, 0.5)}, CAND, DRAWS),
            ({0: REF[0], 1: [0.25, 0.5, 0.75]}, CAND, DRAWS),
            ({0: REF[0], 1: (0.25, 0.5, True)}, CAND, DRAWS),
            ({0: REF[0], 1: (0.25, float("nan"), 0.75)}, CAND, DRAWS),
            ({0: REF[0], 1: (0.25, 0.5, 1.25)}, CAND, DRAWS),
            ({0: REF[0], 1: (0.25, 0.5, "0.75")}, CAND, DRAWS),
            (REF, CAND, ()),
            (REF, CAND, []),
            (REF, CAND, [[0, 0], (1, 1)]),
            (REF, CAND, [[0, 0], [1]]),
            (REF, CAND, [[0, 0], [1, 2]]),
            (REF, CAND, [[0, 0], [True, 1]]),
            (sub_dict(REF), CAND, DRAWS),
            ({0: REF[0], 1: sub_tuple(REF[1])}, CAND, DRAWS),
            (REF, sub_dict(CAND), DRAWS),
            (REF, CAND, sub_list(DRAWS)),
            (REF, CAND, [[0, 0], sub_list([1, 1])]),
            (REF, CAND, [[0, 0], [sub_int(1), 1]]),
            ({0: REF[0], 1: (sub_int(0), 0.5, 0.75)}, CAND, DRAWS),
        ]
        for args in cases:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    paired_shift(*args)


if __name__ == "__main__":
    unittest.main()
