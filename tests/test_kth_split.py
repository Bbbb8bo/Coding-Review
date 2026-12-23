import unittest
from tools.replay_kth_split import compare


class CheckReselection(unittest.TestCase):
    def setUp(self):
        self.short = {0: [.1]*4, 1: [.3, .08, .08, .08]}
        self.long = {0: [.05]*4, 1: [.07]*4}
        self.c = [.4, .4, .4, .4]
        self.probe = [dict(E2=.1, E10=.05, Ep=.05+s, S=s, copy=.4)
                      for s in (.01, .04, .04, .04)]

    def run_case(self):
        return compare(self.short, self.long, self.c, self.probe, [0, 0])

    def test_excluded_unit_has_no_role_in_checkpoint_choice(self):
        r = self.run_case()[0]
        self.assertEqual((r["step2_three"], r["step10_three"]), (1, 0))
        self.assertAlmostEqual(r["three_G_pct_C"], 7.5)
        self.assertAlmostEqual(r["fourth_G_pct_C"], 62.5)
        self.assertEqual((r["three_shuffle"], r["fourth_shuffle"]), (10, 2))
        self.assertEqual(len(self.run_case()), 4)

    def test_new_long_needs_new_measurements(self):
        self.long[1] = [.3, .02, .02, .02]
        with self.assertRaisesRegex(ValueError, "changed long"):
            self.run_case()

    def test_ties_use_earliest_checkpoint_and_short_window(self):
        self.short[1] = self.short[0][:]
        self.probe[0].update(S=.05*.4, Ep=.05+.05*.4)
        r = self.run_case()[0]
        self.assertEqual(r["step2_three"], 0)
        self.assertEqual(r["fourth_shuffle"], 2)

    def test_binding_and_nonfinite_values(self):
        self.probe[2]["E10"] = .1
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.run_case()
        self.short[1][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.run_case()

    def test_negative_threshold_scale_or_missing_subject(self):
        self.c[0] = 0
        with self.assertRaisesRegex(ValueError, "scale"):
            self.run_case()
        self.c.pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.run_case()
