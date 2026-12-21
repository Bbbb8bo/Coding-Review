import unittest

from tools.probe_sensitivity import report, sensitivity


class SensitivityTest(unittest.TestCase):
    def sample(self):
        return {"copy": 0.5, "S": 0.025,
                "relative": {"S": {"interval": [0.01, 0.12]},
                             "G": {"interval": [-0.10, -0.05]}, "D": None}}

    def test_cost_and_tie(self):
        self.assertEqual(sensitivity(self.sample())["window_by_cost_percent"], [10]*5 + [2]*6)
        x = dict(self.sample(), S=0.0)
        self.assertEqual(sensitivity(x)["window_by_cost_percent"], [2]*11)

    def test_band_and_missing_ratio(self):
        bands = sensitivity(self.sample())["relative_band_by_percent"]
        self.assertEqual(bands["G"], ["negative"]*5 + ["uncertain"]*5 + ["inside"]*11)
        self.assertEqual(bands["S"], ["positive"] + ["uncertain"]*11 + ["inside"]*9)
        self.assertIsNone(bands["D"])

    def test_no_clean_gain_in_choice(self):
        m = self.sample()
        once = sensitivity(m)["window_by_cost_percent"]
        m["relative"]["G"] = {"interval": [0.15, 0.20]}
        self.assertEqual(sensitivity(m)["window_by_cost_percent"], once)
        m["copy"] = float("nan")
        with self.assertRaises(ValueError):
            sensitivity(m)

    def test_registered_choices(self):
        row = {"conditions": {"shuffle": self.sample()}, "choices": {"0.02": 10, "0.05": 2, "0.1": 2}}
        self.assertIn("test", report({"test": row}))
        row["choices"]["0.05"] = 10
        with self.assertRaises(ValueError):
            report({"test": row})
