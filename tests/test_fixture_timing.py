"""Integrity checks for replaying the fixed synthetic workload."""
import unittest

from tools.replay_fixture_timing import latency, paired, read


class TimingReplayTests(unittest.TestCase):
    def test_paired(self):
        out = paired(read("cpu"), read("gpu"))
        self.assertEqual((out["calls"], out["predictions"]), (540, 3888))
        self.assertAlmostEqual(out["gpu_forward_s"], 1.9832250550)
        self.assertAlmostEqual(out["combined_ratio"], 78.96289436)
        self.assertAlmostEqual(out["cpu_metrics_s"], 41.36290790)

    def test_control_times_are_excluded(self):
        cpu, gpu = read("cpu"), read("gpu")
        expected = paired(cpu, gpu)
        for row in cpu["calls"]:
            if row["condition"] in ("copy", "flow"):
                row.update(metrics_s=999, forward_s=999)
        self.assertEqual(expected, paired(cpu, gpu))

    def test_joint_duplicate_last_condition(self):
        cpu, gpu = read("cpu"), read("gpu")
        for run in (cpu, gpu):
            run["calls"][-1] = run["calls"][-2]
        with self.assertRaises(ValueError):
            paired(cpu, gpu)

    def test_invalid_timing_and_model(self):
        for bad in (float("inf"), float("nan"), -1, 0, True, "1"):
            gpu = read("gpu")
            gpu["calls"][0]["metrics"]["wall"] = bad
            with self.assertRaises(ValueError):
                paired(read("cpu"), gpu)
        gpu = read("gpu")
        gpu["calls"][0]["tag"] = gpu["calls"][1]["tag"]
        with self.assertRaises(ValueError):
            paired(read("cpu"), gpu)

    def test_latency(self):
        rows = read("benchmark")
        times = latency(rows)
        self.assertEqual(len(times), 8)
        self.assertAlmostEqual(times["simvp_lite_v1/T10/B1"], 0.9038485587)
        rows[0]["warm"][0]["wall"] = 1000
        self.assertEqual(times, latency(rows))
        rows[0]["measured"].pop()
        with self.assertRaises(ValueError):
            latency(rows)

    def test_duplicate_key(self):
        rows = read("benchmark")
        with self.assertRaises(ValueError):
            latency(rows[:-1] + [rows[0]])
