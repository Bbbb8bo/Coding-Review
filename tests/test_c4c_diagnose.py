"""Hand examples for the C4c-D1 diagnostic helpers.

These tests use synthetic tensors and a tiny stand-in model only; they do not
read the C4c result ZIP, train a model, or use a real fixture sample.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from tools import c4c_diagnose as diag


class TinyGradientModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cell = torch.nn.Module()
        self.cell.conv = torch.nn.Conv2d(1, 1, 1)
        self.output_head = torch.nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            self.cell.conv.weight.fill_(1.0)
            self.cell.conv.bias.zero_()
            self.output_head.weight.fill_(1.0)
            self.output_head.bias.zero_()

    def forward(self, x):
        last = x[:, -1]
        hidden = self.cell.conv(last)
        prediction = torch.sigmoid(self.output_head(hidden))
        return prediction.unsqueeze(1).expand(-1, 10, -1, -1, -1)


class C4cDiagnoseTests(unittest.TestCase):
    def test_pilot_checks_require_both_gain_and_delta(self):
        results = {m: {"windows": {"T2": {"full": {"screening_delta": 0.001}}}, "G": 0.0}
                   for m in diag.MECHANISMS}
        expected = {m: {"G": 0.0, "delta": 0.001} for m in diag.MECHANISMS}
        diag._compare_pilot_checks(results, expected)
        for field in ("delta", "G"):
            for invalid in (None, float("nan"), 0.2):
                altered = dict(expected)
                altered["SYN-03"] = {**expected["SYN-03"], field: invalid}
                with self.assertRaises(diag.DiagnosisError):
                    diag._compare_pilot_checks(results, altered)

    def test_region_sums_reconstruct_full(self) -> None:
        error = np.arange(1 * 10 * 1 * 4 * 4, dtype=np.float64).reshape(1, 10, 1, 4, 4)
        mask = np.zeros_like(error, dtype=bool)
        mask[:, :, :, :, :2] = True
        arrays = diag.region_step_arrays(error, mask)
        np.testing.assert_array_equal(
            arrays["changed_sum"] + arrays["unchanged_sum"],
            arrays["full_sum"],
        )
        np.testing.assert_array_equal(
            arrays["changed_count"] + arrays["unchanged_count"],
            np.full_like(arrays["changed_count"], 16),
        )
        np.testing.assert_array_equal(arrays["full_sum"], error.sum(axis=(2, 3, 4)))

    def test_empty_changed_region_marks_missing_and_keeps_sample(self) -> None:
        error = np.ones((2, 10, 1, 4, 4), dtype=np.float64)
        mask = np.zeros_like(error, dtype=bool)
        meta = [
            {"sample_id": "a", "group_id": "g1", "member_index": 0, "member_weight": 1.0},
            {"sample_id": "b", "group_id": "g2", "member_index": 0, "member_weight": 1.0},
        ]
        rows = diag.sample_rows(error, mask, meta, mechanism="SYN-01", window="T2", state="final_best")
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["changed_empty"] for row in rows))
        self.assertTrue(all(row["changed_mse"] is None for row in rows))
        self.assertTrue(all(row["changed_count"] == 0 for row in rows))
        groups = {"g1": ["a"], "g2": ["b"]}
        aggregate = diag.group_equal({row["sample_id"]: row["changed_mse"] for row in rows}, groups)
        self.assertIsNone(aggregate["metric"])
        self.assertEqual(aggregate["missing_values"], 2)

    def test_static_occlusion_is_unchanged_region(self) -> None:
        last = np.zeros((1, 1, 4, 4), dtype=np.float32)
        target = np.zeros((1, 10, 1, 4, 4), dtype=np.float32)
        # A static occlusion band remains equal to the last frame; the moving
        # object changes only the bottom band.
        target[:, :, :, 2:4, :] = 0.5
        mask = diag.mask_from_target(target, last)
        self.assertFalse(mask[:, :, :, 0:2, :].any())
        self.assertTrue(mask[:, :, :, 2:4, :].all())
        error = diag.error_cube(target, np.zeros_like(target))
        arrays = diag.region_step_arrays(error, mask)
        self.assertGreater(arrays["changed_sum"].sum(), 0)
        self.assertGreater(arrays["unchanged_count"].sum(), 0)
        np.testing.assert_array_equal(
            arrays["changed_sum"] + arrays["unchanged_sum"],
            arrays["full_sum"],
        )

    def test_pair_equal_weighting_differs_from_sample_mean(self) -> None:
        values = {"a": 1.0, "b": 3.0, "c": 10.0}
        groups = {"g1": ["a", "b"], "g2": ["c"]}
        result = diag.group_equal(values, groups)
        self.assertAlmostEqual(result["metric"], 6.0)
        self.assertAlmostEqual(float(np.mean([1.0, 3.0, 10.0])), 14.0 / 3.0)
        self.assertEqual(result["group_count"], 2)
        self.assertEqual(result["sample_count"], 3)

    def test_mask_misalignment_is_rejected(self) -> None:
        error = np.ones((1, 10, 1, 4, 4), dtype=np.float64)
        mask = np.zeros((1, 9, 1, 4, 4), dtype=bool)
        with self.assertRaises(diag.DiagnosisError):
            diag.region_step_arrays(error, mask)
        with self.assertRaises(diag.DiagnosisError):
            diag.mask_from_target(np.zeros((1, 10, 1, 4, 4)), np.zeros((1, 1, 4, 3)))

    def test_chunked_gradient_equivalence(self) -> None:
        torch.manual_seed(7)
        frames_np = np.random.default_rng(7).random((10, 20, 1, 8, 8), dtype=np.float32)
        model = TinyGradientModel().eval()
        old_batch = diag.BATCH
        try:
            diag.BATCH = 3
            chunked = diag.compute_gradients(model, frames_np, 2, total_samples=10)
            diag.BATCH = 10
            full = diag.compute_gradients(model, frames_np, 2, total_samples=10)
        finally:
            diag.BATCH = old_batch
        self.assertTrue(chunked["sum_within_tolerance"])
        self.assertTrue(full["sum_within_tolerance"])
        for state in ("changed", "unchanged", "full"):
            self.assertTrue(math.isclose(chunked[f"{state}_norm"], full[f"{state}_norm"], rel_tol=1e-5, abs_tol=1e-6))
        self.assertLess(chunked["sum_vs_full_l2_abs_error"], diag.GRADIENT_TOLERANCE)

    def test_component_sum_and_zero_norm_cosine(self) -> None:
        self.assertIsNone(diag.gradient_geometry(torch.zeros(3), torch.zeros(3), torch.zeros(3))["cosine_changed_unchanged"])
        c = torch.tensor([1.0, 0.0, 0.0])
        u = torch.tensor([0.0, 1.0, 0.0])
        full = c + u
        geometry = diag.gradient_geometry(c, u, full)
        self.assertAlmostEqual(geometry["cosine_changed_unchanged"], 0.0)
        self.assertAlmostEqual(geometry["sum_vs_full_l2_abs_error"], 0.0)
        self.assertTrue(geometry["sum_within_tolerance"])

    def test_motion_and_pair_gap(self) -> None:
        frames = np.zeros((4, 3, 1, 2, 2), dtype=np.float64)
        frames[0, 1] = 1.0
        frames[2, 1] = 1.0
        expected_motion = float(((frames[:, 1:] - frames[:, :-1]) ** 2).mean())
        expected_pair = float(((frames[::2] - frames[1::2]) ** 2).mean())
        self.assertAlmostEqual(diag._motion(frames), expected_motion)
        self.assertAlmostEqual(diag._mean_pair_gap(frames), expected_pair)
        with self.assertRaises(diag.DiagnosisError):
            diag._mean_pair_gap(frames[:3])

    def test_saturation_region_counts(self) -> None:
        prediction = np.zeros((1, 10, 1, 2, 2), dtype=np.float32)
        prediction[:, :, :, 0, 0] = 0.005
        prediction[:, :, :, 0, 1] = 0.995
        prediction[:, :, :, 1, :] = 0.5
        mask = np.zeros(prediction.shape, dtype=bool)
        mask[:, :, :, 0, :] = True
        result = diag._saturation(prediction, mask)
        self.assertEqual(result["changed"]["pixel_count"], 20)
        self.assertEqual(result["unchanged"]["pixel_count"], 20)
        self.assertAlmostEqual(result["changed"]["p_lt_0_01"], 0.5)
        self.assertAlmostEqual(result["changed"]["p_gt_0_99"], 0.5)


if __name__ == "__main__":
    unittest.main()
