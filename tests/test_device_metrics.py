"""CPU unit tests for temporal_review.device_metrics."""

import unittest

import numpy as np
import torch

from temporal_review.device_metrics import frame_errors
from temporal_review.device_metrics import mse_mae, ssim


def _random_pair(
    batch: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a deterministic float32 CPU input pair in [0, 1]."""
    rng = np.random.default_rng(seed)
    pred = rng.random((batch, 10, 1, 64, 64)).astype(np.float32)
    target = rng.random((batch, 10, 1, 64, 64)).astype(np.float32)
    return torch.from_numpy(pred), torch.from_numpy(target)


def _numpy_reference(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute an independent direct 2D-window NumPy reference."""
    x = np.asarray(pred, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)

    diff = x - y
    mse = np.mean(diff * diff, axis=(2, 3, 4))
    mae = np.mean(np.abs(diff), axis=(2, 3, 4))

    offsets = np.arange(-5, 6, dtype=np.float64)
    weights_1d = np.exp(-(offsets * offsets) / (2.0 * 1.5 ** 2))
    weights_1d = weights_1d / np.sum(weights_1d)
    weights_2d = np.outer(weights_1d, weights_1d)

    x_image = x[:, :, 0]
    y_image = y[:, :, 0]
    features = np.stack(
        (
            x_image,
            y_image,
            x_image * x_image,
            y_image * y_image,
            x_image * y_image,
        ),
        axis=2,
    )
    filtered = np.zeros(features.shape[:3] + (54, 54), dtype=np.float64)
    for row in range(11):
        for col in range(11):
            filtered += weights_2d[row, col] * features[
                :, :, :, row : row + 54, col : col + 54
            ]

    mu_x = filtered[:, :, 0]
    mu_y = filtered[:, :, 1]
    mu_xx = filtered[:, :, 2]
    mu_yy = filtered[:, :, 3]
    mu_xy = filtered[:, :, 4]

    var_x = mu_xx - mu_x * mu_x
    var_y = mu_yy - mu_y * mu_y
    cov_xy = mu_xy - mu_x * mu_y

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    denominator = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    ssim_values = np.mean(numerator / denominator, axis=(-2, -1))

    return np.stack((mse, mae, ssim_values), axis=-1)


class DeviceMetricsTest(unittest.TestCase):
    def _assert_matches_reference(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> None:
        actual = frame_errors(pred, target)
        expected = _numpy_reference(
            pred.detach().numpy(), target.detach().numpy()
        )
        self.assertEqual(actual.shape, (pred.shape[0], 10, 3))
        self.assertEqual(actual.dtype, torch.float64)
        self.assertEqual(actual.device, pred.device)
        np.testing.assert_allclose(
            actual.detach().numpy(),
            expected,
            rtol=1e-9,
            atol=1e-10,
        )

    def test_matches_independent_numpy_formula(self) -> None:
        pred, target = _random_pair(2, seed=2024)
        self._assert_matches_reference(pred, target)

    def test_multiple_samples_and_frames(self) -> None:
        pred, target = _random_pair(8, seed=77)
        out = frame_errors(pred, target)
        expected = _numpy_reference(pred.numpy(), target.numpy())
        self.assertEqual(out.shape, (8, 10, 3))
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(out.device, pred.device)
        np.testing.assert_allclose(
            out.numpy(), expected, rtol=1e-9, atol=1e-10
        )
        self.assertGreater(np.unique(out.numpy()[..., 0]).size, 1)

    def test_constant_images(self) -> None:
        cases = ((0.0, 0.0), (0.25, 0.25), (0.2, 0.7), (0.0, 1.0))
        for pred_value, target_value in cases:
            with self.subTest(pred=pred_value, target=target_value):
                pred = torch.full(
                    (1, 10, 1, 64, 64), pred_value, dtype=torch.float32
                )
                target = torch.full(
                    (1, 10, 1, 64, 64), target_value, dtype=torch.float32
                )
                out = frame_errors(pred, target)

                pred_exact = float(pred[0, 0, 0, 0, 0])
                target_exact = float(target[0, 0, 0, 0, 0])
                c1 = 0.01 ** 2
                expected = np.empty((1, 10, 3), dtype=np.float64)
                expected[..., 0] = (pred_exact - target_exact) ** 2
                expected[..., 1] = abs(pred_exact - target_exact)
                expected[..., 2] = (
                    2.0 * pred_exact * target_exact + c1
                ) / (
                    pred_exact * pred_exact
                    + target_exact * target_exact
                    + c1
                )
                np.testing.assert_allclose(
                    out.numpy(), expected, rtol=1e-9, atol=1e-10
                )

    def test_local_boundary_and_valid_region(self) -> None:
        pred_np = np.full((1, 10, 1, 64, 64), 0.4, dtype=np.float32)
        target_np = np.full((1, 10, 1, 64, 64), 0.4, dtype=np.float32)
        edits = (
            (0, (slice(0, 8), slice(0, 8)), 0.0, 1.0),
            (1, (slice(56, 64), slice(56, 64)), 1.0, 0.0),
            (2, (slice(0, 4), slice(24, 40)), 0.0, 1.0),
            (3, (slice(60, 64), slice(24, 40)), 1.0, 0.0),
            (4, (slice(24, 40), slice(0, 4)), 0.0, 1.0),
            (5, (slice(24, 40), slice(60, 64)), 1.0, 0.0),
        )
        for frame, (rows, cols), pred_value, target_value in edits:
            pred_np[0, frame, 0, rows, cols] = pred_value
            target_np[0, frame, 0, rows, cols] = target_value

        pred = torch.from_numpy(pred_np)
        target = torch.from_numpy(target_np)
        self._assert_matches_reference(pred, target)

        out = frame_errors(pred, target)
        self.assertLess(float(out[0, 0, 2]), 0.999)
        self.assertLess(float(out[0, 1, 2]), 0.999)
        self.assertAlmostEqual(float(out[0, 9, 2]), 1.0, places=9)

    def test_non_contiguous_inputs(self) -> None:
        pred, target = _random_pair(2, seed=55)
        pred_transposed = pred.transpose(-1, -2)
        target_transposed = target.transpose(-1, -2)
        self.assertFalse(pred_transposed.is_contiguous())
        self.assertFalse(target_transposed.is_contiguous())
        self._assert_matches_reference(pred_transposed, target_transposed)

        base_pred, base_target = _random_pair(1, seed=56)
        backing = torch.zeros((1, 10, 1, 64, 128), dtype=torch.float32)
        backing[..., ::2] = base_pred
        pred_strided = backing[..., ::2]
        self.assertFalse(pred_strided.is_contiguous())
        self._assert_matches_reference(pred_strided, base_target)

    def test_invalid_inputs_raise_value_error(self) -> None:
        pred, target = _random_pair(1, seed=8)
        empty_batch = torch.zeros((0, 10, 1, 64, 64), dtype=torch.float32)
        large_batch = torch.zeros((9, 10, 1, 64, 64), dtype=torch.float32)
        wrong_spatial = torch.zeros((1, 10, 1, 64, 63), dtype=torch.float32)
        wrong_batch = torch.zeros((2, 10, 1, 64, 64), dtype=torch.float32)

        neg_pred = pred.clone()
        neg_pred[0, 0, 0, 0, 0] = -0.01
        high_pred = pred.clone()
        high_pred[0, 3, 0, 2, 7] = 1.01
        nan_pred = pred.clone()
        nan_pred[0, 0, 0, 0, 0] = float("nan")
        inf_target = target.clone()
        inf_target[0, 1, 0, 35, 0] = float("inf")
        neg_target = target.clone()
        neg_target[0, 2, 0, 0, 0] = -1e-6
        high_target = target.clone()
        high_target[0, 4, 0, 63, 63] = 1.0001

        cases = [
            ("pred is numpy array", pred.numpy(), target),
            ("target is not tensor", pred, None),
            ("pred is float64", pred.double(), target),
            ("target is float16", pred, target.half()),
            ("pred is int32", pred.to(torch.int32), target),
            ("shape mismatch", pred, wrong_batch),
            ("batch zero", empty_batch, empty_batch.clone()),
            ("batch nine", large_batch, large_batch.clone()),
            ("spatial mismatch", wrong_spatial, wrong_spatial.clone()),
            (
                "channel mismatch",
                torch.zeros((1, 10, 2, 64, 64), dtype=torch.float32),
                torch.zeros((1, 10, 2, 64, 64), dtype=torch.float32),
            ),
            (
                "temporal mismatch",
                torch.zeros((1, 9, 1, 64, 64), dtype=torch.float32),
                torch.zeros((1, 9, 1, 64, 64), dtype=torch.float32),
            ),
            (
                "rank mismatch",
                torch.zeros((1, 10, 64, 64), dtype=torch.float32),
                torch.zeros((1, 10, 64, 64), dtype=torch.float32),
            ),
            ("sparse layout", pred.to_sparse(), target),
            ("pred negative", neg_pred, target),
            ("pred above one", high_pred, target),
            ("pred nan", nan_pred, target),
            ("target inf", pred, inf_target),
            ("target negative", pred, neg_target),
            ("target above one", pred, high_target),
        ]

        for label, invalid_pred, invalid_target in cases:
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    frame_errors(invalid_pred, invalid_target)

        for metric_fn in (mse_mae, ssim):
            with self.subTest(function=metric_fn.__name__):
                with self.assertRaises(ValueError):
                    metric_fn(pred.double(), target)

    def test_outputs_and_inputs_unchanged_no_grad(self) -> None:
        pred_base, target_base = _random_pair(2, seed=31)
        pred = pred_base.transpose(-1, -2).detach().requires_grad_(True)
        target = target_base.transpose(-1, -2).detach().requires_grad_(True)
        self.assertFalse(pred.is_contiguous())

        pred_before = pred.detach().clone()
        target_before = target.detach().clone()
        pred_ptr = pred.data_ptr()
        target_ptr = target.data_ptr()
        pred_stride = pred.stride()
        target_stride = target.stride()
        grad_enabled = torch.is_grad_enabled()

        out = frame_errors(pred, target)

        self.assertEqual(torch.is_grad_enabled(), grad_enabled)
        self.assertEqual(out.shape, (2, 10, 3))
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(out.device, pred.device)
        self.assertFalse(out.requires_grad)
        self.assertIsNone(out.grad_fn)
        self.assertTrue(bool(torch.isfinite(out).all()))

        self.assertEqual(pred.shape, (2, 10, 1, 64, 64))
        self.assertEqual(target.shape, (2, 10, 1, 64, 64))
        self.assertEqual(pred.dtype, torch.float32)
        self.assertEqual(target.dtype, torch.float32)
        self.assertTrue(torch.equal(pred.detach(), pred_before))
        self.assertTrue(torch.equal(target.detach(), target_before))
        self.assertEqual(pred.data_ptr(), pred_ptr)
        self.assertEqual(target.data_ptr(), target_ptr)
        self.assertEqual(pred.stride(), pred_stride)
        self.assertEqual(target.stride(), target_stride)
        self.assertIsNone(pred.grad)
        self.assertIsNone(target.grad)

    def test_separate_metric_helpers(self) -> None:
        pred, target = _random_pair(1, seed=12)
        expected = _numpy_reference(pred.numpy(), target.numpy())

        mse_mae_out = mse_mae(pred, target)
        ssim_out = ssim(pred, target)
        frame_out = frame_errors(pred, target)

        self.assertEqual(mse_mae_out.shape, (1, 10, 2))
        self.assertEqual(ssim_out.shape, (1, 10))
        self.assertEqual(mse_mae_out.dtype, torch.float64)
        self.assertEqual(ssim_out.dtype, torch.float64)
        self.assertEqual(mse_mae_out.device, pred.device)
        self.assertEqual(ssim_out.device, pred.device)

        np.testing.assert_allclose(
            mse_mae_out.numpy(), expected[..., :2], rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(
            ssim_out.numpy(), expected[..., 2], rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(
            frame_out.numpy()[..., :2],
            mse_mae_out.numpy(),
            rtol=1e-9,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            frame_out.numpy()[..., 2],
            ssim_out.numpy(),
            rtol=1e-9,
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
