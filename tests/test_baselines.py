"""C1 baseline contract tests on SYN-01/SYN-02 engineering fixtures.

No formal test split, pilot_check split, A4 run record, target pass, model
training, or generator change is involved. The target array is read only by
the independent scoring function.
"""

from __future__ import annotations

import math
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy" or __name__ != "test_baselines":
        raise
    raise unittest.SkipTest("C1 requires requirements-baselines.txt") from exc

from temporal_review.baselines import (
    BaselineError,
    DEFAULT_FLOW_CONFIG,
    LINEAR_REFERENCE_INFO,
    estimate_horn_schunck_flow,
    predict_last_frame_copy,
    predict_linear_syn01_reference,
    predict_two_frame_horn_schunck,
    score_predictions,
    warp_frame_bilinear,
)
from temporal_review.rendering import Appearance
from temporal_review.synthetic import generate_fixed_group, iter_groups


def sample_arrays(sample, context_length: int) -> tuple[np.ndarray, np.ndarray]:
    frames = np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64)
    if context_length == 10:
        history = frames[:10]
    elif context_length == 2:
        history = frames[8:10]
    else:  # pragma: no cover - test helper only
        raise AssertionError("context_length must be 2 or 10")
    return history[None].copy(), frames[10:20][None].copy()


def fixed_syn01():
    return generate_fixed_group("SYN-01").members[0]


def fixed_syn02_pair():
    group = generate_fixed_group("SYN-02")
    return group.members[0], group.members[1]


def first_dev_syn01():
    return next(iter_groups("SYN-01", "dev", limit=1)).members[0]


class CopyAndLinearTests(unittest.TestCase):
    def test_last_frame_copy_is_pixel_exact_and_metrics_recompute(self) -> None:
        sample = fixed_syn01()
        history, target = sample_arrays(sample, 10)
        prediction = predict_last_frame_copy(history)
        self.assertEqual(prediction.shape, (1, 10, 1, 64, 64))
        self.assertEqual(prediction.dtype, np.float32)
        for step in range(10):
            self.assertTrue(np.array_equal(prediction[:, step], history[:, -1]))
            self.assertTrue(np.all(np.isfinite(prediction[:, step])))
            self.assertGreaterEqual(float(prediction[:, step].min()), 0.0)
            self.assertLessEqual(float(prediction[:, step].max()), 1.0)
        scores = score_predictions(prediction, target)
        self.assertEqual(scores.mse.shape, (1, 10))
        self.assertEqual(scores.mae.shape, (1, 10))
        for step in range(10):
            prediction_double = prediction[0, step].astype(np.float64).reshape(-1)
            target_double = target[0, step].astype(np.float64).reshape(-1)
            squared = [float(value) * float(value) for value in (prediction_double - target_double)]
            absolute = [abs(float(value)) for value in (prediction_double - target_double)]
            manual_mse = math.fsum(squared) / float(64 * 64)
            manual_mae = math.fsum(absolute) / float(64 * 64)
            self.assertAlmostEqual(float(scores.mse[0, step]), manual_mse, places=15)
            self.assertAlmostEqual(float(scores.mae[0, step]), manual_mae, places=15)

    def test_linear_reference_restores_fixed_and_dev_syn01_pixelwise(self) -> None:
        fixtures = [fixed_syn01(), first_dev_syn01()]
        for sample in fixtures:
            history, target = sample_arrays(sample, 10)
            prediction, diagnostics = predict_linear_syn01_reference(
                history,
                sample.appearance,
                return_diagnostics=True,
            )
            self.assertEqual(prediction.shape, (1, 10, 1, 64, 64))
            self.assertEqual(prediction.dtype, np.float32)
            self.assertTrue(np.array_equal(prediction, target))
            self.assertEqual(len(diagnostics), 1)
            record = diagnostics[0]
            self.assertEqual(record["method_class"], "analytic_reference")
            self.assertTrue(record["uses_extra_info"])
            self.assertEqual(record["appearance"], sample.appearance.as_dict())
            self.assertEqual(record["future_usage"], "none")
            self.assertEqual(
                record["recovered_velocity_pixels_per_frame"],
                sample.history_positions[-1] - sample.history_positions[-2],
            )
            self.assertFalse(LINEAR_REFERENCE_INFO["ranking"].lower().startswith("included"))

    def test_linear_reference_uses_only_final_two_history_frames(self) -> None:
        sample = fixed_syn01()
        history, _target = sample_arrays(sample, 10)
        changed = history.copy()
        changed[:, :8] = 0.0
        prediction = predict_linear_syn01_reference(history, sample.appearance)
        self.assertTrue(
            np.array_equal(
                prediction,
                predict_linear_syn01_reference(changed, sample.appearance),
            )
        )


class WindowBatchAndScoreTests(unittest.TestCase):
    def test_two_frame_methods_ignore_first_eight_frames_and_window_length(self) -> None:
        sample = fixed_syn01()
        long_history, _target = sample_arrays(sample, 10)
        short_history, _short_target = sample_arrays(sample, 2)
        changed = long_history.copy()
        changed[:, :8] = 0.0
        for method in (
            predict_last_frame_copy,
            predict_two_frame_horn_schunck,
        ):
            long_prediction = method(long_history)
            self.assertTrue(np.array_equal(long_prediction, method(short_history)))
            self.assertTrue(np.array_equal(long_prediction, method(changed)))

    def test_target_labels_do_not_change_predictions(self) -> None:
        sample = fixed_syn01()
        history, target = sample_arrays(sample, 10)
        prediction = predict_two_frame_horn_schunck(history)
        before = prediction.copy()
        score_predictions(prediction, target)
        score_predictions(prediction, np.zeros_like(target))
        self.assertTrue(np.array_equal(prediction, before))

    def test_syn02_fixed_pair_has_identical_last_two_frames_and_passive_predictions(self) -> None:
        first, second = fixed_syn02_pair()
        first_history, first_target = sample_arrays(first, 10)
        second_history, second_target = sample_arrays(second, 10)
        self.assertTrue(np.array_equal(first_history[:, -2:], second_history[:, -2:]))
        self.assertFalse(np.array_equal(first_target, second_target))
        copy_first = predict_last_frame_copy(first_history)
        copy_second = predict_last_frame_copy(second_history)
        self.assertTrue(np.array_equal(copy_first, copy_second))
        flow_first = predict_two_frame_horn_schunck(first_history)
        flow_second = predict_two_frame_horn_schunck(second_history)
        self.assertTrue(np.array_equal(flow_first, flow_second))

    def test_batch_tail_row_order_and_input_immutability(self) -> None:
        samples = [
            fixed_syn01(),
            first_dev_syn01(),
            fixed_syn02_pair()[0],
        ]
        histories = [sample_arrays(sample, 10)[0] for sample in samples]
        batch = np.concatenate(histories, axis=0)
        batch_before = batch.copy()
        for method in (
            predict_last_frame_copy,
            predict_two_frame_horn_schunck,
        ):
            full = method(batch)
            first_two = method(batch[:2])
            tail = method(batch[2:])
            self.assertTrue(np.array_equal(full[:2], first_two))
            self.assertTrue(np.array_equal(full[2:], tail))
            reversed_batch = method(batch[::-1].copy())
            self.assertTrue(np.array_equal(reversed_batch, full[::-1]))
        self.assertTrue(np.array_equal(batch, batch_before))
        linear_input = np.concatenate([sample_arrays(samples[0], 10)[0], sample_arrays(samples[1], 10)[0]], axis=0)
        appearances = [samples[0].appearance, samples[1].appearance]
        linear = predict_linear_syn01_reference(linear_input, appearances)
        first_linear = predict_linear_syn01_reference(linear_input[:1], appearances[:1])
        second_linear = predict_linear_syn01_reference(linear_input[1:], appearances[1:])
        self.assertTrue(np.array_equal(linear, np.concatenate([first_linear, second_linear], axis=0)))
        self.assertTrue(np.array_equal(linear_input, np.concatenate([sample_arrays(samples[0], 10)[0], sample_arrays(samples[1], 10)[0]], axis=0)))

    def test_score_contract_and_target_shape(self) -> None:
        first = fixed_syn01()
        second = first_dev_syn01()
        x0, y0 = sample_arrays(first, 10)
        x1, y1 = sample_arrays(second, 10)
        history = np.concatenate([x0, x1], axis=0)
        target = np.concatenate([y0, y1], axis=0)
        prediction = predict_last_frame_copy(history)
        scores = score_predictions(prediction, target)
        self.assertEqual(scores.mse.shape, (2, 10))
        self.assertEqual(scores.mae.shape, (2, 10))
        self.assertTrue(np.all(scores.mse >= 0.0))
        self.assertTrue(np.all(scores.mae >= 0.0))
        self.assertTrue(np.all(np.isfinite(scores.mse)))
        with self.assertRaises(BaselineError) as context:
            score_predictions(prediction, target[:, :9])
        self.assertEqual(context.exception.field, "targets.shape")


class FlowContractTests(unittest.TestCase):
    def test_known_flow_field_sampling_direction_right_left_up_down(self) -> None:
        grid_y, grid_x = np.mgrid[0:64, 0:64].astype(np.float64)
        frame = np.exp(-(((grid_x - 30.0) ** 2 + (grid_y - 30.0) ** 2) / 8.0)).astype(
            np.float32
        )
        zeros = np.zeros((64, 64), dtype=np.float32)
        cases = (
            (2.0, 0.0, (30, 32), 1),
            (-2.0, 0.0, (30, 28), 1),
            (0.0, 2.0, (32, 30), 1),
            (0.0, -2.0, (28, 30), 1),
            (2.0, 0.0, (30, 34), 2),
        )
        for u_value, v_value, expected_peak, step in cases:
            u = np.full((64, 64), u_value, dtype=np.float32)
            v = np.full((64, 64), v_value, dtype=np.float32)
            warped = warp_frame_bilinear(frame, u, v, step=step)
            peak = np.unravel_index(np.argmax(warped), warped.shape)
            self.assertEqual(tuple(int(item) for item in peak), expected_peak)
            self.assertEqual(warped.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(warped)))
            self.assertGreaterEqual(float(warped.min()), 0.0)
            self.assertLessEqual(float(warped.max()), 1.0)

    def test_horn_schunck_right_and_left_motion_sign(self) -> None:
        fixed = fixed_syn01()
        right_history, _right_target = sample_arrays(fixed, 2)
        u_right, v_right = estimate_horn_schunck_flow(
            right_history[0, 0, 0],
            right_history[0, 1, 0],
        )
        right_mask = right_history[0, 1, 0] > 0.0
        self.assertGreater(float(u_right[right_mask].mean()), 0.0)
        self.assertEqual(u_right.dtype, np.float32)
        self.assertEqual(v_right.dtype, np.float32)
        left = first_dev_syn01()
        left_history, _left_target = sample_arrays(left, 2)
        u_left, _v_left = estimate_horn_schunck_flow(
            left_history[0, 0, 0],
            left_history[0, 1, 0],
        )
        left_mask = left_history[0, 1, 0] > 0.0
        self.assertLess(float(u_left[left_mask].mean()), 0.0)

    def test_static_frames_have_zero_flow_and_constant_prediction(self) -> None:
        history = np.full((1, 2, 1, 64, 64), 0.5, dtype=np.float32)
        u, v = estimate_horn_schunck_flow(history[0, 0, 0], history[0, 1, 0])
        self.assertTrue(np.allclose(u, 0.0, atol=0.0))
        self.assertTrue(np.allclose(v, 0.0, atol=0.0))
        prediction = predict_two_frame_horn_schunck(history)
        self.assertTrue(np.allclose(prediction, 0.5, atol=0.0))

    def test_warp_boundary_replicate_is_not_wrap_or_reflection(self) -> None:
        frame = np.arange(64 * 64, dtype=np.float32).reshape(64, 64) / float(64 * 64)
        zeros = np.zeros((64, 64), dtype=np.float32)
        u = np.full((64, 64), 100.0, dtype=np.float32)
        warped = warp_frame_bilinear(frame, u, zeros, step=1)
        expected = np.repeat(frame[:, :1], 64, axis=1)
        self.assertTrue(np.allclose(warped, expected, atol=1e-6))
        v = np.full((64, 64), 100.0, dtype=np.float32)
        warped_down = warp_frame_bilinear(frame, zeros, v, step=1)
        expected_down = np.repeat(frame[:1, :], 64, axis=0)
        self.assertTrue(np.allclose(warped_down, expected_down, atol=1e-6))

    def test_flow_prediction_contract_and_default_parameters(self) -> None:
        sample = fixed_syn01()
        history, _target = sample_arrays(sample, 10)
        prediction = predict_two_frame_horn_schunck(history)
        self.assertEqual(prediction.shape, (1, 10, 1, 64, 64))
        self.assertEqual(prediction.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(prediction)))
        self.assertGreaterEqual(float(prediction.min()), 0.0)
        self.assertLessEqual(float(prediction.max()), 1.0)
        config = DEFAULT_FLOW_CONFIG.as_dict()
        self.assertEqual(config["name"], "horn_schunck")
        self.assertEqual(config["pyramid_levels"], 3)
        self.assertEqual(config["iterations_per_level"], 50)
        self.assertEqual(config["alpha"], 0.5)
        self.assertEqual(config["flow_input"], "last two history frames only")
        self.assertEqual(config["grayscale_scale"], "float32 pixels in [0,1] as supplied; no gamma or rescale")


class ValidationTests(unittest.TestCase):
    def test_exact_match_is_per_step_when_object_returns_to_origin(self):
        from tools import c1_validate as validation

        case = next(item for item in validation._collect_cases(1)
                    if item["sample"].sample_id == "syn02-dev-fixed-s2")
        sample = case["sample"]
        for context in (2, 10):
            with self.subTest(context=context):
                history, target = sample_arrays(sample, context)
                rows = validation._method_rows(
                    case=case, context_length=context,
                    prediction=predict_last_frame_copy(history), target=target,
                    method=validation.LAST_FRAME_COPY_METHOD, method_class="pixel_only",
                    generic_pixel_method=True, uses_extra_info=False,
                    method_parameters={}, extra_info=None, reference_diagnostics=None,
                    sample_hashes=sample.pixel_hashes(),
                )
                # x(t) = 31 + t - t(t+1)/8 returns to x(0) only at t = 7.
                self.assertEqual(len(rows), 10)
                for row in rows:
                    expected = row["prediction_step"] == 7
                    self.assertEqual(row["exact_match_target"], expected)
                    self.assertEqual(row["mse"] == row["mae"] == 0.0, expected)

    def test_history_and_prediction_validation(self) -> None:
        sample = fixed_syn01()
        history, target = sample_arrays(sample, 10)
        valid_prediction = predict_last_frame_copy(history)
        bad_inputs = [
            history.astype(np.float64),
            history[:, :3].copy(),
            history[:, :, :, :32, :].copy(),
            history[:0].copy(),
            np.where(history > 0.5, np.nan, history),
            np.where(history > 0.5, np.inf, history),
            history + 2.0,
            history.tolist(),
        ]
        for bad in bad_inputs:
            with self.assertRaises(BaselineError):
                predict_last_frame_copy(bad)
        with self.assertRaises(BaselineError) as context:
            score_predictions(valid_prediction, target[:, :9])
        self.assertEqual(context.exception.field, "targets.shape")
        with self.assertRaises(BaselineError):
            predict_linear_syn01_reference(history, Appearance(radius=63))
        with self.assertRaises(BaselineError) as context:
            warp_frame_bilinear(
                np.zeros((64, 64), dtype=np.float32),
                np.zeros((64, 64), dtype=np.float32),
                np.zeros((64, 64), dtype=np.float32),
                step=-1,
            )
        self.assertEqual(context.exception.field, "step")


if __name__ == "__main__":
    unittest.main(verbosity=2)
