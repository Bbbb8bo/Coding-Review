"""C1 CPU prediction baselines for synthetic temporal-video fixtures.

This module implements three deliberately small CPU baselines:

* ``last_frame_copy``: repeat the final history frame for ten steps.
* ``linear_syn01_analytic_reference``: a SYN-01-only analytic reference using
  B1 luminance centroids on the final two history frames and the known B1
  ``Appearance`` to repaint the extrapolated positions. It is extra-information
  metadata and must not be reported as a general pixel-only baseline.
* ``horn_schunck_two_frame``: a two-frame multi-scale Horn-Schunck optical-flow
  estimator using the final two history frames only, with bilinear warping,
  replicate boundary fill, and direct ten-step extrapolation from the final
  history frame.

The prediction APIs accept only history ``X`` of shape ``[B, T, 1, 64, 64]``
(T is 2 or 10) and never receive a target. ``score_predictions`` is the only
function that reads a target array. All data here are synthetic engineering
fixtures, not formal-test evaluations, model results, or A4 records.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
from typing import Any, Sequence

try:
    import numpy as np
except ImportError as error:  # pragma: no cover - exercised only without the dependency
    raise RuntimeError(
        "C1 baselines require numpy; use the existing numpy-enabled interpreter "
        "or install requirements-baselines.txt in an isolated environment. "
        "No algorithm fallback is performed."
    ) from error

from .rendering import (
    IMAGE_SIZE,
    Appearance,
    centroid_x,
    centroid_y,
    render_sequence,
)

CONTEXT_LENGTHS = (2, 10)
PREDICTION_HORIZON = 10
PREDICTION_SHAPE_TAIL = (10, 1, IMAGE_SIZE, IMAGE_SIZE)
LINEAR_Y_CENTROID_TOLERANCE = 1e-4

LAST_FRAME_COPY_METHOD = "last_frame_copy"
TWO_FRAME_FLOW_METHOD = "horn_schunck_two_frame"
LINEAR_REFERENCE_METHOD = "linear_syn01_analytic_reference"


class BaselineError(ValueError):
    """Structured validation/contract error for C1 baselines."""

    def __init__(self, field: str, problem: str) -> None:
        self.field = field
        self.problem = problem
        super().__init__(f"{field}: {problem}")


@dataclass(frozen=True)
class StepScores:
    """Per-sample, per-prediction-step scores over the full image."""

    mse: np.ndarray
    mae: np.ndarray

    def as_dict(self) -> dict[str, Any]:
        return {
            "mse": self.mse.tolist(),
            "mae": self.mae.tolist(),
        }


@dataclass(frozen=True)
class FlowConfig:
    """Frozen algorithm and extrapolation contract for the optical-flow method."""

    name: str = "horn_schunck"
    implementation: str = "multi_scale_horn_schunck_v1"
    pyramid_levels: int = 3
    iterations_per_level: int = 50
    alpha: float = 0.5
    smoothing: str = "5x5 normalized box filter with edge replicate"
    pyramid_filter: str = (
        "5-tap binomial [1,4,6,4,1]/16 separable filter with edge replicate, "
        "then decimate by 2"
    )
    flow_direction: str = "u is column/right; v is row/down"
    flow_unit: str = "pixels per frame"
    grayscale_scale: str = "float32 pixels in [0,1] as supplied; no gamma or rescale"
    interpolation: str = "bilinear"
    border_fill: str = "replicate/clamp"
    flow_input: str = "last two history frames only"
    extrapolation: str = (
        "from the last history frame I_last, step k=1..10 samples "
        "(x - k*u, y - k*v); direct, non-recursive"
    )
    step_sampling: str = "sample coordinates are source coordinates in I_last"
    future_usage: str = "none; target/future frames are never read"
    scene_scope: str = (
        "generic two-frame pixel-only control on any finite [0,1] history; "
        "not a guarantee of correctness at occlusion, large motion, or boundaries"
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "implementation": self.implementation,
            "pyramid_levels": self.pyramid_levels,
            "iterations_per_level": self.iterations_per_level,
            "alpha": self.alpha,
            "smoothing": self.smoothing,
            "pyramid_filter": self.pyramid_filter,
            "flow_direction": self.flow_direction,
            "flow_unit": self.flow_unit,
            "grayscale_scale": self.grayscale_scale,
            "interpolation": self.interpolation,
            "border_fill": self.border_fill,
            "flow_input": self.flow_input,
            "extrapolation": self.extrapolation,
            "step_sampling": self.step_sampling,
            "future_usage": self.future_usage,
            "scene_scope": self.scene_scope,
        }


DEFAULT_FLOW_CONFIG = FlowConfig()

LINEAR_REFERENCE_INFO: dict[str, Any] = {
    "name": LINEAR_REFERENCE_METHOD,
    "method_class": "analytic_reference",
    "uses_extra_info": True,
    "extra_info": (
        "B1 true Appearance (shape, radius, intensity) for repainting; "
        "no target frames, future positions, or supplied velocity"
    ),
    "history_usage": (
        "only the final two history frames: B1 luminance x-centroids recover "
        "x(-1), x(0), velocity; the final frame's y-centroid recovers integer y"
    ),
    "velocity_source": "recovered from the two history pixels, not supplied metadata",
    "future_usage": "none",
    "scene_assumptions": [
        "SYN-01 only",
        "single clean symmetric B1 object",
        "integer y center",
        "constant velocity",
        "no occlusion, noise, clipping, reflection, or wrap",
        "object extent remains inside the 64x64 frame",
    ],
    "ranking": (
        "Not included in generic pixel-only baseline ranking; not applicable to "
        "SYN-02 acceleration ambiguity, occlusion, Moving MNIST, or KTH."
    ),
}


def _require_array(value: object, field: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise BaselineError(field, "must be a numpy.ndarray")
    return value


def validate_history_batch(history: object) -> np.ndarray:
    """Validate ``[B,T,1,64,64]`` float32 history with T in {2,10}.

    No copy is made; callers must not mutate the returned array.
    """

    values = _require_array(history, "history")
    if values.dtype != np.float32:
        raise BaselineError("history.dtype", "must be float32")
    if values.ndim != 5:
        raise BaselineError("history.ndim", "must be 5: [B,T,1,64,64]")
    if values.shape[0] < 1:
        raise BaselineError("history.batch", "batch size must be positive")
    if values.shape[1] not in CONTEXT_LENGTHS:
        raise BaselineError(
            "history.context_length",
            f"must be one of {CONTEXT_LENGTHS}, got {values.shape[1]}",
        )
    if values.shape[2:] != (1, IMAGE_SIZE, IMAGE_SIZE):
        raise BaselineError(
            "history.shape",
            f"must end with (1,{IMAGE_SIZE},{IMAGE_SIZE}), got {values.shape[2:]}",
        )
    if not np.isfinite(values).all():
        raise BaselineError("history.pixels", "all pixels must be finite")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise BaselineError("history.pixels", "all pixels must lie in [0,1]")
    return values


def validate_prediction_batch(predictions: object) -> np.ndarray:
    """Validate a predicted ``[B,10,1,64,64]`` float32 batch."""

    values = _require_array(predictions, "predictions")
    if values.dtype != np.float32:
        raise BaselineError("predictions.dtype", "must be float32")
    if values.ndim != 5:
        raise BaselineError("predictions.ndim", "must be 5: [B,10,1,64,64]")
    if values.shape[0] < 1:
        raise BaselineError("predictions.batch", "batch size must be positive")
    if values.shape[1:] != PREDICTION_SHAPE_TAIL:
        raise BaselineError(
            "predictions.shape",
            f"must end with {PREDICTION_SHAPE_TAIL}, got {values.shape[1:]}",
        )
    if not np.isfinite(values).all():
        raise BaselineError("predictions.pixels", "all pixels must be finite")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise BaselineError("predictions.pixels", "all pixels must lie in [0,1]")
    return values


def validate_target_batch(targets: object) -> np.ndarray:
    values = _require_array(targets, "targets")
    if values.dtype != np.float32:
        raise BaselineError("targets.dtype", "must be float32")
    if values.ndim != 5 or values.shape[1:] != PREDICTION_SHAPE_TAIL:
        raise BaselineError(
            "targets.shape",
            f"must be [B,10,1,{IMAGE_SIZE},{IMAGE_SIZE}]",
        )
    if values.shape[0] < 1:
        raise BaselineError("targets.batch", "batch size must be positive")
    if not np.isfinite(values).all():
        raise BaselineError("targets.pixels", "all pixels must be finite")
    return values


def score_predictions(predictions: object, targets: object) -> StepScores:
    """Full-image MSE/MAE for every prediction step; the only target reader."""

    predicted = validate_prediction_batch(predictions)
    truth = validate_target_batch(targets)
    if predicted.shape != truth.shape:
        raise BaselineError(
            "shape",
            f"prediction shape {predicted.shape} differs from target {truth.shape}",
        )
    difference = predicted.astype(np.float64, copy=False) - truth.astype(
        np.float64, copy=False
    )
    mse = np.mean(difference * difference, axis=(2, 3, 4))
    mae = np.mean(np.abs(difference), axis=(2, 3, 4))
    return StepScores(mse=mse.astype(np.float64), mae=mae.astype(np.float64))


def predict_last_frame_copy(history: object) -> np.ndarray:
    """Repeat the last history frame for each of ten future steps."""

    values = validate_history_batch(history)
    last = values[:, -1:, :, :, :]
    prediction = np.repeat(last, PREDICTION_HORIZON, axis=1)
    return np.ascontiguousarray(prediction, dtype=np.float32)


def _normalize_appearances(
    appearance: Appearance | Sequence[Appearance],
    batch_size: int,
) -> list[Appearance]:
    if isinstance(appearance, Appearance):
        return [appearance] * batch_size
    if isinstance(appearance, Sequence) and not isinstance(appearance, (str, bytes)):
        if len(appearance) != batch_size:
            raise BaselineError(
                "appearance",
                f"expected {batch_size} appearances, got {len(appearance)}",
            )
        if not all(isinstance(item, Appearance) for item in appearance):
            raise BaselineError("appearance", "every item must be an Appearance")
        return list(appearance)
    raise BaselineError(
        "appearance",
        "must be one Appearance for the batch or one per batch element",
    )


def _b1_frame(values: np.ndarray) -> array:
    return array("f", values.astype(np.float32).reshape(-1).tolist())


def predict_linear_syn01_reference(
    history: object,
    appearance: Appearance | Sequence[Appearance],
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[dict[str, Any]]]:
    """SYN-01-only analytic constant-velocity reference.

    Only the final two history frames are used to recover x(-1), x(0), and y.
    The known B1 ``Appearance`` is used to repaint ten extrapolated frames.
    This is extra-information analytic metadata, not a general pixel baseline.
    """

    values = validate_history_batch(history)
    appearances = _normalize_appearances(appearance, int(values.shape[0]))
    predictions = np.empty(
        (values.shape[0], PREDICTION_HORIZON, 1, IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32,
    )
    diagnostics: list[dict[str, Any]] = []
    for batch_index in range(values.shape[0]):
        previous_frame = _b1_frame(values[batch_index, -2, 0])
        last_frame = _b1_frame(values[batch_index, -1, 0])
        try:
            x_previous = centroid_x(previous_frame)
            x_last = centroid_x(last_frame)
            y_centroid = centroid_y(last_frame)
        except (TypeError, ValueError) as error:
            raise BaselineError(
                "linear_reference_centroid",
                str(error),
            ) from error
        y_centre = int(round(y_centroid))
        if abs(y_centroid - y_centre) > LINEAR_Y_CENTROID_TOLERANCE:
            raise BaselineError(
                "linear_reference_y",
                f"final-frame y centroid {y_centroid!r} is not an integer B1 center",
            )
        velocity = x_last - x_previous
        predicted_positions = tuple(
            x_last + velocity * step for step in range(1, PREDICTION_HORIZON + 1)
        )
        try:
            rendered = render_sequence(
                predicted_positions,
                y_centre,
                appearances[batch_index],
            )
        except (TypeError, ValueError) as error:
            raise BaselineError("linear_reference_render", str(error)) from error
        predictions[batch_index] = np.frombuffer(
            rendered,
            dtype=np.float32,
        ).reshape(PREDICTION_HORIZON, 1, IMAGE_SIZE, IMAGE_SIZE)
        if return_diagnostics:
            diagnostics.append(
                {
                    "batch_index": batch_index,
                    "method": LINEAR_REFERENCE_METHOD,
                    "method_class": "analytic_reference",
                    "uses_extra_info": True,
                    "appearance": appearances[batch_index].as_dict(),
                    "anchor_x": [x_previous, x_last],
                    "recovered_velocity_pixels_per_frame": velocity,
                    "recovered_y": y_centre,
                    "recovered_y_centroid": y_centroid,
                    "recovered_future_positions": list(predicted_positions),
                    "scene_assumptions": LINEAR_REFERENCE_INFO["scene_assumptions"],
                    "future_usage": "none",
                }
            )
    output = np.ascontiguousarray(predictions, dtype=np.float32)
    if return_diagnostics:
        return output, diagnostics
    return output


def _require_flow_frame(frame: object, field: str) -> np.ndarray:
    values = _require_array(frame, field)
    if values.dtype != np.float32:
        raise BaselineError(f"{field}.dtype", "must be float32")
    if values.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise BaselineError(
            f"{field}.shape",
            f"must be ({IMAGE_SIZE},{IMAGE_SIZE}), got {values.shape}",
        )
    if not np.isfinite(values).all():
        raise BaselineError(f"{field}.pixels", "all pixels must be finite")
    if float(values.min()) < 0.0 or float(values.max()) > 1.0:
        raise BaselineError(f"{field}.pixels", "all pixels must lie in [0,1]")
    return values


def _blur_binomial(image: np.ndarray) -> np.ndarray:
    kernel = np.asarray([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
    horizontal = np.pad(image, ((0, 0), (2, 2)), mode="edge")
    result = np.zeros_like(image, dtype=np.float64)
    for index in range(5):
        result += kernel[index] * horizontal[:, index : index + image.shape[1]]
    vertical = np.pad(result, ((2, 2), (0, 0)), mode="edge")
    final = np.zeros_like(image, dtype=np.float64)
    for index in range(5):
        final += kernel[index] * vertical[index : index + image.shape[0], :]
    return final


def _build_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [np.asarray(image, dtype=np.float64)]
    for _ in range(levels - 1):
        pyramid.append(_blur_binomial(pyramid[-1])[::2, ::2])
    return pyramid


def _box_smooth(image: np.ndarray) -> np.ndarray:
    padded = np.pad(image, 2, mode="edge")
    result = np.zeros_like(image, dtype=np.float64)
    height, width = image.shape
    for row in range(5):
        for column in range(5):
            result += padded[row : row + height, column : column + width]
    return result / 25.0


def _resize_bilinear(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    if image.shape == shape:
        return image.astype(np.float64, copy=True)
    y_positions = np.linspace(0.0, image.shape[0] - 1.0, height)
    x_positions = np.linspace(0.0, image.shape[1] - 1.0, width)
    y0 = np.floor(y_positions).astype(int)
    x0 = np.floor(x_positions).astype(int)
    y1 = np.minimum(y0 + 1, image.shape[0] - 1)
    x1 = np.minimum(x0 + 1, image.shape[1] - 1)
    weight_y = y_positions - y0
    weight_x = x_positions - x0
    return (
        image[y0][:, x0] * (1.0 - weight_y)[:, None] * (1.0 - weight_x)[None, :]
        + image[y0][:, x1] * (1.0 - weight_y)[:, None] * weight_x[None, :]
        + image[y1][:, x0] * weight_y[:, None] * (1.0 - weight_x)[None, :]
        + image[y1][:, x1] * weight_y[:, None] * weight_x[None, :]
    )


def _horn_schunck_pair(
    previous: np.ndarray,
    current: np.ndarray,
    config: FlowConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if config.pyramid_levels < 1 or config.iterations_per_level < 0 or config.alpha <= 0:
        raise BaselineError(
            "flow_config",
            "pyramid_levels>=1, iterations_per_level>=0, alpha>0 are required",
        )
    previous_pyramid = _build_pyramid(previous, config.pyramid_levels)
    current_pyramid = _build_pyramid(current, config.pyramid_levels)
    u: np.ndarray | None = None
    v: np.ndarray | None = None
    for level in range(config.pyramid_levels - 1, -1, -1):
        image0 = previous_pyramid[level]
        image1 = current_pyramid[level]
        if u is None or v is None:
            u = np.zeros_like(image0, dtype=np.float64)
            v = np.zeros_like(image0, dtype=np.float64)
        elif u.shape != image0.shape:
            scale = image0.shape[0] / u.shape[0]
            u = _resize_bilinear(u, image0.shape) * scale
            v = _resize_bilinear(v, image0.shape) * scale
        average = 0.5 * (image0 + image1)
        derivative_x = np.gradient(average, axis=1)
        derivative_y = np.gradient(average, axis=0)
        derivative_t = image1 - image0
        denominator = (
            config.alpha * config.alpha
            + derivative_x * derivative_x
            + derivative_y * derivative_y
        )
        for _ in range(config.iterations_per_level):
            u_average = _box_smooth(u)
            v_average = _box_smooth(v)
            residual = (
                derivative_x * u_average
                + derivative_y * v_average
                + derivative_t
            )
            u = u_average - derivative_x * residual / denominator
            v = v_average - derivative_y * residual / denominator
    return np.asarray(u, dtype=np.float32), np.asarray(v, dtype=np.float32)


def estimate_horn_schunck_flow(
    previous: object,
    current: object,
    *,
    config: FlowConfig = DEFAULT_FLOW_CONFIG,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate dense two-frame Horn-Schunck flow in pixels/frame.

    ``previous`` is I(t-1) and ``current`` is I(t). The returned ``u`` is
    column/rightward and ``v`` is row/downward. No target or future is read.
    """

    old = _require_flow_frame(previous, "previous")
    new = _require_flow_frame(current, "current")
    if not isinstance(config, FlowConfig):
        raise BaselineError("flow_config", "must be a FlowConfig")
    return _horn_schunck_pair(old, new, config)


def warp_frame_bilinear(
    frame: object,
    flow_u: object,
    flow_v: object,
    *,
    step: int = 1,
    border: str = "replicate",
) -> np.ndarray:
    """Warp one frame by ``step`` copies of a known flow field.

    With flow ``u``/``v`` and step ``k``, output pixel ``(x,y)`` samples the
    source frame at ``(x - k*u, y - k*v)``. A positive ``u`` therefore moves
    image content to the right; a positive ``v`` moves it down. Bilinear
    interpolation and replicate/clamp border filling are fixed.
    """

    source = _require_flow_frame(frame, "frame")
    u = _require_array(flow_u, "flow_u")
    v = _require_array(flow_v, "flow_v")
    if u.shape != (IMAGE_SIZE, IMAGE_SIZE) or v.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise BaselineError(
            "flow.shape",
            f"flow arrays must be ({IMAGE_SIZE},{IMAGE_SIZE})",
        )
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise BaselineError("flow.pixels", "flow values must be finite")
    if type(step) is not int or step < 0:
        raise BaselineError("step", "must be a non-negative strict integer")
    if border != "replicate":
        raise BaselineError("border", "only the fixed replicate/clamp mode is implemented")
    grid_y, grid_x = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float64)
    source_x = np.clip(
        grid_x - float(step) * u.astype(np.float64),
        0.0,
        IMAGE_SIZE - 1.0,
    )
    source_y = np.clip(
        grid_y - float(step) * v.astype(np.float64),
        0.0,
        IMAGE_SIZE - 1.0,
    )
    x0 = np.floor(source_x).astype(int)
    y0 = np.floor(source_y).astype(int)
    x1 = np.minimum(x0 + 1, IMAGE_SIZE - 1)
    y1 = np.minimum(y0 + 1, IMAGE_SIZE - 1)
    weight_x = source_x - x0
    weight_y = source_y - y0
    values = source.astype(np.float64)
    result = (
        values[y0, x0] * (1.0 - weight_x) * (1.0 - weight_y)
        + values[y0, x1] * weight_x * (1.0 - weight_y)
        + values[y1, x0] * (1.0 - weight_x) * weight_y
        + values[y1, x1] * weight_x * weight_y
    )
    return np.asarray(result, dtype=np.float32)


def predict_two_frame_horn_schunck(
    history: object,
    *,
    config: FlowConfig = DEFAULT_FLOW_CONFIG,
) -> np.ndarray:
    """Predict ten steps with two-frame Horn-Schunck flow only.

    The final two history frames are the only prediction inputs. Flow is
    estimated once per sample and each step samples the final history frame
    directly with the fixed flow-scaled coordinate transform.
    """

    values = validate_history_batch(history)
    if not isinstance(config, FlowConfig):
        raise BaselineError("flow_config", "must be a FlowConfig")
    predictions = np.empty(
        (values.shape[0], PREDICTION_HORIZON, 1, IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32,
    )
    for batch_index in range(values.shape[0]):
        previous = values[batch_index, -2, 0]
        current = values[batch_index, -1, 0]
        flow_u, flow_v = estimate_horn_schunck_flow(
            previous,
            current,
            config=config,
        )
        for step in range(1, PREDICTION_HORIZON + 1):
            predictions[batch_index, step - 1, 0] = warp_frame_bilinear(
                current,
                flow_u,
                flow_v,
                step=step,
                border="replicate",
            )
    return np.ascontiguousarray(predictions, dtype=np.float32)


__all__ = [
    "BaselineError",
    "CONTEXT_LENGTHS",
    "DEFAULT_FLOW_CONFIG",
    "FlowConfig",
    "LAST_FRAME_COPY_METHOD",
    "LINEAR_REFERENCE_INFO",
    "LINEAR_REFERENCE_METHOD",
    "PREDICTION_HORIZON",
    "StepScores",
    "TWO_FRAME_FLOW_METHOD",
    "estimate_horn_schunck_flow",
    "predict_last_frame_copy",
    "predict_linear_syn01_reference",
    "predict_two_frame_horn_schunck",
    "score_predictions",
    "validate_history_batch",
    "validate_prediction_batch",
    "warp_frame_bilinear",
]
