"""Per-frame MSE, MAE, and SSIM metrics implemented in pure PyTorch.

The public functions validate float32 inputs shaped (B, 10, 1, 64, 64)
with 1 <= B <= 8 and values in [0, 1]. All metric arithmetic is performed
in float64 on the input device without modifying either input tensor.
"""

from __future__ import annotations

import math

import torch

__all__ = ("frame_errors", "mse_mae", "ssim")

_C1 = 0.01 ** 2
_C2 = 0.03 ** 2
_SPATIAL = 64
_WINDOW = 11
_REQUIRED_TAIL = (10, 1, _SPATIAL, _SPATIAL)


def _normalized_gaussian_1d() -> tuple[float, ...]:
    """Return normalized Gaussian weights for offsets -5 through 5."""
    sigma = 1.5
    weights = [
        math.exp(-(offset * offset) / (2.0 * sigma * sigma))
        for offset in range(-5, 6)
    ]
    total = sum(weights)
    return tuple(weight / total for weight in weights)


_GAUSSIAN_1D: tuple[float, ...] = _normalized_gaussian_1d()


def _validate_inputs(pred: object, target: object) -> int:
    """Validate a pred/target pair and return its batch size."""
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise ValueError("pred and target must be torch.Tensor instances")
    if pred.dtype != torch.float32 or target.dtype != torch.float32:
        raise ValueError("pred and target must both have dtype torch.float32")
    if pred.device != target.device:
        raise ValueError("pred and target must be on the same device")
    if pred.device.type not in ("cpu", "cuda"):
        raise ValueError("pred and target must be on CPU or CUDA")
    if pred.layout != torch.strided or target.layout != torch.strided:
        raise ValueError("pred and target must use strided dense layout")
    if pred.shape != target.shape:
        raise ValueError("pred and target must have the same shape")

    shape = pred.shape
    if (
        len(shape) != 5
        or shape[0] < 1
        or shape[0] > 8
        or tuple(shape[1:]) != _REQUIRED_TAIL
    ):
        raise ValueError(
            "pred and target must have shape (B, 10, 1, 64, 64) with 1 <= B <= 8"
        )

    if not bool((torch.isfinite(pred) & (pred >= 0.0) & (pred <= 1.0)).all()):
        raise ValueError("pred must contain only finite values in [0, 1]")
    if not bool((torch.isfinite(target) & (target >= 0.0) & (target <= 1.0)).all()):
        raise ValueError("target must contain only finite values in [0, 1]")
    return int(shape[0])


def _double_frames(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert validated inputs to (B * 10, 64, 64) float64 tensors."""
    frames = pred.shape[0] * pred.shape[1]
    x = pred.to(dtype=torch.float64).reshape(frames, _SPATIAL, _SPATIAL)
    y = target.to(dtype=torch.float64).reshape(frames, _SPATIAL, _SPATIAL)
    return x, y


def _mse_mae_double(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-frame MSE and MAE over the 4096 spatial pixels."""
    diff = x - y
    mse = (diff * diff).mean(dim=(1, 2))
    mae = diff.abs().mean(dim=(1, 2))
    return mse, mae


def _gaussian_filter(features: torch.Tensor) -> torch.Tensor:
    """Apply the separable valid Gaussian filter to stacked feature maps."""
    weights = _GAUSSIAN_1D
    frames, maps, height, width = features.shape
    out_height = height - (_WINDOW - 1)
    out_width = width - (_WINDOW - 1)

    horizontal = features.new_zeros((frames, maps, height, out_width))
    for offset, weight in enumerate(weights):
        horizontal.add_(
            features[..., offset : offset + out_width],
            alpha=weight,
        )

    filtered = features.new_zeros((frames, maps, out_height, out_width))
    for offset, weight in enumerate(weights):
        filtered.add_(
            horizontal[..., offset : offset + out_height, :],
            alpha=weight,
        )
    return filtered


def _ssim_double(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute per-frame mean SSIM over the valid 54 x 54 region."""
    features = torch.stack((x, y, x * x, y * y, x * y), dim=1)
    filtered = _gaussian_filter(features)

    mu_x = filtered[:, 0]
    mu_y = filtered[:, 1]
    mu_xx = filtered[:, 2]
    mu_yy = filtered[:, 3]
    mu_xy = filtered[:, 4]

    var_x = mu_xx - mu_x * mu_x
    var_y = mu_yy - mu_y * mu_y
    cov_xy = mu_xy - mu_x * mu_y

    numerator = (2.0 * mu_x * mu_y + _C1) * (2.0 * cov_xy + _C2)
    denominator = (mu_x * mu_x + mu_y * mu_y + _C1) * (var_x + var_y + _C2)
    return (numerator / denominator).mean(dim=(-2, -1))


@torch.no_grad()
def mse_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-frame MSE and MAE with shape (B, 10, 2) in float64."""
    batch = _validate_inputs(pred, target)
    x, y = _double_frames(pred, target)
    mse, mae = _mse_mae_double(x, y)
    return torch.stack((mse, mae), dim=-1).reshape(batch, 10, 2)


@torch.no_grad()
def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-frame mean SSIM with shape (B, 10) in float64."""
    batch = _validate_inputs(pred, target)
    x, y = _double_frames(pred, target)
    return _ssim_double(x, y).reshape(batch, 10)


@torch.no_grad()
def frame_errors(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-frame (MSE, MAE, SSIM) with shape (B, 10, 3) in float64."""
    batch = _validate_inputs(pred, target)
    x, y = _double_frames(pred, target)
    mse, mae = _mse_mae_double(x, y)
    ssim_values = _ssim_double(x, y)
    return torch.stack((mse, mae, ssim_values), dim=-1).reshape(batch, 10, 3)
