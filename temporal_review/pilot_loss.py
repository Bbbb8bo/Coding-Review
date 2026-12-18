"""Training-loss definitions for the pilot v1.0/v1.1 loss comparison.

v1.0 kept the original sigmoid-MSE training objective.  v1.1 changes exactly
one training variable: the training objective becomes
``BCEWithLogitsLoss(reduction="mean")`` on the raw output-head logits.  The
feedback and dev-selection path remains sigmoid probability and dev MSE.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from temporal_review.c4b_calibration import _check_model_optimizer_finite


TRAIN_LOSSES = ("mse", "bce_logits")
PROTOCOL_VERSION_BY_LOSS = {"mse": "v1.0", "bce_logits": "v1.1"}
LOSS_DEFINITIONS = {
    "mse": (
        "mean over all samples, ten predicted steps, channels and pixels of "
        "(sigmoid(raw logits) - float32 target)^2"
    ),
    "bce_logits": (
        "BCEWithLogitsLoss(reduction='mean') on raw output-head logits and "
        "float32 continuous-grayscale target; equal weight for every element"
    ),
}


class PilotLossError(RuntimeError):
    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


def validate_train_loss(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, str) or value not in TRAIN_LOSSES:
        raise PilotLossError("train_loss", f"must be one of {TRAIN_LOSSES}")
    return value


def protocol_version(train_loss: str) -> str:
    value = validate_train_loss(train_loss)
    return PROTOCOL_VERSION_BY_LOSS[value]


def loss_definition(train_loss: str) -> str:
    value = validate_train_loss(train_loss)
    return LOSS_DEFINITIONS[value]


def _validate_logits_target(logits: Any, target: Any) -> None:
    if not isinstance(logits, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise PilotLossError("loss", "logits and target must be torch tensors")
    if logits.ndim != 5 or target.ndim != 5:
        raise PilotLossError("loss_shape", "logits and target must be five-dimensional")
    if logits.shape != target.shape:
        raise PilotLossError("loss_shape", f"logits shape {tuple(logits.shape)} does not match target {tuple(target.shape)}")
    if logits.shape[1] != 10 or logits.shape[2] != 1:
        raise PilotLossError("loss_shape", "logits/target must be [B,10,1,H,W]")
    if logits.dtype != torch.float32 or target.dtype != torch.float32:
        raise PilotLossError("loss_dtype", "logits and target must be float32")
    if not bool(torch.isfinite(target).all()):
        raise PilotLossError("target", "target contains non-finite values")
    if bool((target < 0.0).any()) or bool((target > 1.0).any()):
        raise PilotLossError("target", "target must be in [0,1]")


def _validate_prediction_target(prediction: Any, target: Any) -> None:
    _validate_logits_target(prediction, target)


def bce_logits_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact v1.1 training loss; no binarization, mask, weight or extra term."""

    _validate_logits_target(logits, target)
    return torch.nn.BCEWithLogitsLoss(reduction="mean")(logits, target)


def mse_sigmoid_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Original v1.0 training loss on sigmoid probabilities."""

    _validate_prediction_target(prediction, target)
    return F.mse_loss(prediction, target, reduction="mean")


def _chunks_checked(chunks: Sequence[tuple[torch.Tensor, torch.Tensor]], effective_batch: int) -> int:
    if not chunks:
        raise PilotLossError("chunks", "empty accumulation is not allowed")
    total = 0
    for index, pair in enumerate(chunks):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise PilotLossError("chunks", f"chunk {index} must be a (history, target) pair")
        x, y = pair
        if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise PilotLossError("chunks", f"chunk {index} tensors are missing")
        if int(x.shape[0]) < 1:
            raise PilotLossError("chunks", f"chunk {index} is empty")
        if x.shape[0] != y.shape[0]:
            raise PilotLossError("accumulation", f"chunk {index} history/target sample counts differ")
        total += int(x.shape[0])
    if total != int(effective_batch):
        raise PilotLossError(
            "accumulation",
            f"accumulated sample count {total} does not equal effective batch {effective_batch}",
        )
    return total


def accumulate_bce_update(
    model: Any,
    optimizer: Any,
    chunks: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    effective_batch: int = 8,
    step: bool = True,
) -> dict[str, Any]:
    """One AdamW update for BCE on raw logits, weighted by chunk sample count.

    Each physical chunk contributes its full-batch-weighted BCE mean and its
    same-forward sigmoid-MSE diagnostic.  The optimizer is stepped once.
    """

    total_samples = _chunks_checked(chunks, effective_batch)
    if not hasattr(model, "forward_with_logits"):
        raise PilotLossError("model", "BCE training requires forward_with_logits")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_mse = 0.0
    total_elements = 0
    for x, y in chunks:
        logits, prediction = model.forward_with_logits(x)
        if not isinstance(logits, torch.Tensor) or not isinstance(prediction, torch.Tensor):
            raise PilotLossError("model", "forward_with_logits must return (logits, predictions)")
        if not bool(torch.isfinite(logits).all()):
            raise PilotLossError("nonfinite", "logits contain non-finite values")
        if not bool(torch.isfinite(prediction).all()):
            raise PilotLossError("nonfinite", "prediction contains non-finite values")
        if prediction.shape != y.shape or logits.shape != y.shape:
            raise PilotLossError("target", "logits/prediction shape does not match target")
        loss = bce_logits_loss(logits, y)
        train_mse = F.mse_loss(prediction, y, reduction="mean")
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(train_mse)):
            raise PilotLossError("nonfinite", "loss or training-MSE diagnostic is not finite")
        weight = float(x.shape[0]) / float(total_samples)
        weighted = loss * weight
        weighted.backward()
        total_loss += float(weighted.detach().cpu())
        total_mse += float((train_mse * weight).detach().cpu())
        total_elements += int(y.numel())
    squared = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise PilotLossError("nonfinite", "a parameter gradient is not finite")
        squared += float(torch.sum(parameter.grad.detach().to(torch.float64) ** 2))
    gradient_norm = math.sqrt(squared)
    if not math.isfinite(total_loss) or not math.isfinite(total_mse) or not math.isfinite(gradient_norm):
        raise PilotLossError("nonfinite", "aggregate loss, training MSE or gradient norm is not finite")
    if step:
        optimizer.step()
        _check_model_optimizer_finite(model, optimizer, stage="post_step")
    return {
        "loss": float(total_loss),
        "gradient_norm": float(gradient_norm),
        "train_mse": float(total_mse),
        "train_loss": "bce_logits",
        "protocol_version": "v1.1",
        "loss_name": "bce_logits",
        "loss_definition": LOSS_DEFINITIONS["bce_logits"],
        "effective_batch": int(total_samples),
        "prediction_elements": int(total_elements),
    }


__all__ = [
    "LOSS_DEFINITIONS",
    "PROTOCOL_VERSION_BY_LOSS",
    "PilotLossError",
    "TRAIN_LOSSES",
    "accumulate_bce_update",
    "bce_logits_loss",
    "loss_definition",
    "mse_sigmoid_loss",
    "protocol_version",
    "validate_train_loss",
]
