"""Reusable CPU trainer for the C2 ConvLSTM stage.

The trainer is deliberately independent of B1/B2/PyTorch Dataset classes: it
accepts any iterator whose items are ``(X, Y)`` or mappings with ``x``/``y``,
optional ``sample_ids``, and optional ``group_ids``. One yielded batch is one
optimizer update. A batch is the effective batch for that update; the helper
``make_batches`` defaults to batch size 8 and keeps the tail. The loss is the
mean per-sample full-image ten-step MSE, so each sample in a batch has equal
weight and a smaller tail is not divided by the nominal batch size.

The trainer is CPU-only in C2 v2. Importing this module is safe without
PyTorch; constructing/loading/training raises a clear dependency error.

C2 v2 fixes four targeted trainer issues: an absolute update target must be
reached or reported as an explicit short-budget failure; only globally
pre-specified update-grid steps participate in best selection; optimizer
parameter identity and numeric finiteness are checked before the first update;
and new-run seeding covers both Python ``random`` and Torch while restore uses
the saved states.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .convlstm import (
    ConvLSTM,
    ConvLSTMError,
    HORIZON,
    IMAGE_SIZE,
    require_torch,
    torch,
)

try:  # pragma: no cover - dependency branch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    F = None  # type: ignore[assignment]


CHECKPOINT_SCHEMA = "c2-trainer-checkpoint-v2"
CHECKPOINT_KIND = "c2-trusted-trainer-checkpoint"


class TrainingError(RuntimeError):
    """Field-localized training/checkpoint error."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class TrainConfig:
    """C2 training configuration and short-budget overrides.

    ``max_updates`` is an absolute runtime budget and may be increased when
    continuing a trusted checkpoint (for example the later protocol's
    1500 -> 3000 decision). ``eval_every`` is the selection-grid interval: a
    resumed run must keep it consistent even when explicitly overriding the config.
    The other fields are compatibility fields; the loader rejects a checkpoint
    with different architecture data, window, sample order, optimizer settings,
    seed, batch size, or device.
    """

    seed: int = 2024
    max_updates: int = 1500
    eval_every: int = 150
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    batch_size: int = 8
    horizon: int = HORIZON
    device: str = "cpu"
    num_threads: int = 1

    def __post_init__(self) -> None:
        if not _is_int(self.seed):
            raise TrainingError("config.seed", "must be an integer")
        if not _is_int(self.max_updates) or self.max_updates < 0:
            raise TrainingError("config.max_updates", "must be a non-negative integer")
        if not _is_int(self.eval_every) or self.eval_every < 1:
            raise TrainingError("config.eval_every", "must be a positive integer")
        if not _is_finite_number(self.learning_rate) or float(self.learning_rate) <= 0:
            raise TrainingError("config.learning_rate", "must be a finite positive number")
        if not _is_finite_number(self.weight_decay) or float(self.weight_decay) < 0:
            raise TrainingError("config.weight_decay", "must be a finite non-negative number")
        if not _is_int(self.batch_size) or self.batch_size < 1:
            raise TrainingError("config.batch_size", "must be a positive integer")
        if self.horizon != HORIZON:
            raise TrainingError("config.horizon", "C2 fixes the horizon at 10")
        if self.device != "cpu":
            raise TrainingError("config.device", "C2 v1 is CPU-only")
        if not _is_int(self.num_threads) or self.num_threads < 1:
            raise TrainingError("config.num_threads", "must be a positive integer")

    def as_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "max_updates": self.max_updates,
            "eval_every": self.eval_every,
            "learning_rate": float(self.learning_rate),
            "weight_decay": float(self.weight_decay),
            "batch_size": self.batch_size,
            "horizon": self.horizon,
            "device": self.device,
            "num_threads": self.num_threads,
        }

    def compatibility_dict(self) -> dict[str, Any]:
        """Training fields whose change would make continuation unsafe."""

        data = self.as_dict()
        for runtime_field in ("max_updates", "eval_every"):
            data.pop(runtime_field)
        return data


def _json_copy(value: Any) -> Any:
    try:
        encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TrainingError("data_identity", f"must be JSON-compatible: {error}") from error
    return json.loads(encoded)


def _fingerprint(value: Any) -> str:
    import hashlib

    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def seed_training(seed: int) -> None:
    """Seed Python ``random`` and Torch before a new run is initialized."""

    require_torch()
    if not _is_int(seed):
        raise TrainingError("seed", "must be an integer")
    random.seed(int(seed))
    torch.manual_seed(int(seed))


def make_model(
    *,
    seed: int | None = 2024,
    input_channels: int = 1,
    hidden_channels: int = 32,
    kernel_size: int = 3,
    output_channels: int = 1,
    horizon: int = HORIZON,
) -> Any:
    """Create a fresh ConvLSTM, seeding Python random and Torch first."""

    require_torch()
    if seed is not None:
        seed_training(seed)
    return ConvLSTM(
        input_channels=input_channels,
        hidden_channels=hidden_channels,
        kernel_size=kernel_size,
        output_channels=output_channels,
        horizon=horizon,
    )


def make_optimizer(model: Any, config: TrainConfig) -> Any:
    require_torch()
    if not isinstance(config, TrainConfig):
        raise TrainingError("config", "must be TrainConfig")
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )


def _validate_optimizer_binding(model: Any, optimizer: Any) -> None:
    """Require the optimizer to cover every trainable model parameter once."""

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]
    trainable_ids = [id(parameter) for parameter in trainable]
    optimizer_ids = [id(parameter) for parameter in optimizer_parameters]
    if len(trainable_ids) != len(set(trainable_ids)):
        raise TrainingError("model.parameters", "trainable parameter identities are not unique")
    if len(optimizer_ids) != len(set(optimizer_ids)):
        raise TrainingError("optimizer.params", "optimizer contains a duplicate parameter object")
    if set(optimizer_ids) != set(trainable_ids):
        missing = len(set(trainable_ids) - set(optimizer_ids))
        extra = len(set(optimizer_ids) - set(trainable_ids))
        raise TrainingError(
            "optimizer.params",
            "must contain exactly the trainable model parameter objects (identity-based); "
            f"missing={missing}, extra={extra}",
        )


def _validate_optimizer_values(optimizer: Any, config: TrainConfig) -> None:
    for param_group in optimizer.param_groups:
        lr = param_group.get("lr")
        weight_decay = param_group.get("weight_decay")
        if not _is_finite_number(lr) or float(lr) <= 0:
            raise TrainingError("optimizer.lr", "actual optimizer learning rate must be finite and positive")
        if not _is_finite_number(weight_decay) or float(weight_decay) < 0:
            raise TrainingError("optimizer.weight_decay", "actual optimizer weight decay must be finite and non-negative")
        if abs(float(lr) - float(config.learning_rate)) > 1e-15:
            raise TrainingError("optimizer.lr", "does not match config.learning_rate")
        if abs(float(weight_decay) - float(config.weight_decay)) > 1e-15:
            raise TrainingError("optimizer.weight_decay", "does not match config.weight_decay")


def make_batches(
    samples: Sequence[Mapping[str, Any]],
    batch_size: int = 8,
    *,
    drop_last: bool = False,
) -> list[dict[str, Any]]:
    """Collate sample mappings into batches, preserving the tail by default."""

    require_torch()
    if not _is_int(batch_size) or batch_size < 1:
        raise TrainingError("batch_size", "must be a positive integer")
    batches: list[dict[str, Any]] = []
    total = len(samples)
    for start in range(0, total, batch_size):
        chunk = samples[start : start + batch_size]
        if drop_last and len(chunk) < batch_size:
            break
        if not chunk:
            break
        xs = []
        ys = []
        sample_ids: list[str] = []
        group_ids: list[str] = []
        for index, item in enumerate(chunk):
            if not isinstance(item, Mapping):
                raise TrainingError("batch", f"sample {start + index} must be a mapping")
            if "x" not in item or "y" not in item:
                raise TrainingError("batch", f"sample {start + index} needs x and y")
            x = item["x"]
            y = item["y"]
            if not torch.is_tensor(x) or not torch.is_tensor(y):
                raise TrainingError("batch", f"sample {start + index} x/y must be tensors")
            if x.ndim != 5 or x.shape[0] != 1:
                raise TrainingError("batch", f"sample {start + index} x must have shape [1,T,1,64,64]")
            if y.ndim != 5 or y.shape[0] != 1:
                raise TrainingError("batch", f"sample {start + index} y must have shape [1,10,1,64,64]")
            xs.append(x)
            ys.append(y)
            sample_id = item.get("sample_id")
            if sample_id is not None:
                sample_ids.append(str(sample_id))
            group_id = item.get("group_id")
            if group_id is not None:
                group_ids.append(str(group_id))
        batch: dict[str, Any] = {"x": torch.cat(xs, dim=0), "y": torch.cat(ys, dim=0)}
        if sample_ids:
            batch["sample_ids"] = sample_ids
        if group_ids:
            batch["group_ids"] = group_ids
        batches.append(batch)
    return batches


def _unpack_batch(batch: Any) -> tuple[Any, Any, list[str] | None, list[str] | None]:
    if isinstance(batch, Mapping):
        if "x" not in batch or "y" not in batch:
            raise TrainingError("batch", "batch mapping needs x and y")
        x = batch["x"]
        y = batch["y"]
        sample_ids_value = batch.get("sample_ids")
        group_ids_value = batch.get("group_ids")
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        x, y = batch
        sample_ids_value = None
        group_ids_value = None
    else:
        raise TrainingError("batch", "batch must be a mapping or (x, y) pair")
    if not torch.is_tensor(x) or not torch.is_tensor(y):
        raise TrainingError("batch", "x and y must be torch tensors")
    if x.ndim != 5 or y.ndim != 5:
        raise TrainingError("batch", "x and y must have shape [B,T,1,64,64] and [B,10,1,64,64]")
    if x.shape[0] < 1:
        raise TrainingError("batch", "batch must contain at least one sample")
    if y.shape[0] != x.shape[0]:
        raise TrainingError("batch", "x and y batch sizes must match")
    sample_ids = None if sample_ids_value is None else [str(value) for value in sample_ids_value]
    group_ids = None if group_ids_value is None else [str(value) for value in group_ids_value]
    if sample_ids is not None and len(sample_ids) != x.shape[0]:
        raise TrainingError("batch.sample_ids", "must have one id per sample")
    if group_ids is not None and len(group_ids) != x.shape[0]:
        raise TrainingError("batch.group_ids", "must have one id per sample")
    return x, y, sample_ids, group_ids


def _validate_batch(x: Any, y: Any, context_length: int) -> None:
    require_torch()
    if context_length not in (2, 10):
        raise TrainingError("context_length", "must be 2 or 10")
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise TrainingError("batch", "x and y must be float32")
    if x.ndim != 5 or x.shape[2] != 1 or x.shape[3] != IMAGE_SIZE or x.shape[4] != IMAGE_SIZE:
        raise TrainingError("batch", "x must have shape [B,T,1,64,64]")
    if x.shape[1] != context_length:
        raise TrainingError("batch", "x time length must match the trainer context_length")
    if x.shape[1] not in (2, 10):
        raise TrainingError("batch", "history T must be 2 or 10")
    if y.shape != (x.shape[0], HORIZON, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise TrainingError("target", "must have shape [B,10,1,64,64]")
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
        raise TrainingError("batch", "x and y must be finite")
    if bool((x < 0).any()) or bool((x > 1).any()):
        raise TrainingError("batch", "x pixels must be in [0,1]")
    if bool((y < 0).any()) or bool((y > 1).any()):
        raise TrainingError("target", "y pixels must be in [0,1]")


def _clone_model_state(model: Any) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _single_batch_like(value: Any) -> bool:
    if isinstance(value, Mapping):
        return True
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(torch is not None and torch.is_tensor(item) for item in value)
    )


class Trainer:
    """CPU trainer with exact checkpoint/continuation support."""

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        *,
        config: TrainConfig,
        data_identity: Mapping[str, Any] | Any,
        context_length: int,
        device: str = "cpu",
        source_info: Mapping[str, Any] | None = None,
    ) -> None:
        require_torch()
        if not isinstance(config, TrainConfig):
            raise TrainingError("config", "must be TrainConfig")
        if context_length not in (2, 10):
            raise TrainingError("context_length", "must be 2 or 10")
        if device != "cpu":
            raise TrainingError("device", "C2 v1 is CPU-only")
        if not isinstance(model, ConvLSTM):
            raise TrainingError("model", "must be a temporal_review.convlstm.ConvLSTM")
        if getattr(model, "horizon", None) != HORIZON:
            raise TrainingError("model.horizon", "must be 10")
        if config.horizon != HORIZON:
            raise TrainingError("config.horizon", "must be 10")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TrainingError("optimizer", "must be a torch optimizer")
        if not isinstance(optimizer, torch.optim.AdamW):
            raise TrainingError("optimizer", "C2 requires AdamW")
        _validate_optimizer_binding(model, optimizer)
        _validate_optimizer_values(optimizer, config)
        if len(list(model.parameters())) == 0:
            raise TrainingError("model", "has no parameters")
        torch.set_num_threads(config.num_threads)
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.context_length = context_length
        self._restored = False
        self.eval_every = config.eval_every
        self.device = torch.device("cpu")
        self.data_identity = _json_copy(data_identity)
        self.data_identity_fingerprint = _fingerprint(self.data_identity)
        self.source_info = _json_copy(source_info) if source_info is not None else {}
        self.updates_done = 0
        self.samples_seen = 0
        self.batches_consumed = 0
        self.sample_order: list[str] = []
        self.batch_sizes: list[int] = []
        self.records: list[dict[str, Any]] = []
        self.best_metric: float | None = None
        self.best_update: int | None = None
        self.best_batches_consumed: int | None = None
        self.best_samples_seen: int | None = None
        self.best_sample_order: list[str] = []
        self.best_batch_sizes: list[int] = []
        self.best_model_state: dict[str, Any] | None = None
        self.best_optimizer_state: dict[str, Any] | None = None
        self.best_rng_state: Any = None
        self.best_python_random_state: Any = None
        self.model.to(self.device)

    @classmethod
    def new(
        cls,
        *,
        config: TrainConfig,
        data_identity: Mapping[str, Any] | Any,
        context_length: int,
        source_info: Mapping[str, Any] | None = None,
        device: str = "cpu",
    ) -> "Trainer":
        """New-run entry: seed Python random and Torch before model creation."""

        require_torch()
        if not isinstance(config, TrainConfig):
            raise TrainingError("config", "must be TrainConfig")
        if device != "cpu":
            raise TrainingError("device", "C2 v2 is CPU-only")
        seed_training(config.seed)
        model = ConvLSTM(horizon=config.horizon)
        optimizer = make_optimizer(model, config)
        return cls(
            model,
            optimizer,
            config=config,
            data_identity=data_identity,
            context_length=context_length,
            device=device,
            source_info=source_info,
        )

    def _check_finite_gradients(self) -> float:
        total_squared = 0.0
        for parameter in self.model.parameters():
            if parameter.grad is None:
                continue
            if not bool(torch.isfinite(parameter.grad).all()):
                raise TrainingError("gradient", "a parameter gradient is not finite")
            total_squared += float(torch.sum(parameter.grad.detach().to(torch.float64) ** 2))
        return math.sqrt(total_squared)

    def train_step(self, batch: Any) -> dict[str, Any]:
        """Perform exactly one optimizer update for one effective batch."""

        require_torch()
        x, y, sample_ids, group_ids = _unpack_batch(batch)
        _validate_batch(x, y, self.context_length)
        _validate_optimizer_binding(self.model, self.optimizer)
        _validate_optimizer_values(self.optimizer, self.config)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        prediction = self.model(x)
        if prediction.shape != y.shape:
            raise TrainingError("prediction", "model output shape does not match target")
        if not bool(torch.isfinite(prediction).all()):
            raise TrainingError("prediction", "model output is not finite")
        loss = F.mse_loss(prediction, y, reduction="mean")
        if not bool(torch.isfinite(loss)):
            raise TrainingError("loss", "loss is not finite")
        loss.backward()
        gradient_norm = self._check_finite_gradients()
        self.optimizer.step()
        self.updates_done += 1
        self.batches_consumed += 1
        self.samples_seen += int(x.shape[0])
        self.batch_sizes.append(int(x.shape[0]))
        if sample_ids is not None:
            self.sample_order.extend(sample_ids)
        record = {
            "update": self.updates_done,
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(gradient_norm),
            "batch_size": int(x.shape[0]),
            "samples_seen": self.samples_seen,
            "batches_consumed": self.batches_consumed,
            "sample_ids": sample_ids,
            "group_ids": group_ids,
        }
        self.records.append(record)
        return record

    def evaluate(self, batches: Any) -> dict[str, Any]:
        """Deterministic no-gradient evaluation, weighted by sample count."""

        require_torch()
        if _single_batch_like(batches):
            iterable = [batches]
        else:
            iterable = batches
        was_training = self.model.training
        self.model.eval()
        weighted_mse = 0.0
        weighted_mae = 0.0
        total_samples = 0
        batch_count = 0
        try:
            with torch.no_grad():
                for batch in iterable:
                    x, y, _, _ = _unpack_batch(batch)
                    _validate_batch(x, y, self.context_length)
                    prediction = self.model(x)
                    if not bool(torch.isfinite(prediction).all()):
                        raise TrainingError("prediction", "model output is not finite")
                    mse = F.mse_loss(prediction, y, reduction="mean")
                    mae = F.l1_loss(prediction, y, reduction="mean")
                    if not bool(torch.isfinite(mse)) or not bool(torch.isfinite(mae)):
                        raise TrainingError("dev", "evaluation metric is not finite")
                    samples = int(x.shape[0])
                    weighted_mse += float(mse) * samples
                    weighted_mae += float(mae) * samples
                    total_samples += samples
                    batch_count += 1
        finally:
            self.model.train(was_training)
        if total_samples == 0:
            raise TrainingError("dev", "evaluation received no samples")
        aggregate_mse = weighted_mse / total_samples
        aggregate_mae = weighted_mae / total_samples
        if not math.isfinite(aggregate_mse) or not math.isfinite(aggregate_mae):
            raise TrainingError("dev", "aggregate evaluation metric is not finite")
        return {
            "mse": aggregate_mse,
            "mae": aggregate_mae,
            "samples": total_samples,
            "batches": batch_count,
        }

    def consider_best(self, metric: float, *, update: int | None = None) -> bool:
        """Record a best dev metric; equal scores keep the earlier checkpoint."""

        if metric is None or not math.isfinite(float(metric)) or float(metric) < 0:
            raise TrainingError("best_metric", "must be a finite non-negative number")
        metric_value = float(metric)
        update_value = self.updates_done if update is None else int(update)
        if self.best_metric is not None and not metric_value < self.best_metric:
            return False
        self.best_metric = metric_value
        self.best_update = update_value
        self.best_batches_consumed = self.batches_consumed
        self.best_samples_seen = self.samples_seen
        self.best_sample_order = list(self.sample_order)
        self.best_batch_sizes = list(self.batch_sizes)
        self.best_model_state = _clone_model_state(self.model)
        self.best_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
        self.best_rng_state = torch.get_rng_state().clone()
        self.best_python_random_state = copy.deepcopy(random.getstate())
        return True

    def _payload(self, *, selector: str) -> dict[str, Any]:
        if selector == "current":
            model_state = _clone_model_state(self.model)
            optimizer_state = self.optimizer.state_dict()
            updates_done = self.updates_done
            batches_consumed = self.batches_consumed
            samples_seen = self.samples_seen
            sample_order = list(self.sample_order)
            batch_sizes = list(self.batch_sizes)
            records = list(self.records)
            rng_state = torch.get_rng_state().clone()
            python_random_state = copy.deepcopy(random.getstate())
        elif selector == "best":
            if self.best_model_state is None or self.best_update is None:
                raise TrainingError("checkpoint", "no best checkpoint has been recorded")
            model_state = copy.deepcopy(self.best_model_state)
            optimizer_state = copy.deepcopy(self.best_optimizer_state)
            updates_done = int(self.best_update)
            batches_consumed = int(self.best_batches_consumed or 0)
            samples_seen = int(self.best_samples_seen or 0)
            sample_order = list(self.best_sample_order)
            batch_sizes = list(self.best_batch_sizes)
            records = [record for record in self.records if record["update"] <= updates_done]
            rng_state = self.best_rng_state
            python_random_state = self.best_python_random_state
        else:
            raise TrainingError("checkpoint.selector", "must be current or best")
        return {
            "schema": CHECKPOINT_SCHEMA,
            "kind": CHECKPOINT_KIND,
            "checkpoint_type": selector,
            "model_class": type(self.model).__name__,
            "model_architecture": self.model.architecture(),
            "model_state": model_state,
            "optimizer_class": type(self.optimizer).__name__,
            "optimizer_state": optimizer_state,
            "config": self.config.as_dict(),
            "config_compatibility": self.config.compatibility_dict(),
            "eval_every": self.eval_every,
            "context_length": self.context_length,
            "horizon": HORIZON,
            "data_identity": self.data_identity,
            "data_identity_fingerprint": self.data_identity_fingerprint,
            "updates_done": updates_done,
            "samples_seen": samples_seen,
            "batches_consumed": batches_consumed,
            "sample_order": sample_order,
            "batch_sizes": batch_sizes,
            "records": records,
            "rng_state": rng_state,
            "python_random_state": python_random_state,
            "best_metric": self.best_metric,
            "best_update": self.best_update,
            "best_batches_consumed": self.best_batches_consumed,
            "best_samples_seen": self.best_samples_seen,
            "best_sample_order": list(self.best_sample_order),
            "best_batch_sizes": list(self.best_batch_sizes),
            "best_model_state": copy.deepcopy(self.best_model_state),
            "best_optimizer_state": copy.deepcopy(self.best_optimizer_state),
            "best_rng_state": self.best_rng_state,
            "best_python_random_state": self.best_python_random_state,
            "source_info": self.source_info,
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "torch_cuda_build": torch.version.cuda,
                "device": "cpu",
                "num_threads": torch.get_num_threads(),
                "pid": os.getpid(),
            },
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

    def save_checkpoint(
        self,
        path: str | os.PathLike[str],
        *,
        selector: str = "current",
        overwrite: bool = False,
    ) -> Path:
        require_torch()
        destination = Path(path)
        if destination.exists() and not overwrite:
            raise TrainingError("checkpoint", f"refusing to overwrite existing path: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self._payload(selector=selector)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, destination)
        return destination

    @classmethod
    def load_checkpoint(
        cls,
        path: str | os.PathLike[str],
        *,
        model: Any,
        optimizer: Any,
        config: TrainConfig,
        data_identity: Mapping[str, Any] | Any,
        context_length: int,
        source_info: Mapping[str, Any] | None = None,
        device: str = "cpu",
        eval_every_override: int | None = None,
    ) -> "Trainer":
        require_torch()
        source = Path(path)
        if not source.is_file():
            raise TrainingError("checkpoint", f"not a file: {source}")
        payload = torch.load(source, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise TrainingError("checkpoint", "payload must be a mapping")
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise TrainingError("checkpoint.schema", "unsupported or untrusted checkpoint schema")
        if payload.get("kind") != CHECKPOINT_KIND:
            raise TrainingError("checkpoint.kind", "unsupported or untrusted checkpoint kind")
        if payload.get("model_class") != type(model).__name__:
            raise TrainingError("checkpoint.model_class", "model class mismatch")
        if payload.get("optimizer_class") != type(optimizer).__name__:
            raise TrainingError("checkpoint.optimizer_class", "optimizer class mismatch")
        if payload.get("model_architecture") != model.architecture():
            raise TrainingError("checkpoint.architecture", "model architecture mismatch")
        expected_compatibility = config.compatibility_dict()
        if payload.get("config_compatibility") != expected_compatibility:
            raise TrainingError("checkpoint.config", "training configuration mismatch")
        expected_data = _json_copy(data_identity)
        if payload.get("data_identity") != expected_data:
            raise TrainingError("checkpoint.data_identity", "data identity mismatch")
        if payload.get("context_length") != context_length:
            raise TrainingError("checkpoint.context_length", "window/context length mismatch")
        if payload.get("horizon") != HORIZON:
            raise TrainingError("checkpoint.horizon", "horizon mismatch")
        saved_interval = payload.get("eval_every")
        if not _is_int(saved_interval) or saved_interval < 1:
            raise TrainingError("checkpoint.eval_every", "missing or invalid saved evaluation interval")
        if eval_every_override is None:
            if config.eval_every != saved_interval:
                raise TrainingError(
                    "checkpoint.eval_every",
                    "evaluation interval mismatch; pass eval_every_override to confirm the saved interval",
                )
            selected_interval = int(saved_interval)
        else:
            if not _is_int(eval_every_override) or eval_every_override < 1:
                raise TrainingError("eval_every_override", "must be a positive integer")
            if eval_every_override != saved_interval:
                raise TrainingError("checkpoint.eval_every", "cannot change the saved selection interval")
            selected_interval = int(saved_interval)
        trainer = cls(
            model,
            optimizer,
            config=config,
            data_identity=expected_data,
            context_length=context_length,
            device=device,
            source_info=source_info,
        )
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        _validate_optimizer_binding(model, optimizer)
        _validate_optimizer_values(optimizer, config)
        trainer._restored = True
        trainer.updates_done = int(payload["updates_done"])
        trainer.samples_seen = int(payload["samples_seen"])
        trainer.batches_consumed = int(payload["batches_consumed"])
        trainer.sample_order = [str(value) for value in payload.get("sample_order", [])]
        trainer.batch_sizes = [int(value) for value in payload.get("batch_sizes", [])]
        trainer.records = list(payload.get("records", []))
        trainer.best_metric = payload.get("best_metric")
        trainer.best_update = payload.get("best_update")
        trainer.best_batches_consumed = payload.get("best_batches_consumed")
        trainer.best_samples_seen = payload.get("best_samples_seen")
        trainer.best_sample_order = [str(value) for value in payload.get("best_sample_order", [])]
        trainer.best_batch_sizes = [int(value) for value in payload.get("best_batch_sizes", [])]
        trainer.best_model_state = payload.get("best_model_state")
        trainer.best_optimizer_state = payload.get("best_optimizer_state")
        trainer.best_rng_state = payload.get("best_rng_state")
        trainer.best_python_random_state = payload.get("best_python_random_state")
        if payload.get("rng_state") is not None:
            torch.set_rng_state(payload["rng_state"])
        if payload.get("python_random_state") is not None:
            random.setstate(payload["python_random_state"])
        trainer.eval_every = selected_interval
        return trainer

    def _write_failure(
        self,
        run_dir: Path,
        error: BaseException,
        *,
        expected_updates: int | None = None,
    ) -> None:
        failure = {
            "error_type": type(error).__name__,
            "message": str(error),
            "updates_done": self.updates_done,
            "completed_updates": self.updates_done,
            "expected_updates": expected_updates,
            "batches_consumed": self.batches_consumed,
            "samples_seen": self.samples_seen,
            "config": self.config.as_dict(),
            "eval_every": self.eval_every,
            "context_length": self.context_length,
            "data_identity": self.data_identity,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (run_dir / "failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def fit(
        self,
        batches: Iterable[Any],
        *,
        max_updates: int | None = None,
        dev_batches: Any = None,
        eval_every: int | None = None,
        batch_cursor: int | None = None,
        run_dir: str | os.PathLike[str] | None = None,
        eval_initial: bool = True,
    ) -> dict[str, Any]:
        """Train to an absolute update budget with global-grid dev selection.

        ``max_updates`` is an absolute total, not an additional count. If the
        batch stream ends before that target, C2 v2 raises a short-budget error
        and records completed/expected updates. The iterator is never cycled
        automatically. A paused end point is a diagnostic evaluation only; only
        updates on the pre-specified global ``eval_every`` grid participate in
        best selection. Step 0 may be recorded as a diagnostic but never selects
        a best checkpoint. The saved evaluation interval must be kept on resume,
        including when overriding the config at load time. Increasing the final
        target while supplying enough remaining batches is supported.
        """

        require_torch()
        target_updates = self.config.max_updates if max_updates is None else max_updates
        if not _is_int(target_updates) or target_updates < 0:
            raise TrainingError("max_updates", "must be a non-negative integer")
        if target_updates < self.updates_done:
            raise TrainingError("max_updates", "must be at least updates_done")
        saved_interval = self.eval_every
        if eval_every is None:
            interval = saved_interval
        else:
            if not _is_int(eval_every) or eval_every < 1:
                raise TrainingError("eval_every", "must be a positive integer")
            if not self._restored and self.updates_done == 0 and not self.records:
                # A fresh run may explicitly choose its schedule interval; the
                # actual interval is stored in every checkpoint.
                self.eval_every = eval_every
                interval = eval_every
            elif eval_every != saved_interval:
                raise TrainingError(
                    "eval_every",
                    "cannot change the saved evaluation interval after training; "
                    "keep the saved selection interval",
                )
            else:
                interval = eval_every
        cursor = self.batches_consumed if batch_cursor is None else batch_cursor
        if not _is_int(cursor) or cursor < 0:
            raise TrainingError("batch_cursor", "must be a non-negative integer")
        if batch_cursor is not None and cursor != self.batches_consumed:
            raise TrainingError("batch_cursor", "must equal the trainer's saved batches_consumed")
        if dev_batches is not None and not _single_batch_like(dev_batches):
            dev_sequence: Any = list(dev_batches)
        else:
            dev_sequence = dev_batches
        run_path: Path | None = None
        if run_dir is not None:
            run_path = Path(run_dir)
            if run_path.exists():
                raise TrainingError("run_dir", "refusing to overwrite an existing run directory")
            run_path.mkdir(parents=True)
        dev_evaluations: list[dict[str, Any]] = []
        latest_path: Path | None = None
        best_path: Path | None = None
        iterator = iter(batches)
        try:
            if self.updates_done < target_updates:
                for _ in range(cursor):
                    try:
                        next(iterator)
                    except StopIteration as error:
                        raise TrainingError("batch_cursor", "batch iterator ended before cursor") from error

            def evaluate_at(update: int, *, selection: bool) -> None:
                nonlocal best_path, latest_path
                if dev_sequence is None:
                    return
                metrics = self.evaluate(dev_sequence)
                entry = {"update": update, **metrics, "selection": bool(selection)}
                dev_evaluations.append(entry)
                if selection:
                    improved = self.consider_best(metrics["mse"], update=update)
                    if run_path is not None and improved:
                        best_path = self.save_checkpoint(
                            run_path / "best.pt",
                            selector="best",
                            overwrite=True,
                        )
                if run_path is not None:
                    latest_path = self.save_checkpoint(
                        run_path / "latest.pt",
                        selector="current",
                        overwrite=True,
                    )

            if dev_sequence is not None and self.updates_done == 0 and eval_initial:
                evaluate_at(0, selection=False)
            while self.updates_done < target_updates:
                try:
                    batch = next(iterator)
                except StopIteration:
                    raise TrainingError(
                        "max_updates",
                        f"batch iterator ended after {self.updates_done} completed updates; "
                        f"expected {target_updates}",
                    ) from None
                self.train_step(batch)
                if dev_sequence is not None and self.updates_done % interval == 0:
                    evaluate_at(self.updates_done, selection=True)
            if dev_sequence is not None and (
                not dev_evaluations or dev_evaluations[-1]["update"] != self.updates_done
            ):
                evaluate_at(self.updates_done, selection=False)
            if run_path is not None:
                latest_path = self.save_checkpoint(
                    run_path / "latest.pt",
                    selector="current",
                    overwrite=True,
                )
                if self.best_metric is not None:
                    best_path = self.save_checkpoint(
                        run_path / "best.pt",
                        selector="best",
                        overwrite=True,
                    )
        except Exception as error:
            if run_path is not None:
                self._write_failure(run_path, error, expected_updates=target_updates)
            raise
        return {
            "updates_done": self.updates_done,
            "samples_seen": self.samples_seen,
            "batches_consumed": self.batches_consumed,
            "best_metric": self.best_metric,
            "best_update": self.best_update,
            "dev_evaluations": dev_evaluations,
            "eval_every": interval,
            "latest": str(latest_path) if latest_path is not None else None,
            "best": str(best_path) if best_path is not None else None,
            "run_dir": str(run_path) if run_path is not None else None,
        }


__all__ = [
    "CHECKPOINT_KIND",
    "CHECKPOINT_SCHEMA",
    "TrainConfig",
    "Trainer",
    "TrainingError",
    "make_batches",
    "make_model",
    "make_optimizer",
    "seed_training",
]
