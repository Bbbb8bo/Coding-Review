"""C4b-3 independent paired pilot trainer and traceable checkpoints.

The trainer is separate from the C2 CPU Trainer and the C4a reviewed-weight
loader. It reuses the upstream ConvLSTM/model contract and the verified C4b
gradient-accumulation helper, while keeping a pilot-specific device, sampler,
selection, extension and checkpoint contract. It never accesses pilot_check or
formal-test data.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from temporal_review import evaluation
from temporal_review import pilot_data
from temporal_review import pilot_loss
from temporal_review.c4b_calibration import (
    CalibrationError,
    DeviceRuntime,
    _check_model_optimizer_finite,
    accumulate_update,
    state_digest,
)
from temporal_review.trainer import make_model


PILOT_CHECKPOINT_SCHEMA = "c4b3-pilot-checkpoint-v1"
PILOT_CHECKPOINT_KIND = "c4b3-pilot-window-checkpoint"
PILOT_RUN_SCHEMA = "c4b3-pilot-run-v1"
PILOT_WINDOW_SCHEMA = "c4b3-pilot-window-v1"
PILOT_FAILURE_SCHEMA = "c4b3-pilot-failure-v1"
PILOT_EXTENSION_SCHEMA = "c4b3-pilot-extension-v1"
DEFAULT_EVAL_EVERY = 150
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_WEIGHT_DECAY = 0.01
EXTENSION_THRESHOLD = 0.05
EXTENSION_DENOMINATOR_FLOOR = 1e-12
INITIAL_TARGET_UPDATES = 1500
EXTENSION_TARGET_UPDATES = 3000
EXTENSION_CHECK_BASE = 1200
EXTENSION_CHECK_END = 1500
BUDGET_CHECK_BASE = 2700
BUDGET_CHECK_END = 3000
REAL_TRAIN_GROUPS = 1024
REAL_DEV_GROUPS = 128
REAL_TRAIN_BASE_SEED = 1101
REAL_DEV_BASE_SEED = 1102
VALID_SMOKE_KINDS = ("fixture", "cpu", "gpu", "pilot")
LEGACY_HISTORY_PREFIX_SCHEMA = "c4c-bce-legacy-mse-prefix-v1"
LEGACY_HISTORY_PREFIX_FORMAT = "v1.0-mse"


class PilotTrainingError(RuntimeError):
    def __init__(self, field: str, problem: str, *, stage: str = "") -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem
        self.stage = stage


@dataclass(frozen=True)
class PilotTrainingConfig:
    mechanism: str
    fixture: bool
    physical_batch: int
    target_updates: int
    eval_every: int = DEFAULT_EVAL_EVERY
    training_seed: int = pilot_data.TRAINING_SEED
    learning_rate: float = DEFAULT_LEARNING_RATE
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    effective_batch: int = pilot_data.EFFECTIVE_BATCH
    device: str = "cpu"
    destination: int = 1500
    smoke_kind: str | None = None
    train_loss: str = "mse"

    @property
    def protocol_version(self) -> str:
        try:
            return pilot_loss.protocol_version(self.train_loss)
        except Exception:
            return "invalid"

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["protocol_version"] = self.protocol_version
        return payload


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def backend_info() -> dict[str, Any]:
    return {
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_enabled": False,
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul")
        else None,
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)
        if hasattr(torch.backends, "cudnn") else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision()
        if hasattr(torch, "get_float32_matmul_precision") else None,
        "torch_num_threads": torch.get_num_threads(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def configure_backend(*, num_threads: int = 1) -> None:
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _rng_snapshot() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": (
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available() else None
        ),
    }


def _restore_rng(snapshot: Mapping[str, Any]) -> None:
    random.setstate(snapshot["python"])
    torch.set_rng_state(snapshot["torch_cpu"])
    if snapshot.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state for state in snapshot["torch_cuda"]])


def group_equal_metric(
    sample_errors: Mapping[str, float],
    group_members: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Per-sample error -> equal member mean -> equal group mean."""

    if not group_members:
        raise PilotTrainingError("groups", "no complete dev groups")
    group_values: dict[str, float] = []
    used: set[str] = set()
    for group_id, members in group_members.items():
        if not members:
            raise PilotTrainingError("groups", f"group {group_id!r} has no members")
        member_ids = list(members)
        if len(set(member_ids)) != len(member_ids):
            raise PilotTrainingError("groups", f"group {group_id!r} has duplicate members")
        values = []
        for sample_id in member_ids:
            if sample_id not in sample_errors:
                raise PilotTrainingError("samples", f"group {group_id!r} is missing {sample_id!r}")
            value = float(sample_errors[sample_id])
            if not math.isfinite(value):
                raise PilotTrainingError("samples", f"non-finite sample error for {sample_id!r}")
            values.append(value)
            used.add(sample_id)
        group_values.append(float(np.mean(values)))
    if len(used) != len(sample_errors):
        raise PilotTrainingError("samples", "sample errors are not fully covered by dev groups")
    return {
        "metric": float(np.mean(group_values)),
        "group_count": len(group_values),
        "sample_count": len(used),
        "group_values": group_values,
    }


def _finite_decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise PilotTrainingError(name, "must be a finite number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise PilotTrainingError(name, "must be a finite number") from error
    if not result.is_finite():
        raise PilotTrainingError(name, "must be a finite number")
    return result


def extension_ratio(mse_1200: float, mse_1500: float) -> dict[str, Any]:
    """Compare the drop with Decimal(str(value)); the threshold is also exact."""

    base = _finite_decimal(mse_1200, "mse_1200")
    end = _finite_decimal(mse_1500, "mse_1500")
    floor = Decimal(str(EXTENSION_DENOMINATOR_FLOOR))
    denominator = max(base, floor)
    delta = base - end
    threshold = Decimal(str(EXTENSION_THRESHOLD)) * denominator
    ratio = delta / denominator
    return {
        "mse_1200": float(base),
        "mse_1500": float(end),
        "denominator": float(denominator),
        "delta": float(delta),
        "threshold": float(threshold),
        "ratio": float(ratio),
        "ratio_decimal": str(ratio),
        "delta_decimal": str(delta),
        "threshold_decimal": str(threshold),
        "numeric_rule": "Decimal(str(value)); delta > 0.05 * max(base, 1e-12)",
        "need_extension": bool(delta > threshold),
    }


def extension_decision_from_histories(
    histories: Mapping[int, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for context in (2, 10):
        entries = list(histories.get(context, ()))
        by_update = {int(entry["update"]): entry for entry in entries}
        if 1200 not in by_update or 1500 not in by_update:
            raise PilotTrainingError("dev_history", f"T{context} lacks MSE1200 or MSE1500")
        basis = extension_ratio(by_update[1200]["dev_mse"], by_update[1500]["dev_mse"])
        windows[f"T{context}"] = basis
    need = any(item["need_extension"] for item in windows.values())
    return {
        "schema": PILOT_EXTENSION_SCHEMA,
        "rule": (
            "any window with (MSE1200-MSE1500)/max(MSE1200,1e-12) strictly greater "
            "than 5% marks both windows for extension"
        ),
        "threshold": EXTENSION_THRESHOLD,
        "denominator_floor": EXTENSION_DENOMINATOR_FLOOR,
        "windows": windows,
        "need_extension": need,
        "both_windows_extend": need,
        "explicit_extension_required": True,
        "automatic_extension_performed": False,
    }


def budget_limited_from_histories(
    histories: Mapping[int, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for context in (2, 10):
        by_update = {int(entry["update"]): entry for entry in histories.get(context, ())}
        if 2700 not in by_update or 3000 not in by_update:
            raise PilotTrainingError("dev_history", f"T{context} lacks MSE2700 or MSE3000")
        basis = extension_ratio(by_update[2700]["dev_mse"], by_update[3000]["dev_mse"])
        windows[f"T{context}"] = basis
    return {
        "schema": "c4b3-pilot-budget-limited-v1",
        "windows": windows,
        "still_improving": any(item["need_extension"] for item in windows.values()),
        "budget_limited": bool(any(item["need_extension"] for item in windows.values())),
    }


def evaluate_dev(
    model: Any,
    plan: pilot_data.PilotPlan,
    dataset: pilot_data.PilotDataset,
    *,
    context_length: int,
    device: DeviceRuntime,
    effective_batch: int,
    physical_batch: int,
) -> dict[str, Any]:
    """Full-dev no-grad evaluation with group-equal MSE and controls."""

    samples = sorted(plan.dev_samples(), key=lambda item: item.sample_id)
    if not samples:
        raise PilotTrainingError("dev", "plan has no dev samples")
    sample_by_id = {sample.sample_id: sample for sample in samples}
    group_members: dict[str, list[str]] = {}
    for sample in samples:
        group_members.setdefault(sample.group_id, []).append(sample.sample_id)
    per_sample = {"model": {}, "all_black": {}, "last_frame_copy": {}}
    per_step = {"model": [], "all_black": [], "last_frame_copy": []}
    input_devices: list[str] = []
    was_training = model.training
    model.eval()
    device.synchronize()
    start = time.perf_counter()
    try:
        with torch.no_grad():
            for batch_start in range(0, len(samples), effective_batch):
                batch_samples = samples[batch_start:batch_start + effective_batch]
                batch_ids = [sample.sample_id for sample in batch_samples]
                batch = dataset.batch(batch_ids, context_length, split="dev")
                prediction_chunks = []
                target_chunks = []
                history_chunks = []
                target_digest = batch["target_digest"]
                for start_index in range(0, len(batch_ids), physical_batch):
                    stop_index = min(start_index + physical_batch, len(batch_ids))
                    x = batch["x"][start_index:stop_index].to(device.torch_device)
                    y = batch["y"][start_index:stop_index].to(device.torch_device)
                    input_devices.append(str(x.device))
                    prediction = model(x)
                    if not bool(torch.isfinite(prediction).all()):
                        raise PilotTrainingError("dev_nonfinite", "dev prediction is not finite", stage="dev")
                    prediction_chunks.append(prediction.detach().cpu().numpy())
                    target_chunks.append(y.detach().cpu().numpy())
                    history = batch["x"][start_index:stop_index]
                    history_chunks.append(history.detach().cpu().numpy())
                predictions = np.concatenate(prediction_chunks, axis=0)
                targets = np.concatenate(target_chunks, axis=0)
                histories = np.concatenate(history_chunks, axis=0)
                last = np.repeat(histories[:, -1:, :, :, :], 10, axis=1)
                all_black = np.zeros_like(targets)
                scores = evaluation.score_predictions(predictions, targets)
                black_scores = evaluation.score_predictions(all_black, targets)
                last_scores = evaluation.score_predictions(last, targets)
                model_sample = scores.mse.mean(axis=1)
                black_sample = black_scores.mse.mean(axis=1)
                last_sample = last_scores.mse.mean(axis=1)
                for index, sample_id in enumerate(batch_ids):
                    per_sample["model"][sample_id] = float(model_sample[index])
                    per_sample["all_black"][sample_id] = float(black_sample[index])
                    per_sample["last_frame_copy"][sample_id] = float(last_sample[index])
                per_step["model"].append(scores.mse)
                per_step["all_black"].append(black_scores.mse)
                per_step["last_frame_copy"].append(last_scores.mse)
        device.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed):
            raise PilotTrainingError("dev", "dev timing is not finite")
    finally:
        model.train(was_training)

    def group_values(values: Mapping[str, float]) -> float:
        return group_equal_metric(values, group_members)["metric"]

    def step_group_values(blocks: Sequence[np.ndarray]) -> list[float]:
        joined = np.concatenate(blocks, axis=0)
        result = []
        for horizon in range(joined.shape[1]):
            values = {
                sample_id: float(joined[index, horizon])
                for index, sample_id in enumerate(sample_by_id)
            }
            result.append(group_values(values))
        return result

    main_metric = group_equal_metric(per_sample["model"], group_members)
    all_black_metric = group_equal_metric(per_sample["all_black"], group_members)
    last_metric = group_equal_metric(per_sample["last_frame_copy"], group_members)
    main_steps = step_group_values(per_step["model"])
    black_steps = step_group_values(per_step["all_black"])
    last_steps = step_group_values(per_step["last_frame_copy"])
    del target_digest
    return {
        "dev_mse": main_metric["metric"],
        "sample_count": main_metric["sample_count"],
        "group_count": main_metric["group_count"],
        "group_equal": True,
        "per_step_mse": main_steps,
        "all_black": {
            "dev_mse": all_black_metric["metric"],
            "per_step_mse": black_steps,
            "sample_count": all_black_metric["sample_count"],
            "group_count": all_black_metric["group_count"],
        },
        "last_frame_copy": {
            "dev_mse": last_metric["metric"],
            "per_step_mse": last_steps,
            "sample_count": last_metric["sample_count"],
            "group_count": last_metric["group_count"],
        },
        "seconds": elapsed,
        "device": device.describe(),
        "input_devices": sorted(set(input_devices)),
        "parameter_devices": _text_devices([parameter.device for parameter in model.parameters()]),
        "buffer_devices": _text_devices([buffer.device for buffer in model.buffers()]),
        "note": "full dev eval; group-equal; controls are diagnostic and do not select weights",
    }


def _data_identity(plan: pilot_data.PilotPlan) -> dict[str, Any]:
    return {
        "mechanism": plan.mechanism,
        "fixture": plan.fixture,
        "train_groups": plan.train_groups,
        "dev_groups": plan.dev_groups,
        "train_base_seed": plan.train_base_seed,
        "dev_base_seed": plan.dev_base_seed,
        "training_seed": plan.training_seed,
        "plan_sha256": plan.plan_sha256,
        "split_sha256": plan.split_sha256,
        "schedule_sha256": plan.schedule_sha256,
        "schedule_algorithm": pilot_data.SCHEDULE_ALGORITHM,
        "record_type": plan.record_type,
    }


def _default_optimizer(model: Any, config: PilotTrainingConfig) -> Any:
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )


def _text_devices(devices: Sequence[torch.device]) -> list[str]:
    return sorted({str(device) for device in devices})


def _resolve_runtime_device(runtime: DeviceRuntime) -> None:
    """Use the runtime's selected CUDA index in all placement checks."""
    target = runtime.torch_device
    if target.type == "cuda" and target.index is None:
        if runtime.index is None:
            raise PilotTrainingError("device", "missing CUDA device index", stage="device")
        runtime.torch_device = torch.device("cuda", runtime.index)


def _check_model_device(model: Any, target: torch.device) -> None:
    for name, parameter in model.named_parameters():
        if parameter.device != target:
            raise PilotTrainingError(
                "model_device",
                f"parameter {name!r} is on {parameter.device}, expected {target}",
                stage="device",
            )
    for name, buffer in model.named_buffers():
        if buffer.device != target:
            raise PilotTrainingError(
                "buffer_device",
                f"buffer {name!r} is on {buffer.device}, expected {target}",
                stage="device",
            )


def _check_optimizer_binding(model: Any, optimizer: Any) -> None:
    model_ids = {id(parameter) for parameter in model.parameters()}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group.get("params", ())
    }
    if optimizer_ids != model_ids:
        raise PilotTrainingError(
            "optimizer_binding",
            "optimizer parameters are not the exact model parameter objects",
            stage="device",
        )


def _check_optimizer_hyperparameters(optimizer: Any, config: PilotTrainingConfig) -> None:
    for index, group in enumerate(optimizer.param_groups):
        expected = {
            "lr": float(config.learning_rate),
            "weight_decay": float(config.weight_decay),
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "amsgrad": False,
            "maximize": False,
        }
        actual = {
            "lr": float(group.get("lr", float("nan"))),
            "weight_decay": float(group.get("weight_decay", float("nan"))),
            "betas": tuple(float(value) for value in group.get("betas", ())),
            "eps": float(group.get("eps", float("nan"))),
            "amsgrad": bool(group.get("amsgrad", False)),
            "maximize": bool(group.get("maximize", False)),
        }
        if actual != expected:
            raise PilotTrainingError(
                "optimizer_hyperparameters",
                f"param group {index} actual {actual!r} does not match {expected!r}",
                stage="resume",
            )


def _move_optimizer_state_to_device(optimizer: Any, target: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if not torch.is_tensor(value):
                continue
            if key == "step":
                continue
            if value.device != target:
                state[key] = value.to(target)


def _check_optimizer_state_devices(optimizer: Any, target: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            if key == "step":
                if (
                    value.ndim == 0
                    and value.device.type == "cpu"
                    and target.type in ("cuda", "cpu")
                ):
                    continue
                if value.device == target:
                    continue
                raise PilotTrainingError(
                    "optimizer_state_device",
                    f"optimizer step scalar is on {value.device}, expected CPU scalar or {target}",
                    stage="device",
                )
            if value.device != target:
                raise PilotTrainingError(
                    "optimizer_state_device",
                    f"optimizer state {key!r} is on {value.device}, expected {target}",
                    stage="device",
                )


def _loss_identity_from_config(config: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    has_loss = "train_loss" in config
    has_protocol = "protocol_version" in config
    if not has_loss and not has_protocol:
        return None
    if not has_loss or not has_protocol:
        raise PilotTrainingError("loss_identity", f"{label} has only one of train_loss/protocol_version", stage="resume")
    try:
        train_loss = pilot_loss.validate_train_loss(config.get("train_loss"))
    except Exception as error:
        raise PilotTrainingError("train_loss", f"{label}: {error}", stage="resume") from error
    expected_protocol = pilot_loss.protocol_version(train_loss)
    if config.get("protocol_version") != expected_protocol:
        raise PilotTrainingError(
            "protocol_version",
            f"{label} protocol_version={config.get('protocol_version')!r} does not match {train_loss!r}",
            stage="resume",
        )
    return train_loss, expected_protocol


def _loss_identity_from_top(record: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    has_loss = "train_loss" in record
    has_protocol = "protocol_version" in record
    if not has_loss and not has_protocol:
        return None
    if not has_loss or not has_protocol:
        raise PilotTrainingError("loss_identity", f"{label} has only one of train_loss/protocol_version", stage="resume")
    try:
        train_loss = pilot_loss.validate_train_loss(record.get("train_loss"))
    except Exception as error:
        raise PilotTrainingError("train_loss", f"{label}: {error}", stage="resume") from error
    expected_protocol = pilot_loss.protocol_version(train_loss)
    if record.get("protocol_version") != expected_protocol:
        raise PilotTrainingError(
            "protocol_version",
            f"{label} protocol_version={record.get('protocol_version')!r} does not match {train_loss!r}",
            stage="resume",
        )
    return train_loss, expected_protocol


def _checkpoint_loss_identity(payload: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    """Resolve a checkpoint's loss identity, allowing only legacy v1.0 MSE.

    The presence of loss fields in identity or at the checkpoint top level is
    the marker of a new-format record.  A new record must also carry the same
    fields in config.  A record with no new markers is legacy only when its
    config is absent or explicitly v1.0 MSE.
    """

    top = _loss_identity_from_top(payload, label=f"{label} top")
    identity = _loss_identity_from_top(payload.get("identity", {}), label=f"{label} identity")
    config = _loss_identity_from_config(payload.get("config", {}), label=f"{label} config")
    history_is_new = _history_has_new_loss_marker(payload.get("train_history"))
    has_legacy_prefix = payload.get("legacy_history_prefix") is not None
    if has_legacy_prefix:
        prefix = payload["legacy_history_prefix"]
        context = payload.get("identity", {})
        for field in ("window", "mechanism"):
            if not isinstance(prefix, Mapping) or prefix.get(field) != context.get(field):
                raise PilotTrainingError(
                    "legacy_history_prefix",
                    f"{label} legacy prefix {field} disagrees with checkpoint identity",
                    stage="extension" if label.startswith("source ") else "resume",
                )
    if top is None and identity is None and not history_is_new and not has_legacy_prefix:
        if config is not None and config != ("mse", "v1.0"):
            raise PilotTrainingError(
                "loss_identity",
                f"{label} legacy checkpoint config cannot carry {config!r}",
                stage="resume",
            )
        return None
    if top is None or identity is None or config is None:
        raise PilotTrainingError(
            "loss_identity",
            f"{label} new-format checkpoint is missing train_loss/protocol_version in top, identity or config",
            stage="resume",
        )
    if not (top == identity == config):
        raise PilotTrainingError(
            "loss_identity",
            f"{label} checkpoint loss identities disagree: top={top!r}, identity={identity!r}, config={config!r}",
            stage="resume",
        )
    return top


def _run_loss_identity(manifest: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    top = _loss_identity_from_top(manifest, label=f"{label} top")
    config = _loss_identity_from_config(manifest.get("config", {}), label=f"{label} config")
    if top is None:
        if config is not None and config != ("mse", "v1.0"):
            raise PilotTrainingError("loss_identity", f"{label} legacy config cannot carry {config!r}", stage="extension")
        return None
    if config is None or top != config:
        raise PilotTrainingError("loss_identity", f"{label} top/config loss identities disagree", stage="extension")
    return top


def _window_loss_identity(record: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    top = _loss_identity_from_top(record, label=f"{label} top")
    config = _loss_identity_from_config(record.get("config", {}), label=f"{label} config")
    if top is None:
        if config is not None and config != ("mse", "v1.0"):
            raise PilotTrainingError("loss_identity", f"{label} legacy config cannot carry {config!r}", stage="extension")
        return config
    if config is not None and config != top:
        raise PilotTrainingError("loss_identity", f"{label} top/config loss identities disagree", stage="extension")
    return top


NEW_TRAIN_RECORD_FIELDS = (
    "train_loss",
    "protocol_version",
    "loss_name",
    "loss_definition",
    "loss",
    "train_mse",
)
NEW_TRAIN_RECORD_MARKERS = (
    "train_loss",
    "protocol_version",
    "loss_name",
    "loss_definition",
    "train_mse",
)


def _train_record_loss_identity(record: Mapping[str, Any], *, label: str) -> tuple[str, str] | None:
    return _loss_identity_from_top(record, label=label)


def _record_has_new_loss_marker(record: Mapping[str, Any]) -> bool:
    return any(field in record for field in NEW_TRAIN_RECORD_MARKERS)


def _history_has_new_loss_marker(history: Any) -> bool:
    if not isinstance(history, list):
        return False
    return any(
        isinstance(record, Mapping) and _record_has_new_loss_marker(record)
        for record in history
    )


def _history_records_sha256(history: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        list(history),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _build_legacy_prefix(
    history: Sequence[Mapping[str, Any]],
    *,
    source_checkpoint_sha256: str,
    source_updates_done: int,
    source_run_id: str | None,
    mechanism: str,
    window: str,
) -> dict[str, Any]:
    return {
        "schema": LEGACY_HISTORY_PREFIX_SCHEMA,
        "format": LEGACY_HISTORY_PREFIX_FORMAT,
        "count": len(history),
        "updates_done": len(history),
        "records_sha256": _history_records_sha256(history),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_updates_done": int(source_updates_done),
        "source_run_id": source_run_id,
        "mechanism": mechanism,
        "window": window,
    }


def _validate_legacy_prefix_metadata(
    prefix: Any,
    *,
    expected_updates: int,
    label: str,
    stage: str,
) -> Mapping[str, Any]:
    if not isinstance(prefix, Mapping):
        raise PilotTrainingError("legacy_history_prefix", f"{label} metadata must be a mapping", stage=stage)
    if prefix.get("schema") != LEGACY_HISTORY_PREFIX_SCHEMA or prefix.get("format") != LEGACY_HISTORY_PREFIX_FORMAT:
        raise PilotTrainingError("legacy_history_prefix", f"{label} schema/format is not the v1.0 MSE prefix", stage=stage)
    count = prefix.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise PilotTrainingError("legacy_history_prefix", f"{label} count must be a positive integer", stage=stage)
    if any(
        type(prefix.get(field)) is not int or prefix[field] != count
        for field in ("updates_done", "source_updates_done")
    ):
        raise PilotTrainingError("legacy_history_prefix", f"{label} count/updates metadata disagree", stage=stage)
    if count > int(expected_updates):
        raise PilotTrainingError("legacy_history_prefix", f"{label} prefix is longer than its history", stage=stage)
    for field in ("records_sha256", "source_checkpoint_sha256"):
        value = prefix.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise PilotTrainingError("legacy_history_prefix", f"{label} {field} is not a SHA-256", stage=stage)
    if prefix.get("mechanism") not in pilot_data.MECHANISMS:
        raise PilotTrainingError("legacy_history_prefix", f"{label} mechanism is invalid", stage=stage)
    if not isinstance(prefix.get("window"), str) or prefix.get("window") not in ("T2", "T10"):
        raise PilotTrainingError("legacy_history_prefix", f"{label} window is invalid", stage=stage)
    if prefix.get("source_run_id") is not None and not isinstance(prefix.get("source_run_id"), str):
        raise PilotTrainingError("legacy_history_prefix", f"{label} source_run_id is invalid", stage=stage)
    return prefix


def _finite_nonnegative_number(value: Any, *, label: str, stage: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PilotTrainingError("train_history", f"{label} must be a finite non-negative number", stage=stage)
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise PilotTrainingError("train_history", f"{label} must be a finite non-negative number", stage=stage)
    return number


def _validate_train_record(
    record: Any,
    *,
    expected_loss: tuple[str, str],
    label: str,
    stage: str,
) -> None:
    if not isinstance(record, Mapping):
        raise PilotTrainingError("train_history", f"{label} must be a mapping", stage=stage)
    for field in NEW_TRAIN_RECORD_FIELDS:
        if field not in record:
            raise PilotTrainingError("train_history", f"{label} is missing {field}", stage=stage)
    try:
        train_loss = pilot_loss.validate_train_loss(record.get("train_loss"))
    except Exception as error:
        raise PilotTrainingError("train_history", f"{label}: {error}", stage=stage) from error
    expected_name, expected_protocol = expected_loss
    if train_loss != expected_name:
        raise PilotTrainingError(
            "train_history",
            f"{label} train_loss={train_loss!r} does not match checkpoint/config {expected_name!r}",
            stage=stage,
        )
    if record.get("protocol_version") != expected_protocol:
        raise PilotTrainingError(
            "train_history",
            f"{label} protocol_version={record.get('protocol_version')!r} does not match {expected_protocol!r}",
            stage=stage,
        )
    if record.get("loss_name") != expected_name:
        raise PilotTrainingError(
            "train_history",
            f"{label} loss_name={record.get('loss_name')!r} does not match {expected_name!r}",
            stage=stage,
        )
    expected_definition = pilot_loss.loss_definition(expected_name)
    if record.get("loss_definition") != expected_definition:
        raise PilotTrainingError(
            "train_history",
            f"{label} loss_definition does not match {expected_name!r}",
            stage=stage,
        )
    _finite_nonnegative_number(record.get("loss"), label=f"{label} loss", stage=stage)
    _finite_nonnegative_number(record.get("train_mse"), label=f"{label} train_mse", stage=stage)


def _validate_train_history_records(
    history: Any,
    *,
    expected_updates: int,
    expected_loss: tuple[str, str] | None,
    label: str,
    stage: str,
    allow_missing_legacy: bool = False,
    legacy_prefix: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Validate one embedded train_history against its own update count.

    New-format records carry the six loss/numeric fields.  A checkpoint is
    legacy only when its outer markers and every record are old-format; an
    old record that already has a new marker is never downgraded.  A new-format
    output may carry a validated v1.0-MSE prefix explicitly identified by its
    source/range/digest; only that prefix may use old records, and every later
    record is still checked strictly as new format.
    """

    new_format = expected_loss is not None
    if history is None:
        if new_format or not allow_missing_legacy:
            raise PilotTrainingError("train_history", f"{label} is missing embedded train_history", stage=stage)
        return []
    if not isinstance(history, list):
        raise PilotTrainingError("train_history", f"{label} must be a list", stage=stage)
    if len(history) != int(expected_updates):
        raise PilotTrainingError(
            "train_history",
            f"{label} has {len(history)} records, expected {expected_updates} for its updates_done",
            stage=stage,
        )
    prefix_count = 0
    if new_format and legacy_prefix is not None:
        _validate_legacy_prefix_metadata(
            legacy_prefix,
            expected_updates=int(expected_updates),
            label=f"{label} legacy prefix",
            stage=stage,
        )
        if expected_loss != ("mse", "v1.0"):
            raise PilotTrainingError(
                "legacy_history_prefix",
                f"{label} legacy prefix is only valid for train_loss='mse'",
                stage=stage,
            )
        prefix_count = int(legacy_prefix["count"])
        expected_records = history[:prefix_count]
        if _history_records_sha256(expected_records) != legacy_prefix.get("records_sha256"):
            raise PilotTrainingError(
                "legacy_history_prefix",
                f"{label} legacy prefix digest does not match its records",
                stage=stage,
            )
    elif not new_format and legacy_prefix is not None:
        raise PilotTrainingError("legacy_history_prefix", f"{label} legacy checkpoint cannot carry a prefix marker", stage=stage)
    for index, record in enumerate(history, 1):
        record_label = f"{label} record {index}"
        if not isinstance(record, Mapping):
            raise PilotTrainingError("train_history", f"{record_label} must be a mapping", stage=stage)
        update = record.get("update")
        if isinstance(update, bool) or not isinstance(update, int) or update != index:
            raise PilotTrainingError(
                "train_history",
                f"{record_label} update index is {update!r}, expected {index}",
                stage=stage,
            )
        if new_format and index > prefix_count:
            _validate_train_record(record, expected_loss=expected_loss, label=record_label, stage=stage)
        else:
            if _record_has_new_loss_marker(record):
                raise PilotTrainingError(
                    "train_history",
                    f"{record_label} is marked new-format but in the legacy prefix or legacy checkpoint",
                    stage=stage,
                )
    return [dict(record) for record in history]


def _validate_best_history_prefix(
    best_history: Any,
    latest_history: Any,
    *,
    best_update: int,
    latest_updates: int,
    label: str,
    stage: str,
) -> None:
    if best_history is None:
        return
    if best_update > latest_updates:
        raise PilotTrainingError(
            "train_history",
            f"{label} best update {best_update} exceeds latest updates {latest_updates}",
            stage=stage,
        )
    if not isinstance(latest_history, list) or len(latest_history) != latest_updates:
        raise PilotTrainingError("train_history", f"{label} latest history cannot cover best", stage=stage)
    if best_history != latest_history[:best_update]:
        raise PilotTrainingError(
            "train_history",
            f"{label} best embedded records do not match the same window's saved history",
            stage=stage,
        )


def _configured_loss_identity(config: PilotTrainingConfig) -> tuple[str, str]:
    try:
        train_loss = pilot_loss.validate_train_loss(config.train_loss)
    except Exception as error:
        raise PilotTrainingError("train_loss", str(error), stage="plan") from error
    return train_loss, pilot_loss.protocol_version(train_loss)


def _checkpoint_identity(
    plan: pilot_data.PilotPlan,
    context_length: int,
    config: PilotTrainingConfig,
    window_name: str,
    *,
    smoke_kind: str,
    record_type: str,
) -> dict[str, Any]:
    loss_identity = _configured_loss_identity(config)
    return {
        "mechanism": plan.mechanism,
        "window": window_name,
        "context_length": context_length,
        "fixture": plan.fixture,
        "smoke_kind": smoke_kind,
        "record_type": record_type,
        "training_seed": config.training_seed,
        "effective_batch": config.effective_batch,
        "plan_sha256": plan.plan_sha256,
        "split_sha256": plan.split_sha256,
        "schedule_sha256": plan.schedule_sha256,
        "train_loss": loss_identity[0],
        "protocol_version": loss_identity[1],
    }


def _best_payload(
    *,
    metric: float,
    update: int,
    relative_path: str,
    sha256: str,
) -> dict[str, Any]:
    return {
        "metric": float(metric),
        "update": int(update),
        "relative_path": relative_path,
        "sha256": sha256,
    }


def _effective_smoke_kind(plan: pilot_data.PilotPlan, config: PilotTrainingConfig) -> str:
    kind = config.smoke_kind
    if kind is None:
        kind = "fixture" if plan.fixture else "pilot"
    if kind not in VALID_SMOKE_KINDS:
        raise PilotTrainingError("smoke_kind", f"must be one of {VALID_SMOKE_KINDS}")
    if not plan.fixture and kind != "pilot":
        raise PilotTrainingError("smoke_kind", "real pilot runs require smoke_kind='pilot'")
    if plan.fixture and kind == "pilot":
        raise PilotTrainingError("smoke_kind", "fixture plans require a fixture/cpu/gpu smoke kind")
    return kind


def _run_record_type(plan: pilot_data.PilotPlan, smoke_kind: str) -> str:
    if plan.fixture and smoke_kind in ("cpu", "gpu"):
        return f"pilot_{smoke_kind}_smoke_run"
    return plan.record_type


def _validate_config_contract(
    plan: pilot_data.PilotPlan,
    config: PilotTrainingConfig,
    *,
    extension: bool | None = None,
) -> str:
    """Validate plan/config and return the effective smoke kind.

    ``extension=None`` accepts either the initial or extension update target
    (used for direct window construction/tests); ``run_pilot`` passes False for
    an initial run and True for explicit extension. Non-fixture runs are bound
    to the frozen pilot protocol; fixture runs retain targeted custom values.
    """

    try:
        pilot_data.verify_plan(plan)
    except Exception as error:
        raise PilotTrainingError("plan", str(error), stage="plan") from error
    try:
        pilot_loss.validate_train_loss(config.train_loss)
    except Exception as error:
        raise PilotTrainingError("train_loss", str(error), stage="plan") from error
    if plan.mechanism not in pilot_data.MECHANISMS:
        raise PilotTrainingError("mechanism", "plan mechanism is not supported", stage="plan")
    if plan.mechanism != config.mechanism:
        raise PilotTrainingError("mechanism", "plan and config mechanisms differ", stage="plan")
    if plan.fixture != config.fixture:
        raise PilotTrainingError("fixture", "plan and config fixture flags differ", stage="plan")
    if plan.effective_batch != config.effective_batch:
        raise PilotTrainingError("effective_batch", "plan and config effective batches differ", stage="plan")
    if config.training_seed != pilot_data.TRAINING_SEED:
        raise PilotTrainingError("training_seed", "training seed must be 2024", stage="plan")
    if plan.training_seed != config.training_seed:
        raise PilotTrainingError("training_seed", "plan and config training seeds differ", stage="plan")
    if config.effective_batch != pilot_data.EFFECTIVE_BATCH:
        raise PilotTrainingError("effective_batch", "effective batch must be 8", stage="plan")
    if type(config.physical_batch) is not int or not 1 <= config.physical_batch <= 8:
        raise PilotTrainingError("physical_batch", "must be an integer in 1..8", stage="plan")
    if type(config.target_updates) is not int or config.target_updates < 1:
        raise PilotTrainingError("target_updates", "must be a positive integer", stage="plan")
    if type(config.eval_every) is not int or config.eval_every < 1:
        raise PilotTrainingError("eval_every", "must be a positive integer", stage="plan")
    smoke_kind = _effective_smoke_kind(plan, config)
    if plan.fixture:
        if smoke_kind == "cpu" and config.device != "cpu":
            raise PilotTrainingError("device", "cpu-smoke requires device='cpu'", stage="plan")
        if smoke_kind == "gpu" and config.device != "cuda":
            raise PilotTrainingError("device", "gpu-smoke requires device='cuda'", stage="plan")
        if smoke_kind == "fixture" and config.device not in ("cpu", "cuda"):
            raise PilotTrainingError("device", "fixture device must be cpu or cuda", stage="plan")
        return smoke_kind
    if plan.record_type != "pilot_plan":
        raise PilotTrainingError("record_type", "real pilot plan must use record_type pilot_plan", stage="plan")
    if plan.train_groups != REAL_TRAIN_GROUPS or plan.dev_groups != REAL_DEV_GROUPS:
        raise PilotTrainingError("plan_sizes", "real pilot requires 1024 train and 128 dev groups", stage="plan")
    if plan.train_base_seed != REAL_TRAIN_BASE_SEED or plan.dev_base_seed != REAL_DEV_BASE_SEED:
        raise PilotTrainingError("plan_seeds", "real pilot requires base seeds 1101/1102", stage="plan")
    if plan.planned_updates != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("plan_updates", "real pilot plan must plan 1500 updates", stage="plan")
    if config.device != "cuda":
        raise PilotTrainingError("device", "real pilot training requires device='cuda'", stage="plan")
    if smoke_kind != "pilot":
        raise PilotTrainingError("smoke_kind", "real pilot training requires smoke_kind='pilot'", stage="plan")
    if config.learning_rate != DEFAULT_LEARNING_RATE or config.weight_decay != DEFAULT_WEIGHT_DECAY:
        raise PilotTrainingError("optimizer", "real pilot requires AdamW lr=0.001 and weight_decay=0.01", stage="plan")
    if config.eval_every != DEFAULT_EVAL_EVERY:
        raise PilotTrainingError("eval_every", "real pilot requires dev every 150 updates", stage="plan")
    allowed_targets = (
        (INITIAL_TARGET_UPDATES,) if extension is False
        else (EXTENSION_TARGET_UPDATES,) if extension is True
        else (INITIAL_TARGET_UPDATES, EXTENSION_TARGET_UPDATES)
    )
    if config.target_updates not in allowed_targets:
        raise PilotTrainingError(
            "target_updates",
            f"real pilot target must be one of {sorted(allowed_targets)} at this entry",
            stage="plan",
        )
    return smoke_kind


class PilotWindow:
    def __init__(
        self,
        plan: pilot_data.PilotPlan,
        context_length: int,
        config: PilotTrainingConfig,
        dataset: pilot_data.PilotDataset,
        run_dir: str | Path,
        *,
        window_name: str | None = None,
        model_factory: Callable[..., Any] | None = None,
        optimizer_factory: Callable[[Any, PilotTrainingConfig], Any] | None = None,
        device: DeviceRuntime | None = None,
        source_checkpoint: str | Path | None = None,
        source_best: Mapping[str, Any] | None = None,
        source_run_id: str | None = None,
    ) -> None:
        if context_length not in (2, 10):
            raise PilotTrainingError("context_length", "must be 2 or 10")
        configure_backend()
        self.plan = plan
        self.context_length = int(context_length)
        self.dataset = dataset
        self.schedule = pilot_data.PilotSchedule(plan)
        smoke_kind = _validate_config_contract(plan, config, extension=None)
        self.smoke_kind = smoke_kind
        self.config = replace(config, smoke_kind=smoke_kind)
        self.record_type = _run_record_type(plan, smoke_kind)
        self.run_dir = Path(run_dir)
        self.window_name = window_name or f"T{context_length}"
        self.window_dir = self.run_dir / "windows" / self.window_name
        self.window_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or DeviceRuntime(self.config.device)
        _resolve_runtime_device(self.device)
        self.meta = self.device.torch_device.type == "meta"
        self.model_factory = model_factory or make_model
        self.optimizer_factory = optimizer_factory or _default_optimizer
        self.initial_digest = ""
        self.updates_done = 0
        self.samples_seen = 0
        self.sample_order: list[str] = []
        self.batch_ids: list[str] = []
        self.batch_target_digests: list[str] = []
        self.train_history: list[dict[str, Any]] = []
        self.legacy_history_prefix: dict[str, Any] | None = None
        self.dev_history: list[dict[str, Any]] = []
        self.best_metric: float | None = None
        self.best_update: int | None = None
        self.best_relative_path: str | None = None
        self.best_sha256: str | None = None
        self.historical_best: dict[str, Any] | None = None
        self.source: dict[str, Any] | None = None
        self.save_history: list[dict[str, Any]] = []
        self.latest_saved_update: int | None = None
        self.train_wall_seconds = 0.0
        self.timing = {
            "data_prepare_seconds": 0.0,
            "transfer_seconds": 0.0,
            "update_seconds": 0.0,
            "sync_seconds": 0.0,
            "complete_dev_seconds": 0.0,
            "save_seconds": 0.0,
            "training_wall_seconds": 0.0,
        }
        self.run_id = self.run_dir.name
        self.checkpoint_path = self.window_dir / "latest.pt"
        self.best_path = self.window_dir / "best.pt"
        self.window_manifest_path = self.window_dir / "window.json"
        self.train_log_path = self.window_dir / "train_log.jsonl"
        self.dev_log_path = self.window_dir / "dev_log.jsonl"
        if source_checkpoint is not None:
            self._load_checkpoint(
                source_checkpoint,
                source_best=source_best,
                source_run_id=source_run_id,
            )
        else:
            seed_everything(self.config.training_seed)
            self.model = self.model_factory(seed=self.config.training_seed)
            self.model.to(self.device.torch_device)
            _check_model_device(self.model, self.device.torch_device)
            self.optimizer = self.optimizer_factory(self.model, self.config)
            _check_optimizer_binding(self.model, self.optimizer)
            _check_optimizer_hyperparameters(self.optimizer, self.config)
            _move_optimizer_state_to_device(self.optimizer, self.device.torch_device)
            _check_optimizer_state_devices(self.optimizer, self.device.torch_device)
            self.initial_digest = self._model_digest()
            if not self.meta:
                _check_model_optimizer_finite(self.model, self.optimizer, stage="init")

    def _model_digest(self) -> str:
        return "meta-device" if self.meta else state_digest(self.model)

    def _checkpoint_payload(self, *, selector: str) -> dict[str, Any]:
        if not self.meta:
            _check_model_optimizer_finite(self.model, self.optimizer, stage="checkpoint")
        consumed = self.schedule.consumed(self.updates_done)
        current_digest = self._model_digest()
        payload = {
            "schema": PILOT_CHECKPOINT_SCHEMA,
            "kind": PILOT_CHECKPOINT_KIND,
            "selector": selector,
            "identity": {
                **_checkpoint_identity(
                    self.plan,
                    self.context_length,
                    self.config,
                    self.window_name,
                    smoke_kind=self.smoke_kind,
                    record_type=self.record_type,
                ),
                "run_id": self.run_id,
            },
            "run_id": self.run_id,
            "record_type": self.record_type,
            "smoke_kind": self.smoke_kind,
            "train_loss": self.config.train_loss,
            "protocol_version": self.config.protocol_version,
            "plan_sha256": self.plan.plan_sha256,
            "data_identity": _data_identity(self.plan),
            "config": self.config.as_dict(),
            "device": self.device.describe(),
            "model_class": type(self.model).__name__,
            "optimizer_class": type(self.optimizer).__name__,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "updates_done": self.updates_done,
            "samples_seen": self.samples_seen,
            "sample_order": list(self.sample_order),
            "batch_ids": list(self.batch_ids),
            "batch_target_digests": list(self.batch_target_digests),
            "sampler": {
                "updates_done": self.updates_done,
                "sample_order": consumed["sample_order"],
                "batch_ids": consumed["batch_ids"],
                "batch_target_digests": consumed["batch_target_digests"],
                "schedule_sha256": self.plan.schedule_sha256,
                "schedule_algorithm": pilot_data.SCHEDULE_ALGORITHM,
            },
            "rng": _rng_snapshot(),
            "train_history": copy.deepcopy(self.train_history),
            "dev_history": copy.deepcopy(self.dev_history),
            "initial_digest": self.initial_digest,
            "current_digest": current_digest,
            "best_metric": self.best_metric,
            "best_update": self.best_update,
            "best": {
                "metadata": copy.deepcopy(self.historical_best),
                "relative_path": self.best_relative_path,
                "sha256": self.best_sha256,
            },
            "save_history": copy.deepcopy(self.save_history),
            "timing": copy.deepcopy(self.timing),
            "source": copy.deepcopy(self.source),
            "environment": pilot_data.environment_info(),
            "backend": backend_info(),
            "created_utc": _now(),
        }
        if self.legacy_history_prefix is not None:
            payload["legacy_history_prefix"] = copy.deepcopy(self.legacy_history_prefix)
        return payload

    def _load_checkpoint(
        self,
        path: str | Path,
        *,
        source_best: Mapping[str, Any] | None = None,
        source_run_id: str | None = None,
    ) -> None:
        source_path = Path(path)
        if not source_path.is_file():
            raise PilotTrainingError("checkpoint", f"missing checkpoint {source_path}", stage="resume")
        payload = torch.load(source_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise PilotTrainingError("checkpoint", "checkpoint payload must be a mapping", stage="resume")
        if payload.get("schema") != PILOT_CHECKPOINT_SCHEMA or payload.get("kind") != PILOT_CHECKPOINT_KIND:
            raise PilotTrainingError("checkpoint", "not a C4b-3 pilot checkpoint", stage="resume")
        identity = payload.get("identity", {})
        if identity.get("fixture") != self.plan.fixture:
            raise PilotTrainingError("fixture", "cannot resume a fixture checkpoint as a real pilot run", stage="resume")
        if identity.get("mechanism") != self.plan.mechanism:
            raise PilotTrainingError("mechanism", "checkpoint mechanism does not match plan", stage="resume")
        if identity.get("context_length") != self.context_length:
            raise PilotTrainingError("context_length", "checkpoint window does not match target window", stage="resume")
        if identity.get("window") != self.window_name:
            raise PilotTrainingError("window", "checkpoint window name does not match target window", stage="resume")
        if identity.get("plan_sha256") != self.plan.plan_sha256 or payload.get("plan_sha256") != self.plan.plan_sha256:
            raise PilotTrainingError("plan_sha256", "checkpoint plan identity does not match", stage="resume")
        if payload.get("data_identity", {}).get("split_sha256") != self.plan.split_sha256:
            raise PilotTrainingError("split_sha256", "checkpoint data identity does not match", stage="resume")
        if payload.get("data_identity", {}).get("schedule_sha256") != self.plan.schedule_sha256:
            raise PilotTrainingError("schedule_sha256", "checkpoint schedule identity does not match", stage="resume")
        if payload.get("selector") != "latest":
            raise PilotTrainingError("selector", "resume requires latest, not best", stage="resume")
        checkpoint_config = payload.get("config", {})
        expected_config = self.config.as_dict()
        for field in (
            "mechanism",
            "fixture",
            "learning_rate",
            "weight_decay",
            "training_seed",
            "effective_batch",
            "physical_batch",
            "eval_every",
            "device",
        ):
            if checkpoint_config.get(field) != expected_config.get(field):
                raise PilotTrainingError(
                    field,
                    f"checkpoint config {field}={checkpoint_config.get(field)!r} does not match "
                    f"current {expected_config.get(field)!r}",
                    stage="resume",
                )
        configured_loss = _configured_loss_identity(self.config)
        checkpoint_loss = _checkpoint_loss_identity(payload, label="resume checkpoint")
        if checkpoint_loss is None:
            if configured_loss[0] != "mse":
                raise PilotTrainingError(
                    "loss_identity",
                    "legacy v1.0 checkpoint can only resume with train_loss='mse'",
                    stage="resume",
                )
        elif checkpoint_loss != configured_loss:
            raise PilotTrainingError(
                "loss_identity",
                f"checkpoint loss {checkpoint_loss!r} does not match current {configured_loss!r}",
                stage="resume",
            )
        legacy_smoke = checkpoint_config.get("smoke_kind")
        if legacy_smoke is None:
            legacy_smoke = "fixture" if self.plan.fixture else "pilot"
        if legacy_smoke != self.smoke_kind:
            raise PilotTrainingError("smoke_kind", "checkpoint smoke kind does not match", stage="resume")
        source_target = checkpoint_config.get("target_updates")
        if not isinstance(source_target, int) or self.config.target_updates < source_target:
            raise PilotTrainingError("target_updates", "cannot reduce the target update count on resume", stage="resume")
        identity_record_type = identity.get("record_type")
        if identity_record_type is not None and identity_record_type != self.record_type:
            raise PilotTrainingError("record_type", "checkpoint record type does not match", stage="resume")
        if payload.get("record_type") is not None and payload.get("record_type") != self.record_type:
            raise PilotTrainingError("record_type", "checkpoint run record type does not match", stage="resume")
        if payload.get("device", {}).get("name") != self.config.device:
            raise PilotTrainingError("device", "checkpoint device does not match target device", stage="resume")
        updates_done = int(payload["updates_done"])
        legacy_prefix = payload.get("legacy_history_prefix")
        _validate_train_history_records(
            payload.get("train_history"),
            expected_updates=updates_done,
            expected_loss=checkpoint_loss,
            label=f"resume {self.plan.mechanism}/{self.window_name} latest",
            stage="resume",
            allow_missing_legacy=False,
            legacy_prefix=legacy_prefix if checkpoint_loss is not None else None,
        )
        if checkpoint_loss is None:
            self.legacy_history_prefix = _build_legacy_prefix(
                payload.get("train_history", []),
                source_checkpoint_sha256=_sha256_file(source_path),
                source_updates_done=updates_done,
                source_run_id=payload.get("run_id"),
                mechanism=self.plan.mechanism,
                window=self.window_name,
            )
        else:
            self.legacy_history_prefix = (
                copy.deepcopy(legacy_prefix) if legacy_prefix is not None else None
            )
        self.schedule.verify_consumed(
            {
                "updates_done": updates_done,
                "sample_order": payload["sample_order"],
                "batch_ids": payload["batch_ids"],
                "batch_target_digests": payload["batch_target_digests"],
                "schedule_sha256": self.plan.schedule_sha256,
            }
        )
        seed_everything(self.config.training_seed)
        self.model = self.model_factory(seed=self.config.training_seed)
        self.model.to(self.device.torch_device)
        _check_model_device(self.model, self.device.torch_device)
        self.optimizer = self.optimizer_factory(self.model, self.config)
        if payload.get("model_class") != type(self.model).__name__:
            raise PilotTrainingError("model_class", "checkpoint model class does not match", stage="resume")
        if payload.get("optimizer_class") != type(self.optimizer).__name__:
            raise PilotTrainingError("optimizer_class", "checkpoint optimizer class does not match", stage="resume")
        _check_optimizer_binding(self.model, self.optimizer)
        _check_optimizer_hyperparameters(self.optimizer, self.config)
        if not self.meta:
            self.model.load_state_dict(payload["model_state"])
            self.optimizer.load_state_dict(payload["optimizer_state"])
            _check_optimizer_binding(self.model, self.optimizer)
            _check_optimizer_hyperparameters(self.optimizer, self.config)
        _move_optimizer_state_to_device(self.optimizer, self.device.torch_device)
        _check_optimizer_state_devices(self.optimizer, self.device.torch_device)
        if not self.meta:
            try:
                _check_model_optimizer_finite(self.model, self.optimizer, stage="resume")
            except CalibrationError as error:
                raise PilotTrainingError("checkpoint_nonfinite", str(error), stage="resume") from error
            if payload.get("current_digest") != state_digest(self.model):
                raise PilotTrainingError("current_digest", "checkpoint model state digest does not match", stage="resume")
        self.initial_digest = str(payload.get("initial_digest", ""))
        self.updates_done = updates_done
        self.latest_saved_update = updates_done
        self.samples_seen = int(payload.get("samples_seen", 0))
        self.sample_order = list(payload["sample_order"])
        self.batch_ids = list(payload["batch_ids"])
        self.batch_target_digests = list(payload["batch_target_digests"])
        self.train_history = copy.deepcopy(list(payload.get("train_history", [])))
        self.dev_history = copy.deepcopy(list(payload.get("dev_history", [])))
        self.save_history = copy.deepcopy(list(payload.get("save_history", [])))
        self.timing = {
            **{
                "data_prepare_seconds": 0.0,
                "transfer_seconds": 0.0,
                "update_seconds": 0.0,
                "sync_seconds": 0.0,
                "complete_dev_seconds": 0.0,
                "save_seconds": 0.0,
                "training_wall_seconds": 0.0,
            },
            **{
                key: float(value)
                for key, value in dict(payload.get("timing", {})).items()
                if key in {
                    "data_prepare_seconds",
                    "transfer_seconds",
                    "update_seconds",
                    "sync_seconds",
                    "complete_dev_seconds",
                    "save_seconds",
                    "training_wall_seconds",
                }
            },
        }
        self.train_wall_seconds = float(self.timing["training_wall_seconds"])
        self.best_metric = payload.get("best_metric")
        self.best_update = payload.get("best_update")
        self.best_relative_path = payload.get("best", {}).get("relative_path")
        self.best_sha256 = payload.get("best", {}).get("sha256")
        self.historical_best = copy.deepcopy(payload.get("best", {}).get("metadata"))
        if self.historical_best and "relative_path" in self.historical_best:
            inferred_root = source_path.parents[2] if len(source_path.parents) >= 3 else source_path.parent
            self.historical_best.setdefault("source_root", str(inferred_root))
        self.source = {
            "run_id": source_run_id or payload.get("run_id"),
            "checkpoint_path": str(source_path),
            "checkpoint_sha256": _sha256_file(source_path),
            "updates_done": updates_done,
            "best": copy.deepcopy(self.historical_best),
        }
        if source_best is not None:
            self.historical_best = copy.deepcopy(dict(source_best))
        self._validate_historical_best_file()
        _restore_rng(payload["rng"])

    def _validate_historical_best_file(self) -> None:
        best = self.historical_best
        if not isinstance(best, Mapping):
            raise PilotTrainingError("best", "historical best metadata is missing", stage="resume")
        relative = best.get("relative_path")
        expected_sha = best.get("sha256")
        metric = best.get("metric")
        update = best.get("update")
        if not isinstance(relative, str) or not relative:
            raise PilotTrainingError("best", "historical best has no relative path", stage="resume")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise PilotTrainingError("best", "historical best has no SHA-256", stage="resume")
        if not isinstance(metric, (int, float)) or not math.isfinite(float(metric)):
            raise PilotTrainingError("best", "historical best metric is not finite", stage="resume")
        if not isinstance(update, int) or update < 1:
            raise PilotTrainingError("best", "historical best update is invalid", stage="resume")
        source_root = Path(best.get("source_root", self.run_dir))
        source_path = source_root / relative
        if not source_path.is_file():
            raise PilotTrainingError("best", f"historical best file is missing: {source_path}", stage="resume")
        if _sha256_file(source_path) != expected_sha:
            raise PilotTrainingError("best", "historical best file digest does not match", stage="resume")
        payload = torch.load(source_path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise PilotTrainingError("best", "historical best payload is not a mapping", stage="resume")
        if payload.get("schema") != PILOT_CHECKPOINT_SCHEMA or payload.get("kind") != PILOT_CHECKPOINT_KIND:
            raise PilotTrainingError("best", "historical best is not a pilot checkpoint", stage="resume")
        if payload.get("selector") != "best":
            raise PilotTrainingError("best", "historical best file is not the best role", stage="resume")
        identity = payload.get("identity", {})
        for field, expected in (
            ("mechanism", self.plan.mechanism),
            ("window", self.window_name),
            ("context_length", self.context_length),
            ("plan_sha256", self.plan.plan_sha256),
            ("split_sha256", self.plan.split_sha256),
            ("schedule_sha256", self.plan.schedule_sha256),
            ("fixture", self.plan.fixture),
        ):
            if identity.get(field) != expected:
                raise PilotTrainingError("best", f"historical best {field} does not match", stage="resume")
        best_loss = _checkpoint_loss_identity(payload, label="historical best")
        configured_loss = _configured_loss_identity(self.config)
        if best_loss is None:
            if configured_loss[0] != "mse":
                raise PilotTrainingError("loss_identity", "legacy historical best can only be used with train_loss='mse'", stage="resume")
        elif best_loss != configured_loss:
            raise PilotTrainingError(
                "loss_identity",
                f"historical best loss {best_loss!r} does not match current {configured_loss!r}",
                stage="resume",
            )
        best_history = payload.get("train_history")
        best_prefix = payload.get("legacy_history_prefix")
        _validate_train_history_records(
            best_history,
            expected_updates=int(update),
            expected_loss=best_loss,
            label=f"historical best {self.plan.mechanism}/{self.window_name}",
            stage="resume",
            allow_missing_legacy=True,
            legacy_prefix=best_prefix if best_loss is not None else None,
        )
        if best_loss is None:
            if best_prefix is not None:
                raise PilotTrainingError(
                    "legacy_history_prefix",
                    "legacy historical best cannot carry a prefix marker",
                    stage="resume",
                )
        elif best_prefix != self.legacy_history_prefix:
            raise PilotTrainingError(
                "legacy_history_prefix",
                "historical best prefix source/range does not match the current latest",
                stage="resume",
            )
        _validate_best_history_prefix(
            best_history,
            self.train_history,
            best_update=int(update),
            latest_updates=self.updates_done,
            label=f"historical best {self.plan.mechanism}/{self.window_name}",
            stage="resume",
        )
        if payload.get("best_metric") != metric or payload.get("best_update") != update:
            raise PilotTrainingError("best", "historical best metric/update does not match metadata", stage="resume")
        if payload.get("updates_done") != update:
            raise PilotTrainingError("best", "historical best update count does not match", stage="resume")
        if payload.get("data_identity", {}).get("plan_sha256") != self.plan.plan_sha256:
            raise PilotTrainingError("best", "historical best data identity does not match", stage="resume")
        self.best_metric = float(metric)
        self.best_update = int(update)
        if self.best_sha256 is None:
            self.best_sha256 = expected_sha

    def _write_log(self, path: Path, entry: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(
                json.dumps(entry, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            )

    def _save_window(self, selector: str, path: Path) -> dict[str, Any]:
        payload = self._checkpoint_payload(selector=selector)
        start = time.perf_counter()
        _atomic_torch_save(path, payload)
        sha = _sha256_file(path)
        elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed):
            raise PilotTrainingError("save", "checkpoint save timing is not finite")
        result = {
            "selector": selector,
            "relative_path": path.relative_to(self.run_dir).as_posix(),
            "sha256": sha,
            "updates_done": self.updates_done,
            "best_metric": self.best_metric,
            "best_update": self.best_update,
            "save_seconds": elapsed,
            "bytes": path.stat().st_size,
        }
        self.timing["save_seconds"] += elapsed
        self.save_history.append(
            {
                key: result[key]
                for key in (
                    "selector",
                    "relative_path",
                    "sha256",
                    "updates_done",
                    "save_seconds",
                    "bytes",
                )
            }
        )
        return result

    def _save_latest(self) -> dict[str, Any]:
        result = self._save_window("latest", self.checkpoint_path)
        self.latest_saved_update = self.updates_done
        self._write_window_manifest()
        return result

    def _save_best(self) -> dict[str, Any] | None:
        if self.best_metric is None or self.best_update is None:
            return None
        result = self._save_window("best", self.best_path)
        self.best_relative_path = result["relative_path"]
        self.best_sha256 = result["sha256"]
        self.historical_best = _best_payload(
            metric=self.best_metric,
            update=self.best_update,
            relative_path=result["relative_path"],
            sha256=result["sha256"],
        )
        self._write_window_manifest()
        return result

    def _copy_source_best_if_needed(self) -> None:
        if self.best_metric is None or self.best_update is None:
            raise PilotTrainingError("best", "historical best is missing before save completion", stage="save")
        if self.best_path.is_file() and _sha256_file(self.best_path) == self.best_sha256:
            return
        if not self.historical_best:
            raise PilotTrainingError("best", "historical best metadata is missing", stage="save")
        source_best = self.historical_best
        source_root = Path(source_best.get("source_root", self.run_dir))
        source_path = source_root / source_best.get("relative_path", "")
        expected_sha = source_best.get("sha256")
        if not source_path.is_file():
            raise PilotTrainingError("best", f"source best file is missing: {source_path}", stage="save")
        if _sha256_file(source_path) != expected_sha:
            raise PilotTrainingError("best", "source best file digest does not match", stage="save")
        temporary = self.best_path.with_name(self.best_path.name + ".tmp")
        temporary.write_bytes(source_path.read_bytes())
        os.replace(temporary, self.best_path)
        if _sha256_file(self.best_path) != expected_sha:
            raise PilotTrainingError("best", "copied best file digest does not match", stage="save")
        self.best_relative_path = self.best_path.relative_to(self.run_dir).as_posix()
        self.best_sha256 = expected_sha
        self.best_metric = source_best.get("metric")
        self.best_update = source_best.get("update")
        self._write_window_manifest()

    def _write_window_manifest(self) -> None:
        latest = {
            "role": "latest",
            "relative_path": self.checkpoint_path.relative_to(self.run_dir).as_posix(),
            "sha256": _sha256_file(self.checkpoint_path) if self.checkpoint_path.is_file() else None,
        }
        best = {
            "role": "best",
            "relative_path": self.best_relative_path,
            "sha256": self.best_sha256,
            "metric": self.best_metric,
            "update": self.best_update,
        }
        payload = {
            "schema": PILOT_WINDOW_SCHEMA,
            "run_id": self.run_id,
            "window": self.window_name,
            "mechanism": self.plan.mechanism,
            "fixture": self.plan.fixture,
            "smoke_kind": self.smoke_kind,
            "record_type": self.record_type,
            "train_loss": self.config.train_loss,
            "protocol_version": self.config.protocol_version,
            "context_length": self.context_length,
            "updates_done": self.updates_done,
            "samples_seen": self.samples_seen,
            "latest": latest,
            "best": best,
            "save_history": copy.deepcopy(self.save_history),
            "timing": copy.deepcopy(self.timing),
            "source": copy.deepcopy(self.source),
            "created_utc": _now(),
        }
        if self.legacy_history_prefix is not None:
            payload["legacy_history_prefix"] = copy.deepcopy(self.legacy_history_prefix)
        _atomic_json(self.window_manifest_path, payload)

    def evaluate(self) -> dict[str, Any]:
        metrics = evaluate_dev(
            self.model,
            self.plan,
            self.dataset,
            context_length=self.context_length,
            device=self.device,
            effective_batch=self.config.effective_batch,
            physical_batch=self.config.physical_batch,
        )
        metrics["update"] = self.updates_done
        metrics["selection"] = False
        metrics["peak_memory"] = self.device.memory_stats()
        self.timing["complete_dev_seconds"] += float(metrics.get("seconds", 0.0))
        return metrics

    def _record_failure(
        self,
        *,
        stage: str,
        attempted_updates: int,
        completed_updates: int,
        target_updates: int,
        error: Exception,
    ) -> None:
        failure = {
            "schema": PILOT_FAILURE_SCHEMA,
            "stage": stage,
            "mechanism": self.plan.mechanism,
            "window": self.window_name,
            "updates_done": self.updates_done,
            "completed_updates": int(completed_updates),
            "attempted_updates": int(attempted_updates),
            "attempted_update": int(attempted_updates),
            "target_updates": int(target_updates),
            "field": getattr(error, "field", ""),
            "problem": getattr(error, "problem", ""),
            "error_type": type(error).__name__,
            "reason": str(error)[:1000],
            "device": self.device.describe(),
            "train_loss": self.config.train_loss,
            "protocol_version": self.config.protocol_version,
            "calibration_only": False,
            "pilot": True,
        }
        _atomic_json(self.window_dir / "failure.json", failure)

    def train(
        self,
        target_updates: int,
        *,
        stop_after: int | None = None,
    ) -> list[dict[str, Any]]:
        if type(target_updates) is not int or target_updates < self.updates_done:
            raise PilotTrainingError("target_updates", "must be at least updates_done")
        target = target_updates if stop_after is None else min(target_updates, int(stop_after))
        if target < self.updates_done:
            raise PilotTrainingError("stop_after", "must be at least updates_done")
        wall_start = time.perf_counter()
        try:
            if self.updates_done == 0:
                try:
                    initial = self.evaluate()
                except Exception as error:
                    self._record_failure(
                        stage="initial_dev",
                        attempted_updates=0,
                        completed_updates=0,
                        target_updates=target,
                        error=error,
                    )
                    raise
                initial["selection"] = False
                self.dev_history.append(initial)
                self._write_log(self.dev_log_path, initial)
            while self.updates_done < target:
                update_index = self.updates_done + 1
                scheduled = self.schedule.batch(update_index)
                try:
                    record = self._train_one(update_index, scheduled)
                except Exception as error:
                    self._record_failure(
                        stage="training",
                        attempted_updates=update_index,
                        completed_updates=self.updates_done,
                        target_updates=target,
                        error=error,
                    )
                    raise
                self.updates_done = update_index
                self.samples_seen += len(scheduled["sample_ids"])
                self.sample_order.extend(scheduled["sample_ids"])
                self.batch_ids.append(scheduled["batch_id"])
                self.batch_target_digests.append(scheduled["target_digest"])
                self.train_history.append(record)
                self._write_log(self.train_log_path, record)
                if self.updates_done % self.config.eval_every == 0 or self.updates_done == target:
                    try:
                        metrics = self.evaluate()
                    except Exception as error:
                        self._record_failure(
                            stage="dev",
                            attempted_updates=self.updates_done,
                            completed_updates=self.updates_done,
                            target_updates=target,
                            error=error,
                        )
                        raise
                    metrics["selection"] = True
                    self.dev_history.append(metrics)
                    self._write_log(self.dev_log_path, metrics)
                    improved = self.best_metric is None or metrics["dev_mse"] < self.best_metric
                    try:
                        if improved:
                            self.best_metric = float(metrics["dev_mse"])
                            self.best_update = self.updates_done
                            self._save_best()
                        self._save_latest()
                    except Exception as error:
                        self._record_failure(
                            stage="save",
                            attempted_updates=self.updates_done,
                            completed_updates=self.updates_done,
                            target_updates=target,
                            error=error,
                        )
                        raise
            if self.latest_saved_update != self.updates_done:
                try:
                    self._save_latest()
                except Exception as error:
                    self._record_failure(
                        stage="save",
                        attempted_updates=self.updates_done,
                        completed_updates=self.updates_done,
                        target_updates=target,
                        error=error,
                    )
                    raise
            try:
                self._copy_source_best_if_needed()
            except Exception as error:
                self._record_failure(
                    stage="save",
                    attempted_updates=self.updates_done,
                    completed_updates=self.updates_done,
                    target_updates=target,
                    error=error,
                )
                raise
        finally:
            elapsed = time.perf_counter() - wall_start
            if math.isfinite(elapsed):
                self.timing["training_wall_seconds"] += elapsed
                self.train_wall_seconds = self.timing["training_wall_seconds"]
        return self.train_history

    def _train_one(self, update_index: int, scheduled: Mapping[str, Any]) -> dict[str, Any]:
        prepare_start = time.perf_counter()
        batch = self.dataset.batch(
            scheduled["sample_ids"],
            self.context_length,
            split="train",
        )
        if batch["target_digest"] != scheduled["target_digest"]:
            raise PilotTrainingError("target_digest", "batch targets do not match the reconstructed schedule")
        if len(batch["sample_ids"]) != self.config.effective_batch:
            raise PilotTrainingError("effective_batch", "training batch does not contain the effective batch")
        cpu_chunks = []
        for start in range(0, len(batch["sample_ids"]), self.config.physical_batch):
            stop = min(start + self.config.physical_batch, len(batch["sample_ids"]))
            cpu_chunks.append((batch["x"][start:stop], batch["y"][start:stop]))
        prepare_elapsed = time.perf_counter() - prepare_start
        transfer_devices: list[str] = []
        transfer_start = time.perf_counter()
        chunks = []
        for x, y in cpu_chunks:
            moved_x = x.to(self.device.torch_device)
            moved_y = y.to(self.device.torch_device)
            transfer_devices.extend((str(moved_x.device), str(moved_y.device)))
            chunks.append((moved_x, moved_y))
        transfer_elapsed = time.perf_counter() - transfer_start
        sync_start = time.perf_counter()
        self.device.synchronize()
        sync_elapsed = time.perf_counter() - sync_start
        update_start = time.perf_counter()
        if self.config.train_loss == "mse":
            loss, gradient_norm = accumulate_update(
                self.model,
                self.optimizer,
                chunks,
                effective_batch=self.config.effective_batch,
                step=True,
            )
            train_mse = float(loss)
        else:
            bce_result = pilot_loss.accumulate_bce_update(
                self.model,
                self.optimizer,
                chunks,
                effective_batch=self.config.effective_batch,
                step=True,
            )
            loss = float(bce_result["loss"])
            gradient_norm = float(bce_result["gradient_norm"])
            train_mse = float(bce_result["train_mse"])
        update_elapsed = time.perf_counter() - update_start
        sync_start = time.perf_counter()
        self.device.synchronize()
        sync_elapsed += time.perf_counter() - sync_start
        total_elapsed = prepare_elapsed + transfer_elapsed + update_elapsed + sync_elapsed
        if not all(
            math.isfinite(value)
            for value in (
                loss,
                gradient_norm,
                train_mse,
                prepare_elapsed,
                transfer_elapsed,
                update_elapsed,
                sync_elapsed,
                total_elapsed,
            )
        ):
            raise PilotTrainingError("nonfinite", "training metrics or timing are not finite", stage="training")
        self.timing["data_prepare_seconds"] += prepare_elapsed
        self.timing["transfer_seconds"] += transfer_elapsed
        self.timing["update_seconds"] += update_elapsed
        self.timing["sync_seconds"] += sync_elapsed
        return {
            "update": update_index,
            "batch_id": scheduled["batch_id"],
            "epoch": scheduled["epoch"],
            "batch_in_epoch": scheduled["batch_in_epoch"],
            "sample_ids": list(scheduled["sample_ids"]),
            "batch_size": len(scheduled["sample_ids"]),
            "target_digest": scheduled["target_digest"],
            "loss": float(loss),
            "loss_name": self.config.train_loss,
            "loss_definition": pilot_loss.loss_definition(self.config.train_loss),
            "train_loss": self.config.train_loss,
            "protocol_version": self.config.protocol_version,
            "train_mse": float(train_mse),
            "gradient_norm": float(gradient_norm),
            "data_prepare_seconds": prepare_elapsed,
            "transfer_seconds": transfer_elapsed,
            "update_seconds": update_elapsed,
            "sync_seconds": sync_elapsed,
            "seconds": total_elapsed,
            "total_seconds": total_elapsed,
            "device": self.device.describe(),
            "parameter_devices": _text_devices([parameter.device for parameter in self.model.parameters()]),
            "buffer_devices": _text_devices([buffer.device for buffer in self.model.buffers()]),
            "input_devices": _text_devices([chunks[0][0].device]) if chunks else [],
            "target_devices": sorted(set(transfer_devices)),
            "parameter_identity_count": len({id(parameter) for parameter in self.model.parameters()}),
            "optimizer_parameter_count": len(
                {
                    id(parameter)
                    for group in self.optimizer.param_groups
                    for parameter in group.get("params", ())
                }
            ),
            "peak_memory": self.device.memory_stats(),
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise PilotTrainingError("log", f"missing log {path}", stage="extension")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise PilotTrainingError("log", f"invalid JSON at {path}:{line_number}", stage="extension") from error
        if not isinstance(row, dict):
            raise PilotTrainingError("log", f"non-object row at {path}:{line_number}", stage="extension")
        rows.append(row)
    return rows


def _validate_dev_history(
    entries: Sequence[Mapping[str, Any]],
    *,
    context: int,
    label: str,
) -> list[dict[str, Any]]:
    expected_updates = list(range(0, 1501, 150))
    if len(entries) != len(expected_updates):
        raise PilotTrainingError("dev_history", f"{label} T{context} has {len(entries)} dev points, expected 11", stage="extension")
    updates = [entry.get("update") for entry in entries]
    if updates != expected_updates:
        raise PilotTrainingError("dev_history", f"{label} T{context} dev updates are not exactly {expected_updates}", stage="extension")
    clean = [dict(entry) for entry in entries]
    for entry in clean:
        update = entry["update"]
        mse = entry.get("dev_mse")
        if not isinstance(mse, (int, float)) or not math.isfinite(float(mse)):
            raise PilotTrainingError("dev_history", f"{label} T{context} update {update} has non-finite dev MSE", stage="extension")
        expected_selection = update != 0
        if entry.get("selection") is not expected_selection:
            raise PilotTrainingError(
                "dev_history",
                f"{label} T{context} update {update} selection is not {expected_selection}",
                stage="extension",
            )
        if entry.get("sample_count", 0) < 1 or entry.get("group_count", 0) < 1:
            raise PilotTrainingError("dev_history", f"{label} T{context} update {update} has no counts", stage="extension")
        steps = entry.get("per_step_mse")
        if not isinstance(steps, list) or len(steps) != 10 or any(
            not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in steps
        ):
            raise PilotTrainingError("dev_history", f"{label} T{context} update {update} has invalid per-step MSE", stage="extension")
        for control in ("all_black", "last_frame_copy"):
            block = entry.get(control)
            if not isinstance(block, Mapping):
                raise PilotTrainingError("dev_history", f"{label} T{context} update {update} is missing {control}", stage="extension")
            if not isinstance(block.get("dev_mse"), (int, float)) or not math.isfinite(float(block["dev_mse"])):
                raise PilotTrainingError("dev_history", f"{label} T{context} update {update} has invalid {control}", stage="extension")
    return clean


def _best_from_dev_history(entries: Sequence[Mapping[str, Any]], *, context: int, label: str) -> dict[str, Any]:
    selected = [entry for entry in entries if entry["update"] >= 150 and entry.get("selection") is True]
    if not selected:
        raise PilotTrainingError("best", f"{label} T{context} has no selectable dev points", stage="extension")
    best = min(selected, key=lambda entry: (float(entry["dev_mse"]), int(entry["update"])))
    return {
        "metric": float(best["dev_mse"]),
        "update": int(best["update"]),
    }


def _source_checkpoint_identity(
    payload: Mapping[str, Any],
    *,
    plan: pilot_data.PilotPlan,
    context: int,
    window_name: str,
    config: Mapping[str, Any],
    selector: str,
) -> None:
    if payload.get("schema") != PILOT_CHECKPOINT_SCHEMA or payload.get("kind") != PILOT_CHECKPOINT_KIND:
        raise PilotTrainingError("source", "source checkpoint schema/kind mismatch", stage="extension")
    if payload.get("selector") != selector:
        raise PilotTrainingError("source", f"source checkpoint role is not {selector}", stage="extension")
    identity = payload.get("identity", {})
    for field, expected in (
        ("mechanism", plan.mechanism),
        ("window", window_name),
        ("context_length", context),
        ("fixture", plan.fixture),
        ("plan_sha256", plan.plan_sha256),
        ("split_sha256", plan.split_sha256),
        ("schedule_sha256", plan.schedule_sha256),
        ("smoke_kind", "pilot"),
        ("record_type", plan.record_type),
    ):
        if identity.get(field) != expected:
            raise PilotTrainingError("source", f"source checkpoint identity {field} mismatch", stage="extension")
    if payload.get("record_type") != plan.record_type or payload.get("smoke_kind") != "pilot":
        raise PilotTrainingError("source", "source checkpoint record identity mismatch", stage="extension")
    source_config = payload.get("config", {})
    for field in (
        "mechanism",
        "fixture",
        "learning_rate",
        "weight_decay",
        "training_seed",
        "effective_batch",
        "physical_batch",
        "eval_every",
        "device",
    ):
        if source_config.get(field) != config.get(field):
            raise PilotTrainingError("source", f"source checkpoint config {field} mismatch", stage="extension")


def _validate_source_window(
    source: Path,
    *,
    plan: pilot_data.PilotPlan,
    context: int,
    source_manifest: Mapping[str, Any],
    source_config: Mapping[str, Any],
) -> dict[str, Any]:
    window_name = f"T{context}"
    run_window = source_manifest.get("windows", {}).get(window_name)
    if not isinstance(run_window, Mapping):
        raise PilotTrainingError("source", f"source run lacks {window_name}", stage="extension")
    manifest_path = source / "windows" / window_name / "window.json"
    if not manifest_path.is_file():
        raise PilotTrainingError("source", f"source window manifest missing for {window_name}", stage="extension")
    window_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if window_manifest.get("schema") != PILOT_WINDOW_SCHEMA:
        raise PilotTrainingError("source", f"source window schema mismatch for {window_name}", stage="extension")
    if window_manifest.get("window") != window_name or window_manifest.get("context_length") != context:
        raise PilotTrainingError("source", f"source window identity mismatch for {window_name}", stage="extension")
    if window_manifest.get("fixture") is not False or window_manifest.get("smoke_kind") != "pilot":
        raise PilotTrainingError("source", f"source window is not a real pilot window for {window_name}", stage="extension")
    if window_manifest.get("record_type") != plan.record_type:
        raise PilotTrainingError("source", f"source window record type mismatch for {window_name}", stage="extension")
    if window_manifest.get("updates_done") != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("source", f"source {window_name} is not at 1500 updates", stage="extension")

    latest_info = window_manifest.get("latest", {})
    best_info = window_manifest.get("best", {})
    if latest_info.get("role") != "latest" or best_info.get("role") != "best":
        raise PilotTrainingError("source", f"source {window_name} latest/best roles are not explicit", stage="extension")
    if run_window.get("latest") != latest_info or run_window.get("best") != best_info:
        raise PilotTrainingError("source", f"source run/window latest/best manifest mismatch for {window_name}", stage="extension")
    latest_path = source / latest_info.get("relative_path", "")
    best_path = source / best_info.get("relative_path", "")
    if not latest_path.is_file() or not best_path.is_file():
        raise PilotTrainingError("source", f"source {window_name} latest or best file is missing", stage="extension")
    if _sha256_file(latest_path) != latest_info.get("sha256"):
        raise PilotTrainingError("source", f"source {window_name} latest digest mismatch", stage="extension")
    if _sha256_file(best_path) != best_info.get("sha256"):
        raise PilotTrainingError("source", f"source {window_name} best digest mismatch", stage="extension")
    latest_payload = torch.load(latest_path, map_location="cpu", weights_only=False)
    if not isinstance(latest_payload, Mapping):
        raise PilotTrainingError("source", f"source {window_name} latest payload is not a mapping", stage="extension")
    _source_checkpoint_identity(
        latest_payload,
        plan=plan,
        context=context,
        window_name=window_name,
        config=source_config,
        selector="latest",
    )
    if latest_payload.get("updates_done") != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("source", f"source {window_name} latest updates_done is not 1500", stage="extension")
    if latest_payload.get("samples_seen") != INITIAL_TARGET_UPDATES * pilot_data.EFFECTIVE_BATCH:
        raise PilotTrainingError("source", f"source {window_name} samples_seen mismatch", stage="extension")
    schedule = pilot_data.PilotSchedule(plan)
    schedule.verify_consumed(
        {
            "updates_done": INITIAL_TARGET_UPDATES,
            "sample_order": latest_payload["sample_order"],
            "batch_ids": latest_payload["batch_ids"],
            "batch_target_digests": latest_payload["batch_target_digests"],
            "schedule_sha256": plan.schedule_sha256,
        }
    )
    dev_history = _validate_dev_history(
        latest_payload.get("dev_history", []),
        context=context,
        label="source latest",
    )
    if run_window.get("dev_curve") != dev_history:
        raise PilotTrainingError("source", f"source {window_name} run dev curve is inconsistent with latest", stage="extension")
    dev_log = _read_jsonl(source / "windows" / window_name / "dev_log.jsonl")
    if dev_log != dev_history:
        raise PilotTrainingError("source", f"source {window_name} dev log is inconsistent with latest", stage="extension")
    train_history = latest_payload.get("train_history", [])
    if len(train_history) != INITIAL_TARGET_UPDATES or run_window.get("train_count") != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("source", f"source {window_name} train count is incomplete", stage="extension")
    train_log = _read_jsonl(source / "windows" / window_name / "train_log.jsonl")
    if train_log != train_history:
        raise PilotTrainingError("source", f"source {window_name} train log is inconsistent with latest", stage="extension")
    full_save_history = run_window.get("save_history")
    if not isinstance(full_save_history, list) or not full_save_history:
        raise PilotTrainingError("source", f"source {window_name} save history is missing", stage="extension")
    if window_manifest.get("save_history") != full_save_history:
        raise PilotTrainingError("source", f"source {window_name} window save history is inconsistent", stage="extension")
    if full_save_history[-1].get("selector") != "latest" or full_save_history[-1].get("updates_done") != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("source", f"source {window_name} last save is not final latest", stage="extension")
    if full_save_history[:-1] != latest_payload.get("save_history"):
        raise PilotTrainingError("source", f"source {window_name} save history is inconsistent with latest payload", stage="extension")
    best_expected = _best_from_dev_history(dev_history, context=context, label="source latest")
    if latest_payload.get("best_metric") != best_expected["metric"] or latest_payload.get("best_update") != best_expected["update"]:
        raise PilotTrainingError("source", f"source {window_name} latest historical best is inconsistent with dev curve", stage="extension")
    if latest_payload.get("best", {}).get("relative_path") != best_info.get("relative_path"):
        raise PilotTrainingError("source", f"source {window_name} best relative path does not match", stage="extension")
    if latest_payload.get("best", {}).get("sha256") != best_info.get("sha256"):
        raise PilotTrainingError("source", f"source {window_name} best digest does not match", stage="extension")
    if (
        window_manifest.get("best", {}).get("metric") != best_expected["metric"]
        or window_manifest.get("best", {}).get("update") != best_expected["update"]
        or run_window.get("best", {}).get("metric") != best_expected["metric"]
        or run_window.get("best", {}).get("update") != best_expected["update"]
    ):
        raise PilotTrainingError("source", f"source {window_name} best metadata does not match dev curve", stage="extension")
    best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
    if not isinstance(best_payload, Mapping):
        raise PilotTrainingError("source", f"source {window_name} best payload is not a mapping", stage="extension")
    _source_checkpoint_identity(
        best_payload,
        plan=plan,
        context=context,
        window_name=window_name,
        config=source_config,
        selector="best",
    )
    if best_payload.get("best_metric") != best_expected["metric"] or best_payload.get("best_update") != best_expected["update"]:
        raise PilotTrainingError("source", f"source {window_name} best payload metric/update mismatch", stage="extension")
    if best_payload.get("updates_done") != best_expected["update"]:
        raise PilotTrainingError("source", f"source {window_name} best payload updates_done mismatch", stage="extension")
    return {
        "window_name": window_name,
        "latest_info": latest_info,
        "best_info": best_info,
        "dev_history": dev_history,
        "latest_payload": latest_payload,
        "best_payload": best_payload,
        "window_manifest": window_manifest,
        "run_window": run_window,
        "train_history": train_history,
    }


def _validate_source_loss_identity(
    manifest: Mapping[str, Any],
    *,
    source_config: Mapping[str, Any],
    windows: Sequence[Mapping[str, Any]],
    config: PilotTrainingConfig,
) -> None:
    """Check both windows/roles/records and legacy-vs-new loss identity.

    The old v1.0 checkpoints predate train_loss/protocol_version.  Their
    identity and window/run records have no loss markers and may only be used
    by the legacy MSE path.  A record with any new loss marker is new-format;
    all of its copies and every train-log record must then be present and
    agree.  This catches single-window, wrong-role, missing-field and
    cross-loss/cross-protocol source modifications before any training.
    """

    current = _configured_loss_identity(config)
    run_identity = _run_loss_identity(manifest, label="source run")
    run_window_identities = []
    window_identities = []
    latest_identities = []
    best_identities = []
    for window in windows:
        run_window_identities.append(
            _window_loss_identity(window["run_window"], label=f"source run {window['window_name']}")
        )
        window_identities.append(
            _window_loss_identity(window["window_manifest"], label=f"source window {window['window_name']}")
        )
        latest_identities.append(
            _checkpoint_loss_identity(window["latest_payload"], label=f"source {window['window_name']} latest")
        )
        best_identities.append(
            _checkpoint_loss_identity(window["best_payload"], label=f"source {window['window_name']} best")
        )
    markers = [run_identity] + run_window_identities + window_identities + latest_identities + best_identities
    source_is_new = any(identity is not None for identity in markers)
    if not source_is_new:
        if current != ("mse", "v1.0"):
            raise PilotTrainingError(
                "loss_identity",
                "legacy v1.0 source can only extend with train_loss='mse' and protocol_version='v1.0'",
                stage="extension",
            )
        for window in windows:
            label = window["window_name"]
            latest_history = window["latest_payload"].get("train_history")
            best_history = window["best_payload"].get("train_history")
            _validate_train_history_records(
                latest_history,
                expected_updates=INITIAL_TARGET_UPDATES,
                expected_loss=None,
                label=f"source {label} latest",
                stage="extension",
                allow_missing_legacy=False,
            )
            best_update = int(window["best_payload"].get("updates_done"))
            _validate_train_history_records(
                best_history,
                expected_updates=best_update,
                expected_loss=None,
                label=f"source {label} best",
                stage="extension",
                allow_missing_legacy=True,
            )
            _validate_best_history_prefix(
                best_history,
                latest_history,
                best_update=best_update,
                latest_updates=INITIAL_TARGET_UPDATES,
                label=f"source {label}",
                stage="extension",
            )
        if len(windows) != 2:
            raise PilotTrainingError("loss_identity", "source must contain exactly two windows", stage="extension")
        return
    if run_identity is None:
        raise PilotTrainingError("loss_identity", "new-format source run is missing train_loss/protocol_version", stage="extension")
    if current != run_identity:
        raise PilotTrainingError(
            "loss_identity",
            f"source loss {run_identity!r} does not match current {current!r}",
            stage="extension",
        )
    for window, run_window_identity, window_identity, latest_identity, best_identity in zip(
        windows,
        run_window_identities,
        window_identities,
        latest_identities,
        best_identities,
    ):
        label = window["window_name"]
        for name, identity in (
            ("run window", run_window_identity),
            ("window manifest", window_identity),
            ("latest checkpoint", latest_identity),
        ):
            if identity is None:
                raise PilotTrainingError("loss_identity", f"new-format source {label} {name} is missing loss identity", stage="extension")
            if identity != run_identity:
                raise PilotTrainingError(
                    "loss_identity",
                    f"source {label} {name} loss {identity!r} differs from source run {run_identity!r}",
                    stage="extension",
                )
        latest_history = window["latest_payload"].get("train_history")
        best_history = window["best_payload"].get("train_history")
        latest_prefix = window["latest_payload"].get("legacy_history_prefix")
        best_prefix = window["best_payload"].get("legacy_history_prefix")
        if latest_prefix is None:
            if best_identity is None:
                raise PilotTrainingError(
                    "loss_identity",
                    f"new-format source {label} best checkpoint is missing loss identity",
                    stage="extension",
                )
            if best_identity != run_identity:
                raise PilotTrainingError(
                    "loss_identity",
                    f"source {label} best checkpoint loss {best_identity!r} differs from source run {run_identity!r}",
                    stage="extension",
                )
            if best_prefix is not None:
                raise PilotTrainingError(
                    "legacy_history_prefix",
                    f"source {label} best has a prefix but latest has none",
                    stage="extension",
                )
        elif best_identity is None:
            if best_prefix is not None:
                raise PilotTrainingError(
                    "legacy_history_prefix",
                    f"source {label} legacy best cannot carry a prefix marker",
                    stage="extension",
                )
        else:
            if best_identity != run_identity:
                raise PilotTrainingError(
                    "loss_identity",
                    f"source {label} best checkpoint loss {best_identity!r} differs from source run {run_identity!r}",
                    stage="extension",
                )
            if best_prefix != latest_prefix:
                raise PilotTrainingError(
                    "legacy_history_prefix",
                    f"source {label} best prefix does not match latest",
                    stage="extension",
                )
        _validate_train_history_records(
            latest_history,
            expected_updates=INITIAL_TARGET_UPDATES,
            expected_loss=run_identity,
            label=f"source {label} latest",
            stage="extension",
            allow_missing_legacy=False,
            legacy_prefix=latest_prefix,
        )
        if best_prefix is not None and best_prefix != latest_prefix:
            raise PilotTrainingError(
                "legacy_history_prefix",
                f"source {label} best prefix does not match latest",
                stage="extension",
            )
        if latest_prefix is not None:
            for name, record in (
                ("run window", window["run_window"]),
                ("window manifest", window["window_manifest"]),
            ):
                if record.get("legacy_history_prefix") != latest_prefix:
                    raise PilotTrainingError(
                        "legacy_history_prefix",
                        f"source {label} {name} prefix provenance does not match latest",
                        stage="extension",
                    )
        best_update = int(window["best_payload"].get("updates_done"))
        if best_identity is None:
            best_expected_loss = None
            best_allow_missing = True
            best_legacy_prefix = None
        else:
            best_expected_loss = run_identity
            best_allow_missing = False
            best_legacy_prefix = best_prefix
        _validate_train_history_records(
            best_history,
            expected_updates=best_update,
            expected_loss=best_expected_loss,
            label=f"source {label} best",
            stage="extension",
            allow_missing_legacy=best_allow_missing,
            legacy_prefix=best_legacy_prefix,
        )
        _validate_best_history_prefix(
            best_history,
            latest_history,
            best_update=best_update,
            latest_updates=INITIAL_TARGET_UPDATES,
            label=f"source {label}",
            stage="extension",
        )
    if len(windows) != 2:
        raise PilotTrainingError("loss_identity", "source must contain exactly two windows", stage="extension")


def _validate_extension_source(
    source: Path,
    *,
    plan: pilot_data.PilotPlan,
    config: PilotTrainingConfig,
) -> dict[str, Any]:
    manifest = _load_run(source)
    if manifest.get("record_type") != plan.record_type or manifest.get("fixture") is not False:
        raise PilotTrainingError("source", "source run is not a real pilot run", stage="extension")
    if manifest.get("status") != "extension_required":
        raise PilotTrainingError("source", "source run does not require extension", stage="extension")
    extension = manifest.get("extension")
    if not isinstance(extension, Mapping):
        raise PilotTrainingError("source", "source run has no extension decision", stage="extension")
    if extension.get("need_extension") is not True or extension.get("both_windows_extend") is not True:
        raise PilotTrainingError("source", "source extension is not affirmative for both windows", stage="extension")
    if extension.get("automatic_extension_performed") is not False:
        raise PilotTrainingError("source", "source extension was not stopped for explicit continuation", stage="extension")
    source_plan = pilot_data.load_plan(source / "plan.json")
    if source_plan.plan_sha256 != plan.plan_sha256:
        raise PilotTrainingError("source", "source plan identity differs", stage="extension")
    source_config = manifest.get("config", {})
    for field in (
        "mechanism",
        "fixture",
        "learning_rate",
        "weight_decay",
        "training_seed",
        "effective_batch",
        "physical_batch",
        "eval_every",
        "device",
    ):
        if source_config.get(field) != config.as_dict().get(field):
            raise PilotTrainingError("source", f"source config {field} mismatch", stage="extension")
    if manifest.get("target_updates") != INITIAL_TARGET_UPDATES:
        raise PilotTrainingError("source", "source run target is not 1500", stage="extension")
    source_self = source / "extension_decision.json"
    if not source_self.is_file():
        raise PilotTrainingError("source", "source extension_decision.json is missing", stage="extension")
    source_decision = json.loads(source_self.read_text(encoding="utf-8"))
    if source_decision != dict(extension):
        raise PilotTrainingError("source", "source extension_decision.json differs from run manifest", stage="extension")
    windows = []
    for context in (2, 10):
        windows.append(
            _validate_source_window(
                source,
                plan=plan,
                context=context,
                source_manifest=manifest,
                source_config=source_config,
            )
        )
    _validate_source_loss_identity(
        manifest,
        source_config=source_config,
        windows=windows,
        config=config,
    )
    histories = {context: window["dev_history"] for context, window in zip((2, 10), windows)}
    recomputed = extension_decision_from_histories(histories)
    if recomputed != dict(extension):
        raise PilotTrainingError("source", "source extension decision does not match reconstructed full dev curves", stage="extension")
    if recomputed.get("need_extension") is not True:
        raise PilotTrainingError("source", "source extension decision is not supported by full dev curves", stage="extension")
    return {
        "manifest": manifest,
        "windows": windows,
        "source_plan": source_plan,
        "source_decision": recomputed,
    }


def _load_run(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "run.json"
    if not path.is_file():
        raise PilotTrainingError("run", f"missing run manifest {path}", stage="resume")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != PILOT_RUN_SCHEMA:
        raise PilotTrainingError("run", "unsupported pilot run schema", stage="resume")
    return payload


def _run_manifest(
    *,
    plan: pilot_data.PilotPlan,
    config: PilotTrainingConfig,
    windows: Sequence[PilotWindow],
    status: str,
    source_run: str | None,
    extension: Mapping[str, Any] | None,
    budget_limited: Mapping[str, Any] | None,
    timing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    window_payloads = {}
    for window in windows:
        latest = window.checkpoint_path
        best = window.best_path
        window_payloads[window.window_name] = {
            "context_length": window.context_length,
            "updates_done": window.updates_done,
            "samples_seen": window.samples_seen,
            "initial_digest": window.initial_digest,
            "latest": {
                "role": "latest",
                "relative_path": latest.relative_to(window.run_dir).as_posix(),
                "sha256": _sha256_file(latest) if latest.is_file() else None,
            },
            "best": {
                "role": "best",
                "relative_path": window.best_relative_path,
                "sha256": window.best_sha256,
                "metric": window.best_metric,
                "update": window.best_update,
            },
            "dev_curve": copy.deepcopy(window.dev_history),
            "train_count": len(window.train_history),
            "save_history": copy.deepcopy(window.save_history),
            "timing": copy.deepcopy(window.timing),
            "best_role": "best",
            "latest_role": "latest",
            "train_loss": windows[0].config.train_loss,
            "protocol_version": windows[0].config.protocol_version,
        }
        if window.legacy_history_prefix is not None:
            window_payloads[window.window_name]["legacy_history_prefix"] = copy.deepcopy(
                window.legacy_history_prefix
            )
    payload = {
        "schema": PILOT_RUN_SCHEMA,
        "record_type": windows[0].record_type,
        "smoke_kind": windows[0].smoke_kind,
        "train_loss": windows[0].config.train_loss,
        "protocol_version": windows[0].config.protocol_version,
        "fixture": plan.fixture,
        "mechanism": plan.mechanism,
        "run_id": Path(windows[0].run_dir).name,
        "status": status,
        "target_updates": config.destination,
        "source_run": source_run,
        "plan_sha256": plan.plan_sha256,
        "data_identity": _data_identity(plan),
        "config": config.as_dict(),
        "environment": pilot_data.environment_info(),
        "backend": backend_info(),
        "windows": window_payloads,
        "timing": copy.deepcopy(dict(timing)) if timing else None,
        "extension": copy.deepcopy(dict(extension)) if extension else None,
        "budget_limited": copy.deepcopy(dict(budget_limited)) if budget_limited else None,
        "created_utc": _now(),
    }
    return payload


def _write_run_failure(
    output_path: Path,
    *,
    stage: str,
    plan: pilot_data.PilotPlan,
    config: PilotTrainingConfig,
    error: Exception,
    window: str | None = None,
    attempted_updates: int = 0,
    completed_updates: int = 0,
) -> None:
    payload = {
        "schema": PILOT_FAILURE_SCHEMA,
        "stage": stage,
        "mechanism": plan.mechanism,
        "window": window,
        "completed_updates": int(completed_updates),
        "attempted_updates": int(attempted_updates),
        "updates_done": int(completed_updates),
        "field": getattr(error, "field", ""),
        "problem": getattr(error, "problem", ""),
        "error_type": type(error).__name__,
        "reason": str(error)[:1000],
        "plan_sha256": plan.plan_sha256,
        "config": config.as_dict(),
        "train_loss": config.train_loss,
        "protocol_version": config.protocol_version,
        "calibration_only": False,
        "pilot": True,
    }
    _atomic_json(output_path / "failure.json", payload)


def run_pilot(
    plan: pilot_data.PilotPlan,
    config: PilotTrainingConfig,
    output: str | Path,
    *,
    model_factory: Callable[..., Any] | None = None,
    optimizer_factory: Callable[[Any, PilotTrainingConfig], Any] | None = None,
    source_run: str | Path | None = None,
) -> dict[str, Any]:
    output_path = Path(output)
    if output_path.exists():
        raise PilotTrainingError("output", f"refusing to overwrite {output_path}")
    output_path.mkdir(parents=True)
    run_start = time.perf_counter()
    stage = "plan"
    windows: list[PilotWindow] = []
    current_window: str | None = None
    source_validation_seconds = 0.0
    window_construction_seconds = 0.0
    config = replace(config)
    try:
        target_updates = EXTENSION_TARGET_UPDATES if source_run is not None else int(config.target_updates)
        smoke_kind = _validate_config_contract(
            plan,
            config,
            extension=(True if source_run is not None else False),
        )
        if not plan.fixture and (model_factory is not None or optimizer_factory is not None):
            raise PilotTrainingError(
                "model_factory",
                "real pilot runs must use the default upstream model and AdamW factory",
                stage="plan",
            )
        config = replace(
            config,
            target_updates=target_updates,
            destination=target_updates,
            smoke_kind=smoke_kind,
        )
        source: Path | None = None
        source_manifest: Mapping[str, Any] | None = None
        source_plan: pilot_data.PilotPlan | None = None
        source_validation: Mapping[str, Any] | None = None
        extension: Mapping[str, Any] | None = None
        if source_run is not None:
            stage = "extension_source"
            source = Path(source_run)
            validation_start = time.perf_counter()
            source_validation = _validate_extension_source(source, plan=plan, config=config)
            source_validation_seconds = time.perf_counter() - validation_start
            source_manifest = source_validation["manifest"]
            source_plan = source_validation["source_plan"]
            extension = source_validation["source_decision"]
            stage = "restore"
            construction_start = time.perf_counter()
            for context, window_data in zip((2, 10), source_validation["windows"]):
                current_window = f"T{context}"
                latest_info = window_data["latest_info"]
                latest_path = source / latest_info["relative_path"]
                dataset = pilot_data.PilotDataset(plan)
                windows.append(
                    PilotWindow(
                        plan,
                        context,
                        config,
                        dataset,
                        output_path,
                        model_factory=model_factory,
                        optimizer_factory=optimizer_factory,
                        source_checkpoint=latest_path,
                        source_best={
                            **dict(window_data["best_info"]),
                            "source_root": str(source),
                        },
                        source_run_id=source_manifest.get("run_id"),
                    )
                )
            window_construction_seconds = time.perf_counter() - construction_start
            current_window = None
        else:
            stage = "initialization"
            construction_start = time.perf_counter()
            for context in (2, 10):
                current_window = f"T{context}"
                windows.append(
                    PilotWindow(
                        plan,
                        context,
                        config,
                        pilot_data.PilotDataset(plan),
                        output_path,
                        model_factory=model_factory,
                        optimizer_factory=optimizer_factory,
                    )
                )
            window_construction_seconds = time.perf_counter() - construction_start
            current_window = None
        if not windows[0].initial_digest or windows[0].initial_digest != windows[1].initial_digest:
            raise PilotTrainingError("initial_digest", "paired initial weights differ", stage=stage)
        _atomic_json(output_path / "plan.json", plan.as_dict())
        stage = "training"
        for window in windows:
            current_window = window.window_name
            window.source = window.source or {
                "run_id": Path(source_run).name if source_run is not None else None,
                "checkpoint_path": (
                    str(source / "windows" / window.window_name / "latest.pt")
                    if source is not None else None
                ),
            }
            window.train(target_updates)
        current_window = None
        stage = "summary"
        histories = {window.context_length: window.dev_history for window in windows}
        if plan.fixture:
            decision = {
                "schema": PILOT_EXTENSION_SCHEMA,
                "fixture": True,
                "need_extension": False,
                "both_windows_extend": False,
                "automatic_extension_performed": False,
                "explicit_extension_required": False,
                "note": "fixture runs are separate from real pilot extension",
            }
            _atomic_json(output_path / "extension_decision.json", decision)
            status = "fixture_complete"
            budget_limited = None
        elif source_run is None:
            decision = extension_decision_from_histories(histories)
            _atomic_json(output_path / "extension_decision.json", decision)
            status = "extension_required" if decision["need_extension"] else "complete_1500"
            budget_limited = None
        else:
            budget_limited = budget_limited_from_histories(histories)
            _atomic_json(output_path / "budget_limited.json", budget_limited)
            status = "budget_limited" if budget_limited["budget_limited"] else "complete_3000"
            decision = extension
        phase_sum = {
            key: float(sum(window.timing.get(key, 0.0) for window in windows))
            for key in (
                "data_prepare_seconds",
                "transfer_seconds",
                "update_seconds",
                "sync_seconds",
                "complete_dev_seconds",
                "save_seconds",
                "training_wall_seconds",
            )
        }
        timing = {
            **phase_sum,
            "window_construction_seconds": float(window_construction_seconds),
            "source_validation_seconds": float(source_validation_seconds),
            "total_wall_seconds": float(time.perf_counter() - run_start),
            "timing_scope": (
                "wall includes plan/config validation, source validation, construction, "
                "training, full-dev evaluation, saves and summary; per-update phases are "
                "also recorded separately"
            ),
        }
        manifest = _run_manifest(
            plan=plan,
            config=config,
            windows=windows,
            status=status,
            source_run=str(source_run) if source_run is not None else None,
            extension=decision,
            budget_limited=budget_limited,
            timing=timing,
        )
        _atomic_json(output_path / "run.json", manifest)
        return manifest
    except Exception as error:
        stage = getattr(error, "stage", stage) or stage
        completed = max((window.updates_done for window in windows), default=0)
        attempted = completed
        if current_window is not None:
            # A completed T2 must not inflate the count of a failing T10.
            active = next((w for w in windows if w.window_name == current_window), None)
            completed = active.updates_done if active is not None else 0
            attempted = completed
            detail_path = output_path / "windows" / current_window / "failure.json"
            if detail_path.is_file():
                detail = json.loads(detail_path.read_text(encoding="utf-8"))
                stage = detail["stage"]
                completed = detail["completed_updates"]
                attempted = detail["attempted_updates"]
        _write_run_failure(
            output_path,
            stage=stage,
            plan=plan,
            config=config,
            error=error,
            window=current_window,
            attempted_updates=attempted,
            completed_updates=completed,
        )
        raise


__all__ = [
    "DEFAULT_EVAL_EVERY",
    "EXTENSION_DENOMINATOR_FLOOR",
    "EXTENSION_THRESHOLD",
    "PILOT_CHECKPOINT_KIND",
    "PILOT_CHECKPOINT_SCHEMA",
    "PILOT_RUN_SCHEMA",
    "PilotTrainingConfig",
    "PilotTrainingError",
    "PilotWindow",
    "backend_info",
    "budget_limited_from_histories",
    "configure_backend",
    "evaluate_dev",
    "extension_decision_from_histories",
    "extension_ratio",
    "group_equal_metric",
    "run_pilot",
    "seed_everything",
]
