"""Frozen UCF101 train/select training and selection for the G4L protocol.

This module has no path to an evaluation or test split.  It consumes only the
completed train and selection caches produced by :mod:`ucf_public`, computes
the two-frame Horn--Schunck offset from history frames, and trains the
FlowResidual model with an unclipped MSE objective.  Selection metrics use the
clipped forecast and action-balanced aggregation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .flow_residual import FlowResidual, flow_from_history, optimizer, step
from .public_models import state_hash
from .ucf_public import order_for_updates, sha_file


HORIZON = 10
BATCH_SIZE = 8
DEFAULT_UPDATES = 3000
DEFAULT_INTERVAL = 150
WINDOWS = (2, 10)
ALLOWED_UPDATES = (150, 3000)


def _need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _digest(value: Any, field: str) -> str:
    _need(isinstance(value, str) and len(value) == 64 and
          all(char in "0123456789abcdef" for char in value), field)
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _as_uint8_history(frames: np.ndarray) -> np.ndarray:
    _need(isinstance(frames, np.ndarray) and frames.dtype == np.float32 and
          frames.ndim == 5 and frames.shape[1:] == (20, 1, 64, 64), "frames")
    history = np.rint(frames[:, :10] * np.float32(255)).astype(np.uint8)
    _need(np.array_equal(history.astype(np.float32) / np.float32(255),
                         frames[:, :10]), "history quantization")
    return np.ascontiguousarray(history)


def flow_cache(frames: np.ndarray) -> np.ndarray:
    """Compute offsets from the first ten frames only.

    The explicit history slice and a future-mutation check in the tests make
    the no-target-access boundary auditable.
    """
    history = _as_uint8_history(frames)
    offset = flow_from_history(history)
    _need(offset.dtype == np.float32 and offset.shape == (len(frames), 10, 1, 64, 64)
          and np.isfinite(offset).all() and 0 <= offset.min() <= offset.max() <= 1,
          "flow cache")
    return np.ascontiguousarray(offset, dtype=np.float32)


def _batch(frames: np.ndarray, offsets: np.ndarray, indices: np.ndarray,
           window: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _need(window in WINDOWS and indices.ndim == 1 and len(indices) > 0, "batch")
    _need(frames.shape[0] == offsets.shape[0], "batch rows")
    _need(np.all((indices >= 0) & (indices < len(frames))), "batch indices")
    x = torch.from_numpy(np.ascontiguousarray(frames[indices, 10-window:10])).to(
        device=device, dtype=torch.float32)
    flow = torch.from_numpy(np.ascontiguousarray(offsets[indices])).to(
        device=device, dtype=torch.float32)
    target = torch.from_numpy(np.ascontiguousarray(frames[indices, 10:])).to(
        device=device, dtype=torch.float32)
    _need(tuple(x.shape[1:]) == (window, 1, 64, 64) and
          tuple(flow.shape[1:]) == (10, 1, 64, 64) and
          tuple(target.shape[1:]) == (10, 1, 64, 64), "batch layout")
    return x, flow, target


def _action_metrics(rows: list[dict[str, Any]], sample_mse: np.ndarray) -> tuple[list[dict[str, Any]], float]:
    _need(len(rows) == len(sample_mse) and sample_mse.ndim == 1 and
          np.isfinite(sample_mse).all(), "metric rows")
    groups: dict[str, list[float]] = {}
    for row, value in zip(rows, sample_mse.tolist(), strict=True):
        action = row["action"]
        groups.setdefault(action, []).append(float(value))
    _need(len(groups) == 101, "action coverage")
    action_rows = [dict(action=action, count=len(values), mse=float(statistics.mean(values)))
                   for action, values in sorted(groups.items())]
    score = float(statistics.mean(row["mse"] for row in action_rows))
    return action_rows, score


@torch.no_grad()
def evaluate(model: FlowResidual, rows: list[dict[str, Any]], frames: np.ndarray,
             offsets: np.ndarray, device: torch.device, *, step_index: int,
             split: str, batch_size: int = BATCH_SIZE) -> dict[str, Any]:
    """Evaluate one cached split with action-balanced aggregation."""
    _need(split == "selection" and len(rows) == 298, "selection only")
    _need(model.window in WINDOWS and frames.shape[0] == len(rows), "evaluation data")
    was_training = model.training
    model.eval()
    values: list[np.ndarray] = []
    for start in range(0, len(rows), batch_size):
        ids = np.arange(start, min(start + batch_size, len(rows)), dtype=np.int64)
        x, flow, target = _batch(frames, offsets, ids, model.window, device)
        pred = model.predict(x, flow)
        mse = (pred - target).square().mean(dim=(1, 2, 3, 4)).detach().cpu().numpy()
        values.append(mse.astype(np.float64, copy=False))
    sample = np.concatenate(values)
    _need(len(sample) == len(rows) and np.isfinite(sample).all(), "selection output")
    action_rows, score = _action_metrics(rows, sample)
    result = {
        "schema": "ucf101_selection_metrics_v1",
        "split": "selection",
        "window": model.window,
        "step": step_index,
        "sample_count": len(rows),
        "action_count": len(action_rows),
        "action_balanced_mse": score,
        "samples": [
            {"position": row["position"], "sample_id": row["sample_id"],
             "action": row["action"], "mse": float(value)}
            for row, value in zip(rows, sample.tolist(), strict=True)
        ],
        "actions": action_rows,
    }
    if was_training:
        model.train()
    return result


def _cpu_optimizer_state(opt: torch.optim.Optimizer) -> dict[str, Any]:
    state = copy.deepcopy(opt.state_dict())
    for values in state["state"].values():
        for key, value in list(values.items()):
            if isinstance(value, torch.Tensor):
                values[key] = value.detach().cpu()
    return state


def _save_checkpoint(path: Path, model: FlowResidual, opt: torch.optim.Optimizer,
                     order: np.ndarray, step_index: int, report: dict[str, Any]) -> str:
    _need(not path.exists(), "checkpoint overwrite")
    weights = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "schema": "ucf101_flow_residual_checkpoint_v1",
        "spec": dict(model.spec.__dict__),
        "step": step_index,
        "weights": weights,
        "optimizer": _cpu_optimizer_state(opt),
        "order_sha256": hashlib.sha256(order.astype("<i8", copy=False).tobytes()).hexdigest(),
        "model_sha256": state_hash(model),
        "selection_step": report["step"],
        "selection_mse": report["action_balanced_mse"],
    }
    with path.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return sha_file(path)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("xb", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def train_case(train_rows: list[dict[str, Any]], train_frames: np.ndarray,
               selection_rows: list[dict[str, Any]], selection_frames: np.ndarray,
               *, seed: int, window: int, updates: int = DEFAULT_UPDATES,
               interval: int = DEFAULT_INTERVAL, device: str = "cpu",
               manifest_sha256: str, config_sha256: str,
               output: str | os.PathLike[str]) -> dict[str, Any]:
    """Train one frozen seed/window case and save auditable checkpoints."""
    _need(type(seed) is int and 0 <= seed < 2**63, "seed")
    _need(window in WINDOWS and type(updates) is int and updates in ALLOWED_UPDATES and
          type(interval) is int and interval > 0 and updates % interval == 0,
          "training schedule")
    _digest(manifest_sha256, "manifest sha256")
    _digest(config_sha256, "config sha256")
    _need(len(train_rows) == 1390 and len(selection_rows) == 298 and
          train_frames.shape[0] == 1390 and selection_frames.shape[0] == 298,
          "UCF101 split sizes")
    _need(all(row["role"] == "train" for row in train_rows) and
          all(row["role"] == "selection" for row in selection_rows), "split roles")
    target = Path(output).resolve()
    _need(not target.exists(), "run directory already exists")
    target.mkdir(parents=True)
    dev = torch.device(device)
    _need(dev.type in ("cpu", "cuda") and (dev.type != "cuda" or torch.cuda.is_available()),
          "device")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    order = order_for_updates(len(train_rows), seed, updates, BATCH_SIZE)
    train_offset = flow_cache(train_frames)
    select_offset = flow_cache(selection_frames)
    model = FlowResidual(window, seed, dataset="UCF101",
                         manifest_sha256=manifest_sha256,
                         config_sha256=config_sha256).to(dev)
    opt = optimizer(model)
    metrics: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    began = time.monotonic()
    for step_index in range(0, updates + 1):
        if step_index == 0 or step_index % interval == 0:
            selected = evaluate(model, selection_rows, selection_frames, select_offset,
                                dev, step_index=step_index, split="selection")
            metrics.append(selected)
            checkpoint = target / f"checkpoint-{step_index:04d}.pt"
            checkpoints.append({"step": step_index, "path": checkpoint.name,
                                "sha256": _save_checkpoint(checkpoint, model, opt,
                                                            order, step_index, selected)})
        if step_index == updates:
            break
        ids = order[step_index * BATCH_SIZE:(step_index + 1) * BATCH_SIZE]
        _need(len(ids) == BATCH_SIZE, "order length")
        x, flow, target_y = _batch(train_frames, train_offset, ids, window, dev)
        step(model, opt, x, flow, target_y)
    _sync(dev)
    metrics_path = target / "selection_metrics.jsonl"
    _write_jsonl(metrics_path, metrics)
    manifest = {
        "schema": "ucf101_flow_residual_run_v1",
        "dataset": "UCF101", "seed": seed, "window": window,
        "updates": updates, "interval": interval, "batch_size": BATCH_SIZE,
        "schedule": "pilot_150" if updates == 150 else "formal_3000",
        "device": str(dev), "manifest_sha256": manifest_sha256,
        "config_sha256": config_sha256, "order_sha256": hashlib.sha256(
            order.astype("<i8", copy=False).tobytes()).hexdigest(),
        "checkpoint_count": len(checkpoints), "checkpoints": checkpoints,
        "metrics_sha256": sha_file(metrics_path),
        "elapsed_s": time.monotonic() - began,
    }
    with (target / "run.json").open("xb", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return manifest


__all__ = ["ALLOWED_UPDATES", "BATCH_SIZE", "DEFAULT_INTERVAL", "DEFAULT_UPDATES", "HORIZON",
           "flow_cache", "evaluate", "train_case"]
