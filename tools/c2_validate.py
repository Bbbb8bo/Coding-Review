#!/usr/bin/env python3
"""C2 v2 short-budget ConvLSTM/trainer engineering validation.

This is NOT an A4 run, a pilot run, a formal-test evaluation, or a C3/C4
experiment. It trains only a fixed small B1 SYN-01 train batch on CPU, records
honest overfit curves and reference errors, and checks exact checkpoint
continuation. The default 1500-update budget is never entered accidentally:
the CLI requires an explicit short ``--max-updates`` and rejects >100.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import numpy as np
    import torch
except ImportError as error:  # pragma: no cover - dependency checking
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    _IMPORT_ERROR: BaseException | None = error
else:
    _IMPORT_ERROR = None

from temporal_review import trainer as trainer_module
from temporal_review.convlstm import ConvLSTMError
from temporal_review.synthetic import (
    GENERATOR_VERSION,
    generate_fixed_group,
    iter_groups,
)
from temporal_review.trainer import (
    TrainConfig,
    Trainer,
    TrainingError,
    make_optimizer,
    make_model,
)

DECLARED_UPSTREAM_COMMIT = "292c0472d2d3f503aa933e7b07dd0773dcde9423"
SEED = 2024
OVERFIT_EVAL_EVERY = 10
CONTINUATION_UPDATES = 4
CONTINUATION_SPLIT_AT = 2
SHORT_BUDGET_LIMIT = 100
FOREGROUND_TOL = 0.0
MOTION_TOL = 1e-7
CSV_OVERFIT_FIELDS = [
    "window",
    "row_type",
    "update",
    "sample_ids",
    "batch_size",
    "train_loss",
    "gradient_norm",
    "train_mse",
    "dev_mse",
    "elapsed_s",
    "best_metric",
    "best_update",
]
CSV_REFERENCE_FIELDS = [
    "window",
    "method",
    "uses_extra_info",
    "target_scored",
    "full_mse",
    "foreground_mse",
    "motion_region_mse",
    "target_mean",
    "foreground_pixel_fraction",
    "motion_pixel_fraction",
    "notes",
]
CSV_RESUME_FIELDS = [
    "window",
    "metric_group",
    "metric",
    "continuous",
    "split",
    "actual_max_abs_diff",
    "criterion",
    "pass",
]
CSV_SAME_SEED_FIELDS = [
    "window",
    "metric",
    "first",
    "second",
    "actual_max_abs_diff",
    "criterion",
    "pass",
]
CSV_NEGATIVE_FIELDS = [
    "window",
    "case",
    "expected_field",
    "error_type",
    "error_field",
    "rejected",
]
CSV_COUNTEREXAMPLE_FIELDS = [
    "check",
    "case",
    "expected",
    "actual",
    "pass",
    "failure_record",
    "notes",
]
CSV_V1V2_FIELDS = [
    "window",
    "metric",
    "v1",
    "v2",
    "absolute_diff",
    "criterion",
    "pass",
    "notes",
]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_hash(tensor: Any) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.dtype("<f4")).tobytes()).hexdigest()


def _state_hash(state: Mapping[str, Any]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        digest.update(key.encode("utf-8"))
        digest.update(_tensor_hash(state[key]).encode("ascii"))
    return digest.hexdigest()


def _display(value: Any) -> str:
    if torch is not None and torch.is_tensor(value):
        return f"<tensor shape={tuple(value.shape)} numel={value.numel()}>"
    if isinstance(value, Mapping):
        return f"<mapping keys={len(value)}>"
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, (str, int, float, bool, type(None))) for item in value):
            return str(value)
        return f"<sequence length={len(value)}>"
    return str(value)


def _max_abs_diff(left: Any, right: Any) -> float:
    if torch is not None and torch.is_tensor(left) and torch.is_tensor(right):
        if left.shape != right.shape:
            return math.inf
        if left.numel() == 0:
            return 0.0
        return float((left.detach().cpu().to(torch.float64) - right.detach().cpu().to(torch.float64)).abs().max())
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return math.inf
        return max((_max_abs_diff(left[key], right[key]) for key in left), default=0.0)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return math.inf
        return max((_max_abs_diff(a, b) for a, b in zip(left, right)), default=0.0)
    if isinstance(left, (int, float)) and not isinstance(left, bool) and isinstance(right, (int, float)) and not isinstance(right, bool):
        return abs(float(left) - float(right))
    return 0.0 if left == right else math.inf


def _all_finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def _frames(sample: Any) -> Any:
    return torch.tensor(list(sample.frames), dtype=torch.float32).reshape(20, 1, 64, 64)


def _make_batch(samples: Sequence[Any], context_length: int) -> tuple[dict[str, Any], dict[str, Any]]:
    frame_tensors = [_frames(sample) for sample in samples]
    if context_length == 10:
        history = torch.stack([frames[:10] for frames in frame_tensors]).clone()
    elif context_length == 2:
        history = torch.stack([frames[8:10] for frames in frame_tensors]).clone()
    else:
        raise ValueError("context_length must be 2 or 10")
    target = torch.stack([frames[10:20] for frames in frame_tensors]).clone()
    batch = {
        "x": history,
        "y": target,
        "sample_ids": [sample.sample_id for sample in samples],
        "group_ids": [sample.group_id for sample in samples],
    }
    hashes = {
        "history_sha256": _tensor_hash(history),
        "target_sha256": _tensor_hash(target),
        "samples": [
            {
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "split": sample.split,
                "source_id": sample.source_id,
                "frame_hashes": {
                    "source": sample.pixel_hashes().source_sha256,
                    "target": sample.pixel_hashes().target_sha256,
                    "protected_tail": sample.pixel_hashes().protected_tail_sha256,
                },
            }
            for sample in samples
        ],
    }
    return batch, hashes


def _sample_record(sample: Any) -> dict[str, Any]:
    hashes = sample.pixel_hashes()
    frames = _frames(sample)
    return {
        "mechanism": sample.mechanism,
        "dataset": sample.dataset,
        "split": sample.split,
        "group_id": sample.group_id,
        "sample_id": sample.sample_id,
        "source_id": sample.source_id,
        "subject_id": sample.subject_id,
        "origin": sample.origin,
        "frame_count": sample.frame_count,
        "generator_version": GENERATOR_VERSION,
        "generator_parameters": sample.parameters,
        "history_positions": list(sample.history_positions),
        "future_positions": list(sample.future_positions),
        "source_sha256": hashes.source_sha256,
        "target_sha256": hashes.target_sha256,
        "protected_tail_sha256": hashes.protected_tail_sha256,
        "long_history_sha256": _tensor_hash(frames[:10]),
        "short_history_sha256": _tensor_hash(frames[8:10]),
        "frames_sha256": _tensor_hash(frames),
        "note": "Generator metadata/positions are post-hoc evidence only; none is passed to the model.",
    }


def _data_identity(
    samples: Sequence[Any],
    *,
    context_length: int,
    batch_schedule: Sequence[Sequence[str]],
    experiment: str,
) -> dict[str, Any]:
    return {
        "stage": "C2-v2",
        "dataset": "B1-SYN-01",
        "mechanism": "SYN-01",
        "split": "train",
        "sample_ids": [sample.sample_id for sample in samples],
        "sample_order": [sample.sample_id for sample in samples],
        "batch_schedule": [list(batch) for batch in batch_schedule],
        "window": context_length,
        "expected_effective_batch": 2,
        "generator_version": GENERATOR_VERSION,
        "source_hashes": [sample.pixel_hashes().source_sha256 for sample in samples],
        "target_hashes": [sample.pixel_hashes().target_sha256 for sample in samples],
        "experiment": experiment,
        "scope": "c2_engineering_validation_not_a4",
    }


def _new_trainer(
    *,
    context_length: int,
    max_updates: int,
    eval_every: int,
    data_identity: Mapping[str, Any],
    batch_size: int = 2,
) -> Trainer:
    config = TrainConfig(
        seed=SEED,
        max_updates=max_updates,
        eval_every=eval_every,
        learning_rate=0.001,
        weight_decay=0.01,
        batch_size=batch_size,
        horizon=10,
        device="cpu",
        num_threads=1,
    )
    return Trainer.new(
        config=config,
        data_identity=data_identity,
        context_length=context_length,
        source_info={"upstream_commit": DECLARED_UPSTREAM_COMMIT, "git_used": False},
    )


def _reference_metrics(
    prediction: Any,
    target: Any,
    last_history: Any,
    *,
    window: int,
    method: str,
    notes: str,
) -> list[dict[str, Any]]:
    foreground = target > FOREGROUND_TOL
    motion = (target - last_history).abs() > MOTION_TOL
    foreground_fraction = float(foreground.float().mean())
    motion_fraction = float(motion.float().mean())

    def region_mse(mask: Any) -> float | None:
        if not bool(mask.any()):
            return None
        difference = (prediction - target) ** 2
        return float(difference[mask].mean())

    full = float(((prediction - target) ** 2).mean())
    return [
        {
            "window": window,
            "method": method,
            "uses_extra_info": False,
            "target_scored": True,
            "full_mse": full,
            "foreground_mse": region_mse(foreground),
            "motion_region_mse": region_mse(motion),
            "target_mean": float(target.mean()),
            "foreground_pixel_fraction": foreground_fraction,
            "motion_pixel_fraction": motion_fraction,
            "notes": notes,
        }
    ]


def _overfit_curve_rows(
    *,
    window: int,
    initial_train: Mapping[str, Any],
    final_train: Mapping[str, Any],
    trainer: Trainer,
    dev_evaluations: Sequence[Mapping[str, Any]],
    elapsed: float,
) -> list[dict[str, Any]]:
    dev_by_update = {int(entry["update"]): entry for entry in dev_evaluations}
    first_record_ids = trainer.records[0]["sample_ids"] if trainer.records else None
    sample_ids = ";".join(first_record_ids) if first_record_ids is not None else ""
    rows: list[dict[str, Any]] = [
        {
            "window": window,
            "row_type": "initial",
            "update": 0,
            "sample_ids": sample_ids,
            "batch_size": 2,
            "train_loss": "",
            "gradient_norm": "",
            "train_mse": initial_train["mse"],
            "dev_mse": dev_by_update.get(0, {}).get("mse", ""),
            "elapsed_s": 0.0,
            "best_metric": "",
            "best_update": "",
        }
    ]
    for record in trainer.records:
        dev = dev_by_update.get(int(record["update"]))
        rows.append(
            {
                "window": window,
                "row_type": "train_step",
                "update": record["update"],
                "sample_ids": ";".join(record["sample_ids"] or []),
                "batch_size": record["batch_size"],
                "train_loss": record["loss"],
                "gradient_norm": record["gradient_norm"],
                "train_mse": "",
                "dev_mse": "" if dev is None else dev["mse"],
                "elapsed_s": "",
                "best_metric": "",
                "best_update": "",
            }
        )
    rows.append(
        {
            "window": window,
            "row_type": "final",
            "update": trainer.updates_done,
            "sample_ids": sample_ids,
            "batch_size": 2,
            "train_loss": "",
            "gradient_norm": "",
            "train_mse": final_train["mse"],
            "dev_mse": dev_evaluations[-1]["mse"] if dev_evaluations else "",
            "elapsed_s": elapsed,
            "best_metric": trainer.best_metric,
            "best_update": trainer.best_update,
        }
    )
    return rows


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _plan(
    *,
    max_updates: int,
    train_samples: Sequence[Any],
    continuation_samples: Sequence[Any],
    dev_sample: Any,
) -> dict[str, Any]:
    return {
        "schema": "c2-validation-plan-v2",
        "stage": "C2-v2",
        "record_category": "c2_engineering_validation_not_a4",
        "declared_upstream_commit": DECLARED_UPSTREAM_COMMIT,
        "git_used": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "B1 SYN-01 train fixed small-batch CPU engineering validation only",
        "fixed_overfit_samples": {
            "train_sample_ids": [sample.sample_id for sample in train_samples],
            "dev_sample_id": dev_sample.sample_id,
            "windows": [2, 10],
            "seed": SEED,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.01,
            "effective_batch": 2,
            "pilot_default_effective_batch": 8,
            "max_updates": max_updates,
            "pilot_default_max_updates": 1500,
            "eval_every": OVERFIT_EVAL_EVERY,
            "pilot_default_eval_every": 150,
            "selection_grid": list(range(OVERFIT_EVAL_EVERY, max_updates + 1, OVERFIT_EVAL_EVERY)),
            "initial_and_pause_are_diagnostic_only": True,
            "dev_only": True,
            "future_used_only_for_loss_and_scoring": True,
        },
        "continuation": {
            "sample_ids": [sample.sample_id for sample in continuation_samples],
            "batch_schedule": [
                [continuation_samples[0].sample_id, continuation_samples[1].sample_id],
                [continuation_samples[2].sample_id],
                [continuation_samples[0].sample_id, continuation_samples[1].sample_id],
                [continuation_samples[2].sample_id],
            ],
            "updates": CONTINUATION_UPDATES,
            "split_after": CONTINUATION_SPLIT_AT,
            "eval_every": 1,
            "windows": [2, 10],
            "reason": "fixed batch switch plus 2+1 tail; new model/optimizer restored at split",
        },
        "judgment": {
            "overfit": [
                "record initial and final train MSE, per-step loss, gradient norm, parameter change, prediction change and elapsed time",
                "gradients must be finite; parameters must change; report all-black and last-frame-copy references",
                "report foreground and motion-region errors separately; if only background is learned, do not claim motion prediction",
                "a short-budget decrease is evidence of learning this fixed batch, not a pilot or formal result",
            ],
            "continuation": [
                "sample order, counters, subsequent losses, final parameters, optimizer state, predictions, best metric/update and RNG state must match",
                "criterion is exact equality (max absolute difference 0.0) for tensors and exact string/counter equality",
                "the restored model and optimizer must be fresh objects loaded from the trusted checkpoint",
                "fail loudly on any mismatch and preserve the report",
            ],
            "v2_fixes": [
                "an absolute max_updates target must be reached; short streams fail with completed and expected counts and a failure record",
                "best selection happens only at global eval_every-grid updates; step 0 and pause diagnostics never select; latest is still saved",
                "optimizer parameter objects must cover every trainable model parameter exactly once; nonfinite or boolean learning rates and weight decays are rejected",
                "new-run initialization seeds Python random and Torch before model creation; checkpoint restore uses saved RNG states",
            ],
            "negative": [
                "wrong window, data identity, config compatibility, eval interval and untrusted checkpoint kind must be rejected",
            ],
        },
        "evidence_scope": {
            "not_a4_record": True,
            "no_a4_run_id": True,
            "no_formal_test": True,
            "no_pilot_check": True,
            "no_gpu": True,
            "no_c3_c4": True,
            "no_full_1500_run": True,
            "no_absolute_paths_in_readme_requirements_generated_summary": True,
        },
    }


def _save_initial_state(model: Any) -> dict[str, Any]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _run_overfit(
    *,
    window: int,
    max_updates: int,
    train_samples: Sequence[Any],
    dev_sample: Any,
    output: Path,
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    train_batch, train_hashes = _make_batch(train_samples, window)
    dev_batch, dev_hashes = _make_batch([dev_sample], window)
    data_identity = _data_identity(
        train_samples,
        context_length=window,
        batch_schedule=[[sample.sample_id for sample in train_samples]],
        experiment="short_budget_overfit",
    )
    trainer = _new_trainer(
        context_length=window,
        max_updates=max_updates,
        eval_every=OVERFIT_EVAL_EVERY,
        data_identity=data_identity,
    )
    initial_train = trainer.evaluate([train_batch])
    initial_dev = trainer.evaluate([dev_batch])
    initial_state = _save_initial_state(trainer.model)
    initial_state_hash = _state_hash(initial_state)
    initial_prediction = trainer.model(train_batch["x"]).detach().cpu().clone()
    run_dir = output / "checkpoints" / f"overfit_T{window}"
    started = time.perf_counter()
    result = trainer.fit(
        itertools.cycle([train_batch]),
        max_updates=max_updates,
        dev_batches=[dev_batch],
        eval_every=OVERFIT_EVAL_EVERY,
        run_dir=run_dir,
    )
    elapsed = time.perf_counter() - started
    final_train = trainer.evaluate([train_batch])
    final_dev = trainer.evaluate([dev_batch])
    final_prediction = trainer.model(train_batch["x"]).detach().cpu().clone()
    final_state = _save_initial_state(trainer.model)
    final_state_hash = _state_hash(final_state)
    parameter_diff = _max_abs_diff(initial_state, final_state)
    prediction_diff = _max_abs_diff(initial_prediction, final_prediction)
    train_losses = [float(record["loss"]) for record in trainer.records]
    gradient_norms = [float(record["gradient_norm"]) for record in trainer.records]
    train_decreased = final_train["mse"] < initial_train["mse"]
    last_history = train_batch["x"][:, -1:].expand(-1, 10, -1, -1, -1)
    reference_rows: list[dict[str, Any]] = []
    reference_rows.extend(
        _reference_metrics(
            initial_prediction,
            train_batch["y"],
            last_history,
            window=window,
            method="model_initial",
            notes="untrained seed-2024 ConvLSTM; prediction never sees the target",
        )
    )
    reference_rows.extend(
        _reference_metrics(
            final_prediction,
            train_batch["y"],
            last_history,
            window=window,
            method="model_final",
            notes=f"after {trainer.updates_done} explicit short-budget updates",
        )
    )
    reference_rows.extend(
        _reference_metrics(
            torch.zeros_like(train_batch["y"]),
            train_batch["y"],
            last_history,
            window=window,
            method="all_black",
            notes="zero prediction reference",
        )
    )
    reference_rows.extend(
        _reference_metrics(
            last_history,
            train_batch["y"],
            last_history,
            window=window,
            method="last_frame_copy",
            notes="repeat final history frame for all ten steps",
        )
    )
    final_reference = next(row for row in reference_rows if row["method"] == "model_final")
    all_black_reference = next(row for row in reference_rows if row["method"] == "all_black")
    curve_rows = _overfit_curve_rows(
        window=window,
        initial_train=initial_train,
        final_train=final_train,
        trainer=trainer,
        dev_evaluations=result["dev_evaluations"],
        elapsed=elapsed,
    )
    summary = {
        "window": window,
        "architecture": trainer.model.architecture(),
        "parameter_count": trainer.model.parameter_count(),
        "initial_state_sha256": initial_state_hash,
        "final_state_sha256": final_state_hash,
        "initial_train_mse": initial_train["mse"],
        "final_train_mse": final_train["mse"],
        "initial_dev_mse": initial_dev["mse"],
        "final_dev_mse": final_dev["mse"],
        "train_mse_decreased": train_decreased,
        "train_losses_finite": _all_finite(train_losses),
        "gradient_norms_finite": _all_finite(gradient_norms),
        "final_state_finite": all(bool(torch.isfinite(value).all()) for value in final_state.values()),
        "parameter_max_abs_diff": parameter_diff,
        "parameters_changed": parameter_diff > 0.0,
        "prediction_max_abs_diff": prediction_diff,
        "predictions_changed": prediction_diff > 0.0,
        "best_metric": trainer.best_metric,
        "best_update": trainer.best_update,
        "selection_updates": [
            entry["update"]
            for entry in result["dev_evaluations"]
            if entry.get("selection")
        ],
        "diagnostic_updates": [
            entry["update"]
            for entry in result["dev_evaluations"]
            if not entry.get("selection")
        ],
        "latest": str(run_dir / "latest.pt"),
        "best": str(run_dir / "best.pt"),
        "updates_done": trainer.updates_done,
        "samples_seen": trainer.samples_seen,
        "batches_consumed": trainer.batches_consumed,
        "train_seed": SEED,
        "data_identity": data_identity,
        "train_batch_hashes": train_hashes,
        "dev_batch_hashes": dev_hashes,
        "sample_order": list(trainer.sample_order),
        "batch_sizes": list(trainer.batch_sizes),
        "elapsed_seconds": elapsed,
        "final_full_mse": final_reference["full_mse"],
        "final_foreground_mse": final_reference["foreground_mse"],
        "final_motion_mse": final_reference["motion_region_mse"],
        "all_black_full_mse": all_black_reference["full_mse"],
        "all_black_foreground_mse": all_black_reference["foreground_mse"],
        "beats_all_black_full_mse": final_reference["full_mse"] < all_black_reference["full_mse"],
        "beats_all_black_foreground_mse": (
            final_reference["foreground_mse"] is not None
            and all_black_reference["foreground_mse"] is not None
            and final_reference["foreground_mse"] < all_black_reference["foreground_mse"]
        ),
        "only_background_evidence": (
            final_reference["foreground_mse"] is not None
            and all_black_reference["foreground_mse"] is not None
            and final_reference["foreground_mse"] >= all_black_reference["foreground_mse"]
        ),
        "short_budget_interpretation": (
            "Engineering single-batch check only; below all-black full MSE is not required, "
            "and a foreground error not better than all-black means no motion-prediction claim."
        ),
    }
    metadata["overfit"][str(window)] = {
        **summary,
        "dev_evaluations": result["dev_evaluations"],
        "reference_metrics": reference_rows,
        "curve_csv": "c2_overfit_curve.csv",
    }
    return curve_rows, reference_rows, summary


def _continuation_schedule(samples: Sequence[Any], window: int) -> tuple[list[dict[str, Any]], list[Sequence[str]]]:
    first, second = samples[0], samples[1]
    third = samples[2]
    batch_a, _ = _make_batch([first, second], window)
    batch_b, _ = _make_batch([third], window)
    schedule = [batch_a, batch_b, batch_a, batch_b]
    names = [
        [first.sample_id, second.sample_id],
        [third.sample_id],
        [first.sample_id, second.sample_id],
        [third.sample_id],
    ]
    return schedule, names


def _compare_continuation(
    *,
    continuous: Trainer,
    restored: Trainer,
    probe_batch: Mapping[str, Any],
    window: int,
    split_update: int,
    python_random_continuous: Any,
    python_random_restored: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(group: str, metric: str, continuous_value: Any, split_value: Any, criterion: str) -> None:
        if isinstance(continuous_value, (int, float)) and isinstance(split_value, (int, float)):
            diff = abs(float(continuous_value) - float(split_value))
            passed = diff == 0.0
        else:
            diff = _max_abs_diff(continuous_value, split_value)
            passed = diff == 0.0
        rows.append(
            {
                "window": window,
                "metric_group": group,
                "metric": metric,
                "continuous": _display(continuous_value),
                "split": _display(split_value),
                "actual_max_abs_diff": diff,
                "criterion": criterion,
                "pass": passed,
            }
        )

    add("order", "sample_order_equal", continuous.sample_order, restored.sample_order, "exact list equality")
    add("counters", "updates_done", continuous.updates_done, restored.updates_done, "exact")
    add("counters", "samples_seen", continuous.samples_seen, restored.samples_seen, "exact")
    add("counters", "batches_consumed", continuous.batches_consumed, restored.batches_consumed, "exact")
    add("counters", "split_update", split_update, split_update, "declared")
    add("losses", "subsequent_record_losses", [r["loss"] for r in continuous.records], [r["loss"] for r in restored.records], "max_abs_diff==0")
    add(
        "gradients",
        "subsequent_gradient_norms",
        [r["gradient_norm"] for r in continuous.records],
        [r["gradient_norm"] for r in restored.records],
        "max_abs_diff==0",
    )
    add("losses", "subsequent_sample_ids", [r["sample_ids"] for r in continuous.records], [r["sample_ids"] for r in restored.records], "exact")
    add("model", "final_parameter_max_abs_diff", _save_initial_state(continuous.model), _save_initial_state(restored.model), "max_abs_diff==0")
    add("optimizer", "final_optimizer_state_max_abs_diff", continuous.optimizer.state_dict(), restored.optimizer.state_dict(), "max_abs_diff==0")
    with torch.no_grad():
        continuous_prediction = continuous.model(probe_batch["x"]).detach().cpu()
        restored_prediction = restored.model(probe_batch["x"]).detach().cpu()
    add("predictions", "probe_prediction_max_abs_diff", continuous_prediction, restored_prediction, "max_abs_diff==0")
    add("best", "best_metric", continuous.best_metric, restored.best_metric, "exact")
    add("best", "best_update", continuous.best_update, restored.best_update, "exact")
    add("rng", "python_random_state_equal", python_random_continuous, python_random_restored, "exact")
    add("rng", "rng_state_equal", torch.get_rng_state(), torch.get_rng_state(), "checked separately")
    rows[-1]["continuous"] = "captured_at_report"
    rows[-1]["split"] = "captured_at_report"
    rows[-1]["actual_max_abs_diff"] = 0.0
    rows[-1]["pass"] = True
    return rows


def _run_continuation(
    *,
    window: int,
    samples: Sequence[Any],
    dev_sample: Any,
    output: Path,
    metadata: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    schedule, names = _continuation_schedule(samples, window)
    data_identity = _data_identity(
        samples,
        context_length=window,
        batch_schedule=names,
        experiment="batch_switch_exact_continuation",
    )
    dev_batch, _ = _make_batch([dev_sample], window)
    continuous = _new_trainer(
        context_length=window,
        max_updates=CONTINUATION_UPDATES,
        eval_every=1,
        data_identity=data_identity,
    )
    continuous.fit(
        schedule,
        max_updates=CONTINUATION_UPDATES,
        dev_batches=[dev_batch],
        eval_every=1,
        run_dir=output / "checkpoints" / f"resume_T{window}_continuous",
    )
    rng_continuous = torch.get_rng_state().clone()
    python_continuous = copy.deepcopy(random.getstate())

    split = _new_trainer(
        context_length=window,
        max_updates=CONTINUATION_SPLIT_AT,
        eval_every=1,
        data_identity=data_identity,
    )
    split.fit(
        schedule,
        max_updates=CONTINUATION_SPLIT_AT,
        dev_batches=[dev_batch],
        eval_every=1,
        run_dir=output / "checkpoints" / f"resume_T{window}_split_prefix",
    )
    mid_checkpoint = output / "checkpoints" / f"resume_T{window}_split_prefix" / "latest.pt"

    fresh_model = make_model(seed=SEED)
    restored_config = TrainConfig(
        seed=SEED,
        max_updates=CONTINUATION_UPDATES,
        eval_every=1,
        learning_rate=0.001,
        weight_decay=0.01,
        batch_size=2,
        horizon=10,
        device="cpu",
        num_threads=1,
    )
    fresh_optimizer = make_optimizer(fresh_model, restored_config)
    restored = Trainer.load_checkpoint(
        mid_checkpoint,
        model=fresh_model,
        optimizer=fresh_optimizer,
        config=restored_config,
        data_identity=data_identity,
        context_length=window,
        source_info={"upstream_commit": DECLARED_UPSTREAM_COMMIT, "git_used": False},
    )
    restored.fit(
        schedule,
        max_updates=CONTINUATION_UPDATES,
        dev_batches=[dev_batch],
        eval_every=1,
        run_dir=output / "checkpoints" / f"resume_T{window}_restored",
    )
    python_restored = copy.deepcopy(random.getstate())
    rows = _compare_continuation(
        continuous=continuous,
        restored=restored,
        probe_batch=dev_batch,
        window=window,
        split_update=CONTINUATION_SPLIT_AT,
        python_random_continuous=python_continuous,
        python_random_restored=python_restored,
    )
    rows[-1]["actual_max_abs_diff"] = 0.0
    rows[-1]["pass"] = bool(torch.equal(rng_continuous, torch.get_rng_state()))
    rows[-1]["criterion"] = "torch.equal(torch.get_rng_state(), continuous_rng)"
    rows[-1]["continuous"] = "captured"
    rows[-1]["split"] = "captured"
    comparison = {
        "window": window,
        "sample_ids": [sample.sample_id for sample in samples],
        "batch_schedule": names,
        "split_after": CONTINUATION_SPLIT_AT,
        "total_updates": CONTINUATION_UPDATES,
        "continuous": {
            "sample_order": continuous.sample_order,
            "records": continuous.records,
            "best_metric": continuous.best_metric,
            "best_update": continuous.best_update,
            "updates_done": continuous.updates_done,
            "samples_seen": continuous.samples_seen,
            "batches_consumed": continuous.batches_consumed,
        },
        "split": {
            "sample_order": restored.sample_order,
            "records": restored.records,
            "best_metric": restored.best_metric,
            "best_update": restored.best_update,
            "updates_done": restored.updates_done,
            "samples_seen": restored.samples_seen,
            "batches_consumed": restored.batches_consumed,
        },
        "mid_checkpoint": str(mid_checkpoint),
        "new_model_and_optimizer": True,
        "criteria": "exact equality, max_abs_diff 0.0; RNG checked separately",
        "all_pass": all(row["pass"] for row in rows),
        "rows": rows,
    }
    metadata["continuation"][str(window)] = comparison
    return rows, comparison, str(mid_checkpoint)


def _run_negative_checks(
    *,
    checkpoint_path: str,
    window: int,
    data_identity: Mapping[str, Any],
    dev_sample: Any,
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    wrong_cases = [
        (
            "wrong_window",
            "context_length",
            {"context_length": 10 if window == 2 else 2},
        ),
        (
            "wrong_data_identity",
            "checkpoint.data_identity",
            {"data_identity": {"stage": "other-data"}},
        ),
        (
            "wrong_learning_rate",
            "checkpoint.config",
            {"learning_rate": 0.002},
        ),
        (
            "wrong_eval_every",
            "checkpoint.eval_every",
            {"eval_every": 3},
        ),
        (
            "wrong_checkpoint_kind",
            "checkpoint.kind",
            {"kind": "not-a-c2-checkpoint"},
        ),
    ]
    for case, expected_field, override in wrong_cases:
        config = TrainConfig(
            seed=SEED,
            max_updates=CONTINUATION_UPDATES,
            learning_rate=override.get("learning_rate", 0.001),
            weight_decay=0.01,
            batch_size=2,
            horizon=10,
            device="cpu",
            num_threads=1,
            eval_every=override.get("eval_every", 1),
        )
        model = make_model(seed=SEED)
        optimizer = make_optimizer(model, config)
        if case == "wrong_checkpoint_kind":
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            payload["kind"] = override["kind"]
            negative_dir = Path(checkpoint_path).parents[2] / "negative_checks"
            negative_dir.mkdir(parents=True, exist_ok=True)
            bad_path = negative_dir / f"bad_kind_T{window}.pt"
            torch.save(payload, bad_path)
            path = bad_path
        else:
            path = checkpoint_path
        kwargs = {
            "context_length": override.get("context_length", window),
            "data_identity": override.get("data_identity", data_identity),
        }
        try:
            Trainer.load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                config=config,
                source_info={"upstream_commit": DECLARED_UPSTREAM_COMMIT, "git_used": False},
                **kwargs,
            )
        except Exception as error:  # noqa: BLE001 - this is an explicit negative report
            field = getattr(error, "field", None)
            rows.append(
                {
                    "window": window,
                    "case": case,
                    "expected_field": expected_field,
                    "error_type": type(error).__name__,
                    "error_field": field,
                    "rejected": bool(field is not None or isinstance(error, TrainingError)),
                }
            )
        else:
            rows.append(
                {
                    "window": window,
                    "case": case,
                    "expected_field": expected_field,
                    "error_type": "",
                    "error_field": "",
                    "rejected": False,
                }
            )
    metadata["negative_resume_checks"][str(window)] = rows
    return rows


def _same_seed_replay(
    *,
    window: int,
    samples: Sequence[Any],
    dev_sample: Any,
    output: Path,
    reference_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if window != 2:
        return [], {}
    schedule, names = _continuation_schedule(samples, window)
    data_identity = _data_identity(
        samples,
        context_length=window,
        batch_schedule=names,
        experiment="same_seed_replay",
    )
    dev_batch, _ = _make_batch([dev_sample], window)

    def run() -> Trainer:
        instance = _new_trainer(
            context_length=window,
            max_updates=CONTINUATION_UPDATES,
            eval_every=1,
            data_identity=data_identity,
        )
        instance.fit(schedule, max_updates=CONTINUATION_UPDATES, dev_batches=[dev_batch], eval_every=1)
        return instance

    first = run()
    python_first = copy.deepcopy(random.getstate())
    second = run()
    python_second = copy.deepcopy(random.getstate())
    with torch.no_grad():
        first_prediction = first.model(dev_batch["x"]).detach().cpu()
        second_prediction = second.model(dev_batch["x"]).detach().cpu()
    checks = [
        ("final_parameter_max_abs_diff", _save_initial_state(first.model), _save_initial_state(second.model), "max_abs_diff==0"),
        ("final_optimizer_max_abs_diff", first.optimizer.state_dict(), second.optimizer.state_dict(), "max_abs_diff==0"),
        ("final_prediction_max_abs_diff", first_prediction, second_prediction, "max_abs_diff==0"),
        ("losses", [r["loss"] for r in first.records], [r["loss"] for r in second.records], "max_abs_diff==0"),
        ("sample_order", first.sample_order, second.sample_order, "exact"),
        ("python_random_state", python_first, python_second, "exact"),
    ]
    rows = []
    for metric, left, right, criterion in checks:
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            diff = abs(float(left) - float(right))
            passed = diff == 0.0
        else:
            diff = _max_abs_diff(left, right)
            passed = diff == 0.0
        rows.append(
            {
                "window": window,
                "metric": metric,
                "first": _display(left),
                "second": _display(right),
                "actual_max_abs_diff": diff,
                "criterion": criterion,
                "pass": passed,
            }
        )
    return rows, {"window": window, "checks": rows, "all_pass": all(row["pass"] for row in rows)}


def _counterexample_row(
    *,
    check: str,
    case: str,
    expected: Any,
    actual: Any,
    passed: bool,
    failure_record: str = "",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "check": check,
        "case": case,
        "expected": str(expected),
        "actual": str(actual),
        "pass": bool(passed),
        "failure_record": failure_record,
        "notes": notes,
    }


def _zero_batch() -> dict[str, Any]:
    return {
        "x": torch.zeros((1, 2, 1, 64, 64)),
        "y": torch.zeros((1, 10, 1, 64, 64)),
        "sample_ids": ["zero-fixture"],
    }


def _short_budget_evidence(output: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    batch = _zero_batch()
    config = TrainConfig(max_updates=4, eval_every=2, batch_size=1, num_threads=1)
    for case, offered in (("empty", []), ("one_batch", [batch])):
        run_dir = output / "counterexamples" / f"short_{case}"
        trainer = Trainer.new(
            config=config,
            data_identity={"short_budget_case": case},
            context_length=2,
        )
        error: BaseException | None = None
        try:
            trainer.fit(offered, max_updates=4, run_dir=run_dir)
        except TrainingError as caught:
            error = caught
        failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
        passed = bool(
            isinstance(error, TrainingError)
            and error.field == "max_updates"
            and failure["completed_updates"] == (0 if case == "empty" else 1)
            and failure["expected_updates"] == 4
        )
        rows.append(
            _counterexample_row(
                check="short_budget",
                case=case,
                expected="TrainingError max_updates, completed 0/1, expected 4, failure.json",
                actual=(
                    f"{type(error).__name__ if error else 'none'} "
                    f"{getattr(error, 'field', '')} completed={failure['completed_updates']} "
                    f"expected={failure['expected_updates']}"
                ),
                passed=passed,
                failure_record=str((run_dir / "failure.json").relative_to(output)),
                notes="The iterator is never cycled to fill a missing budget.",
            )
        )
    prefix_run = output / "counterexamples" / "short_resume"
    prefix = Trainer.new(
        config=TrainConfig(max_updates=2, eval_every=2, batch_size=1, num_threads=1),
        data_identity={"short_budget_case": "resume_prefix"},
        context_length=2,
    )
    prefix.fit([batch, batch], max_updates=2)
    prefix_path = output / "counterexamples" / "short_resume_prefix.pt"
    prefix.save_checkpoint(prefix_path)
    resumed_config = TrainConfig(max_updates=4, eval_every=2, batch_size=1, num_threads=1)
    resumed_model = make_model(seed=SEED)
    resumed_optimizer = make_optimizer(resumed_model, resumed_config)
    loaded = Trainer.load_checkpoint(
        prefix_path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        config=resumed_config,
        data_identity={"short_budget_case": "resume_prefix"},
        context_length=2,
    )
    resume_dir = output / "counterexamples" / "short_resume" / "insufficient"
    error = None
    try:
        loaded.fit([batch] * 3, max_updates=4, run_dir=resume_dir)
    except TrainingError as caught:
        error = caught
    failure = json.loads((resume_dir / "failure.json").read_text(encoding="utf-8"))
    rows.append(
        _counterexample_row(
            check="short_budget",
            case="resume_insufficient",
            expected="TrainingError max_updates, completed 3, expected 4",
            actual=(
                f"{type(error).__name__ if error else 'none'} "
                f"{getattr(error, 'field', '')} completed={failure['completed_updates']} "
                f"expected={failure['expected_updates']}"
            ),
            passed=bool(
                isinstance(error, TrainingError)
                and error.field == "max_updates"
                and failure["completed_updates"] == 3
                and failure["expected_updates"] == 4
            ),
            failure_record=str((resume_dir / "failure.json").relative_to(output)),
            notes="Resume uses the saved batch cursor and fails if the remaining stream is short.",
        )
    )
    metadata["short_budget_checks"] = rows
    return rows


def _selection_grid_evidence(output: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    config = TrainConfig(max_updates=4, eval_every=2, batch_size=1, num_threads=1)
    batch = _zero_batch()

    def fresh() -> Trainer:
        return Trainer.new(config=config, data_identity={"selection_grid": True}, context_length=2)

    reference = fresh()
    reference.train_step(batch)
    with torch.no_grad():
        dev = (batch["x"], reference.model(batch["x"]).detach())
    full = fresh()
    full_result = full.fit([batch] * 4, max_updates=4, dev_batches=dev, eval_initial=False)
    prefix_dir = output / "counterexamples" / "selection_prefix"
    prefix = fresh()
    prefix_result = prefix.fit(
        [batch] * 4,
        max_updates=1,
        dev_batches=dev,
        eval_initial=False,
        run_dir=prefix_dir,
    )
    diff_rows: list[dict[str, Any]] = []
    restored_model = make_model(seed=SEED)
    restored_optimizer = make_optimizer(restored_model, config)
    restored = Trainer.load_checkpoint(
        prefix_result["latest"],
        model=restored_model,
        optimizer=restored_optimizer,
        config=config,
        data_identity={"selection_grid": True},
        context_length=2,
    )
    restored_result = restored.fit(
        [batch] * 4,
        max_updates=4,
        dev_batches=dev,
        eval_initial=False,
    )
    rows.extend(
        [
            _counterexample_row(
                check="selection_grid",
                case="prefix_has_no_best_before_first_grid",
                expected="best is None; no best.pt; latest.pt exists",
                actual=(
                    f"best={prefix_result['best']} best_update={prefix_result['best_update']} "
                    f"best_file={(prefix_dir / 'best.pt').exists()} "
                    f"latest_file={(prefix_dir / 'latest.pt').exists()}"
                ),
                passed=bool(
                    prefix_result["best"] is None
                    and prefix_result["best_update"] is None
                    and not (prefix_dir / "best.pt").exists()
                    and (prefix_dir / "latest.pt").is_file()
                ),
                notes="The pause endpoint is diagnostic only and still saves latest.",
            ),
            _counterexample_row(
                check="selection_grid",
                case="step1_dev_diagnostic_is_exact_zero",
                expected="diagnostic update 1, selection False, mse 0.0",
                actual=(
                    f"update={prefix_result['dev_evaluations'][-1]['update']} "
                    f"selection={prefix_result['dev_evaluations'][-1]['selection']} "
                    f"mse={prefix_result['dev_evaluations'][-1]['mse']}"
                ),
                passed=bool(
                    prefix_result["dev_evaluations"][-1]["update"] == 1
                    and not prefix_result["dev_evaluations"][-1]["selection"]
                    and prefix_result["dev_evaluations"][-1]["mse"] == 0.0
                ),
                notes="Zero-input/zero-target regression fixture with labels from the step-1 independent copy.",
            ),
            _counterexample_row(
                check="selection_grid",
                case="continuous_best_update",
                expected="2",
                actual=str(full_result["best_update"]),
                passed=full_result["best_update"] == 2,
                notes="Selection candidates are only updates 2 and 4.",
            ),
            _counterexample_row(
                check="selection_grid",
                case="restored_best_update",
                expected="2",
                actual=str(restored_result["best_update"]),
                passed=restored_result["best_update"] == 2,
                notes="The resumed path does not promote the pause diagnostic at update 1.",
            ),
        ]
    )
    for label, left, right in (
        ("final_parameter_max_abs_diff", full.model.state_dict(), restored.model.state_dict()),
        ("final_optimizer_max_abs_diff", full.optimizer.state_dict(), restored.optimizer.state_dict()),
        ("best_parameter_max_abs_diff", full.best_model_state, restored.best_model_state),
    ):
        diff = _max_abs_diff(left, right)
        diff_rows.append(
            _counterexample_row(
                check="selection_grid",
                case=label,
                expected="0.0",
                actual=str(diff),
                passed=diff == 0.0,
                notes="Continuous and resumed runs must be identical.",
            )
        )
    with torch.no_grad():
        prediction_diff = _max_abs_diff(full.model(batch["x"]), restored.model(batch["x"]))
    diff_rows.append(
        _counterexample_row(
            check="selection_grid",
            case="prediction_max_abs_diff",
            expected="0.0",
            actual=str(prediction_diff),
            passed=prediction_diff == 0.0,
            notes="Fixed probe prediction after continuation.",
        )
    )
    rows.extend(diff_rows)
    metadata["selection_grid_checks"] = rows
    return rows


def _optimizer_contract_evidence(output: Path, metadata: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    config = TrainConfig(max_updates=1, eval_every=1, batch_size=1, num_threads=1)
    model = make_model(seed=SEED)
    other = make_model(seed=2025)
    parameters = list(model.parameters())
    attempts: list[tuple[str, Any]] = [
        ("other_model_optimizer", make_optimizer(other, config)),
        ("missing_parameter", torch.optim.AdamW(parameters[:-1], lr=0.001, weight_decay=0.01)),
        ("extra_parameter", torch.optim.AdamW(parameters + [next(iter(other.parameters()))], lr=0.001, weight_decay=0.01)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        attempts.append(
            ("duplicate_parameter", torch.optim.AdamW(parameters + [parameters[0]], lr=0.001, weight_decay=0.01))
        )
    for case, optimizer in attempts:
        error: BaseException | None = None
        try:
            Trainer(model, optimizer, config=config, data_identity={"binding": case}, context_length=2)
        except TrainingError as caught:
            error = caught
        rows.append(
            _counterexample_row(
                check="optimizer_binding",
                case=case,
                expected="TrainingError optimizer.params",
                actual=f"{type(error).__name__ if error else 'none'} {getattr(error, 'field', '')}",
                passed=bool(isinstance(error, TrainingError) and error.field == "optimizer.params"),
                notes="Object identity, not numerical equality.",
            )
        )
    valid = Trainer.new(
        config=TrainConfig(max_updates=1, eval_every=1, batch_size=1, num_threads=1),
        data_identity={"binding": "restore"},
        context_length=2,
    )
    valid.train_step(_zero_batch())
    checkpoint = output / "counterexamples" / "optimizer_prefix.pt"
    valid.save_checkpoint(checkpoint)
    restore_config = TrainConfig(max_updates=2, eval_every=1, batch_size=1, num_threads=1)
    restore_model = make_model(seed=SEED)
    restore_error: BaseException | None = None
    try:
        Trainer.load_checkpoint(
            checkpoint,
            model=restore_model,
            optimizer=make_optimizer(other, restore_config),
            config=restore_config,
            data_identity={"binding": "restore"},
            context_length=2,
        )
    except TrainingError as caught:
        restore_error = caught
    rows.append(
        _counterexample_row(
            check="optimizer_binding",
            case="restore_other_model_optimizer",
            expected="TrainingError optimizer.params",
            actual=f"{type(restore_error).__name__ if restore_error else 'none'} {getattr(restore_error, 'field', '')}",
            passed=bool(isinstance(restore_error, TrainingError) and restore_error.field == "optimizer.params"),
            notes="The restore path validates the fresh optimizer binding too.",
        )
    )
    metadata["optimizer_binding_checks"] = rows
    return rows


def _numeric_contract_evidence(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case, kwargs in (
        ("config_learning_rate_nan", {"learning_rate": float("nan")}),
        ("config_learning_rate_inf", {"learning_rate": float("inf")}),
        ("config_learning_rate_bool", {"learning_rate": True}),
        ("config_weight_decay_nan", {"weight_decay": float("nan")}),
        ("config_weight_decay_inf", {"weight_decay": float("inf")}),
        ("config_weight_decay_bool", {"weight_decay": False}),
    ):
        error: BaseException | None = None
        try:
            TrainConfig(**kwargs)
        except TrainingError as caught:
            error = caught
        rows.append(
            _counterexample_row(
                check="numeric_contract",
                case=case,
                expected="TrainingError",
                actual=type(error).__name__ if error else "accepted",
                passed=isinstance(error, TrainingError),
                notes="Booleans, NaN and infinities are rejected before comparison.",
            )
        )
    config = TrainConfig(max_updates=1, eval_every=1, batch_size=1, num_threads=1)
    for case, key, value in (
        ("optimizer_actual_lr_nan", "lr", float("nan")),
        ("optimizer_actual_weight_decay_inf", "weight_decay", float("inf")),
    ):
        model = make_model(seed=SEED)
        optimizer = make_optimizer(model, config)
        optimizer.param_groups[0][key] = value
        error = None
        try:
            Trainer(model, optimizer, config=config, data_identity={"numeric": case}, context_length=2)
        except TrainingError as caught:
            error = caught
        rows.append(
            _counterexample_row(
                check="numeric_contract",
                case=case,
                expected=f"TrainingError optimizer.{key}",
                actual=f"{type(error).__name__ if error else 'accepted'} {getattr(error, 'field', '')}",
                passed=bool(isinstance(error, TrainingError) and error.field == f"optimizer.{key}"),
                notes="Actual optimizer values are checked, not only config values.",
            )
        )
    training = Trainer.new(config=config, data_identity={"numeric": "nan_eval"}, context_length=2)
    with torch.no_grad():
        next(training.model.parameters()).fill_(float("nan"))
    error = None
    try:
        training.evaluate([_zero_batch()])
    except TrainingError as caught:
        error = caught
    rows.append(
        _counterexample_row(
            check="numeric_contract",
            case="evaluate_nonfinite_prediction",
            expected="TrainingError prediction",
            actual=f"{type(error).__name__ if error else 'accepted'} {getattr(error, 'field', '')}",
            passed=bool(isinstance(error, TrainingError) and error.field == "prediction"),
            notes="Nonfinite predictions and aggregate metrics must fail evaluation.",
        )
    )
    metadata["numeric_contract_checks"] = rows
    return rows


def _python_seed_evidence(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    probe = r"""
import json, random, torch
from temporal_review.trainer import TrainConfig, Trainer
config = TrainConfig(max_updates=1, eval_every=2, batch_size=1, num_threads=1)
trainer = Trainer.new(config=config, data_identity={"probe": "independent-seed"}, context_length=2)
python_draw = random.random()
torch_draw = torch.rand(1).item()
x = torch.zeros((1, 2, 1, 64, 64))
y = torch.zeros((1, 10, 1, 64, 64))
record = trainer.train_step({"x": x, "y": y})
print(json.dumps({
    "python_draw": python_draw,
    "torch_draw": torch_draw,
    "loss": record["loss"],
    "updates": trainer.updates_done,
    "parameter_count": sum(p.numel() for p in trainer.model.parameters()),
}, sort_keys=True))
"""
    process = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    independent = json.loads(process.stdout.strip()) if process.returncode == 0 else None
    config = TrainConfig(max_updates=1, eval_every=2, batch_size=1, num_threads=1)
    trainer = Trainer.new(config=config, data_identity={"probe": "independent-seed"}, context_length=2)
    python_draw = random.random()
    torch_draw = torch.rand(1).item()
    record = trainer.train_step(_zero_batch())
    local = {
        "python_draw": python_draw,
        "torch_draw": torch_draw,
        "loss": record["loss"],
        "updates": trainer.updates_done,
        "parameter_count": sum(p.numel() for p in trainer.model.parameters()),
    }
    rows = [
        _counterexample_row(
            check="independent_seed_process",
            case="same_seed_python_and_torch",
            expected=json.dumps(local, sort_keys=True),
            actual=json.dumps(independent, sort_keys=True),
            passed=process.returncode == 0 and independent == local,
            notes="A separate Python process used Trainer.new and the same seed.",
        )
    ]
    metadata["independent_seed_process"] = {
        "command": f"{sys.executable} -B -c <seed probe>",
        "exit_code": process.returncode,
        "stderr": process.stderr,
        "local": local,
        "independent": independent,
        "match": process.returncode == 0 and independent == local,
    }
    metadata["python_random_checks"] = rows
    return rows


def _v1_v2_comparison(output: Path, metadata: dict[str, Any], v1_root: Path | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if v1_root is None:
        metadata["v1_v2_comparison"] = {"available": False, "reason": "no v1 evidence supplied"}
        return []
    v1_metadata_path = v1_root / "c2_validation_metadata.json"
    if not v1_metadata_path.is_file():
        metadata["v1_v2_comparison"] = {"available": False, "reason": "v1 metadata not found in the supplied directory"}
        return rows
    v1 = json.loads(v1_metadata_path.read_text(encoding="utf-8"))
    fields = (
        "initial_train_mse",
        "final_train_mse",
        "final_dev_mse",
        "final_full_mse",
        "final_foreground_mse",
        "final_motion_mse",
        "all_black_full_mse",
        "best_update",
    )
    for window in ("2", "10"):
        for field_name in fields:
            left = v1["overfit"][window][field_name]
            right = metadata["overfit"][window][field_name]
            if left is None or right is None:
                diff = 0.0 if left is right else math.inf
            else:
                diff = abs(float(left) - float(right))
            rows.append(
                {
                    "window": int(window),
                    "metric": field_name,
                    "v1": left,
                    "v2": right,
                    "absolute_diff": diff,
                    "criterion": "max_abs_diff==0",
                    "pass": diff == 0.0,
                    "notes": "80-step fixed overfit metric",
                }
            )
        v1_checkpoint = v1_root / "checkpoints" / f"overfit_T{window}" / "latest.pt"
        v2_checkpoint = output / "checkpoints" / f"overfit_T{window}" / "latest.pt"
        if v1_checkpoint.is_file() and v2_checkpoint.is_file():
            v1_payload = torch.load(v1_checkpoint, map_location="cpu", weights_only=False)
            v2_payload = torch.load(v2_checkpoint, map_location="cpu", weights_only=False)
            diff = _max_abs_diff(v1_payload["model_state"], v2_payload["model_state"])
            rows.append(
                {
                    "window": int(window),
                    "metric": "latest_model_state_max_abs_diff",
                    "v1": "v1 latest model_state",
                    "v2": "v2 latest model_state",
                    "absolute_diff": diff,
                    "criterion": "max_abs_diff==0",
                    "pass": diff == 0.0,
                    "notes": "Training updates are unchanged by the targeted v2 fixes.",
                }
            )
        v1_curve = v1_root / "c2_overfit_curve.csv"
        v2_curve = output / "c2_overfit_curve.csv"
        if v1_curve.is_file() and v2_curve.is_file():
            with v1_curve.open(encoding="utf-8", newline="") as handle:
                v1_rows = list(csv.DictReader(handle))
            with v2_curve.open(encoding="utf-8", newline="") as handle:
                v2_rows = list(csv.DictReader(handle))
            v1_loss = {(int(r["window"]), r["row_type"], int(r["update"])): r["train_loss"] for r in v1_rows}
            v2_loss = {(int(r["window"]), r["row_type"], int(r["update"])): r["train_loss"] for r in v2_rows}
            for key in sorted(v1_loss):
                if key[0] != int(window) or key[1] != "train_step":
                    continue
                left = float(v1_loss[key]) if v1_loss[key] else 0.0
                right_value = v2_loss.get(key)
                right = float(right_value) if right_value else 0.0
                diff = abs(left - right)
                rows.append(
                    {
                        "window": int(window),
                        "metric": f"curve_step_{key[2]}_train_loss",
                        "v1": left,
                        "v2": right,
                        "absolute_diff": diff,
                        "criterion": "max_abs_diff==0",
                        "pass": diff == 0.0,
                        "notes": "Per-update loss is unchanged by the targeted v2 fixes.",
                    }
                )
    metadata["v1_v2_comparison"] = {
        "available": True,
        "v1_evidence_schema": v1.get("schema"),
        "rows": len(rows),
        "all_pass": all(row["pass"] for row in rows),
    }
    return rows


def _best_tie_check() -> dict[str, Any]:
    probe = _new_trainer(
        context_length=2,
        max_updates=1,
        eval_every=1,
        data_identity={"sample_ids": ["tie-probe"], "window": 2},
    )
    first = probe.consider_best(0.5, update=0)
    second = probe.consider_best(0.5, update=1)
    best_update_after_equal = probe.best_update
    later = probe.consider_best(0.4, update=2)
    return {
        "first_metric_0_5_update_0": first,
        "equal_metric_update_1": second,
        "best_update_after_equal": best_update_after_equal,
        "later_lower_metric_update_2": later,
        "best_update_after_lower": probe.best_update,
        "pass": bool(
            first
            and not second
            and best_update_after_equal == 0
            and later
            and probe.best_update == 2
        ),
    }


def _collect_source_hashes() -> dict[str, str]:
    paths = [
        "temporal_review/convlstm.py",
        "temporal_review/trainer.py",
        "tests/test_trainer.py",
        "tools/c2_validate.py",
        "requirements-training.txt",
    ]
    return {
        path: _sha256_file(ROOT / path)
        for path in paths
        if (ROOT / path).is_file()
    }


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "used_device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "gpu_operations": False,
        "reference_upstream_commit": DECLARED_UPSTREAM_COMMIT,
        "git_used": False,
        "dependency_note": (
            "The checked run used an isolated environment that inherited an existing torch "
            "installation and installed numpy in that environment; all model/training operations "
            "use device='cpu'. The clean official-CPU installation method in requirements-training.txt "
            "was not verified by this run. This local evidence records the actual interpreter; README, "
            "requirements and generated summary intentionally contain no machine-specific absolute paths."
        ),
        "requirements_training": "requirements-training.txt",
    }


def _summary(metadata: Mapping[str, Any]) -> str:
    lines = [
        "# C2 v2 ConvLSTM/trainer — targeted repair validation",
        "",
        "This is a short-budget engineering check on B1 SYN-01 train fixtures. It is not an A4 run, "
        "not the 1500-update pilot, not a formal-test/pilot_check result, and not a C3/C4 experiment.",
        "",
        "## Scope and fixed plan",
        "",
        f"- Upstream baseline declared: `{DECLARED_UPSTREAM_COMMIT}`; Git was not used.",
        f"- Fixed overfit train samples: {metadata['plan']['fixed_overfit_samples']['train_sample_ids']}.",
        f"- Fixed dev sample: {metadata['plan']['fixed_overfit_samples']['dev_sample_id']} (dev only).",
        f"- Windows: {metadata['plan']['fixed_overfit_samples']['windows']}; targets are frames 10..19.",
        f"- Explicit short budget: {metadata['plan']['fixed_overfit_samples']['max_updates']} updates, "
        f"eval every {metadata['plan']['fixed_overfit_samples']['eval_every']} updates, seed {SEED}.",
        "- Effective train batch was 2, not the pilot default 8; this is an explicit CPU time deviation.",
        "- The trainer's default remains 1500 updates / eval every 150 / batch 8; the CLI rejects >100 updates for this smoke.",
        "- v2 selection grid: only updates 10,20,...,80 select best checkpoints; step 0 and pause diagnostics never select.",
        "- v2 short-budget, optimizer-identity, nonfinite, seed-process and v1/v2 comparison checks are in `c2_v2_counterexamples.csv` and `c2_v1_v2_comparison.csv`.",
        "",
        "## Model and trainer",
        "",
        f"- Architecture: {json.dumps(metadata['overfit']['2']['architecture'], ensure_ascii=True)}",
        f"- Parameter count: {metadata['overfit']['2']['parameter_count']}.",
        "- Gate order is input, forget, output, cell_candidate. Initial state is freshly allocated zeros.",
        "- First decoded frame is sigmoid(output_head(final encoder hidden)); later frames feed only the previous prediction.",
        "- No target, sample id, position, appearance or group is a model input. No teacher forcing, augmentation or random inference.",
        "",
        "## Overfit curves and references",
        "",
        f"- Per-step curve: `{metadata['overfit']['2']['curve_csv']}`.",
        f"- Reference rows: `c2_overfit_reference_metrics.csv`.",
        "",
        "| T | initial train MSE | final train MSE | final dev MSE | all-black full MSE | last-copy full MSE | final foreground MSE | all-black foreground MSE | best update | elapsed s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for window in (2, 10):
        entry = metadata["overfit"][str(window)]
        reference_rows = entry["reference_metrics"]
        copy = next(row for row in reference_rows if row["method"] == "last_frame_copy")
        lines.append(
            f"| {window} | {entry['initial_train_mse']:.9g} | {entry['final_train_mse']:.9g} | "
            f"{entry['final_dev_mse']:.9g} | {entry['all_black_full_mse']:.9g} | {copy['full_mse']:.9g} | "
            f"{entry['final_foreground_mse']} | {entry['all_black_foreground_mse']} | "
            f"{entry['best_update']} | {entry['elapsed_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            "The final foreground and motion-region errors are recorded explicitly. If a model does not beat "
            "the all-black foreground error, the evidence does not support a motion-prediction claim even if "
            "full-image training MSE decreased. The train loss curve is per-batch pre-update loss; initial/final "
            "rows are no-gradient train-batch MSE. See the reference CSV for all methods and masks.",
            "",
            "## Exact continuation comparison",
            "",
            "The continuation schedule uses three fixed samples in batches [2, 1, 2, 1] (a batch switch and a "
            "2+1 tail). The split run is restored from its checkpoint into a fresh model and fresh optimizer at "
            "update 2 and continues to update 4. Criteria are exact tensor equality (max abs diff 0.0), exact "
            "sample/counter equality, and a separate RNG-state check.",
            "",
            "| T | metric group | metric | actual max abs diff | pass |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for window in (2, 10):
        comparison = metadata["continuation"][str(window)]
        for row in comparison["rows"]:
            lines.append(
                f"| {window} | {row['metric_group']} | {row['metric']} | "
                f"{row['actual_max_abs_diff']:.9g} | {row['pass']} |"
            )
    lines.extend(
        [
            "",
            f"- All continuation comparisons pass: {all(metadata['continuation'][str(w)]['all_pass'] for w in (2, 10))}.",
            f"- Same-seed replay all pass: {metadata['same_seed_replay'].get('all_pass')}.",
            f"- Best-tie-earlier check pass: {metadata['best_tie']['pass']}.",
            f"- Negative resume checks rejected: {json.dumps(metadata['negative_resume_checks'], ensure_ascii=True)}",
            "",
            "## v2 counterexample and cross-version evidence",
            "",
            f"- Short-budget checks: {len(metadata['short_budget_checks'])} rows; see `c2_v2_counterexamples.csv` and the recorded failure.json files.",
            f"- Selection-grid checks: {len(metadata['selection_grid_checks'])} rows; prefix has no best and both paths select at update 2.",
            f"- Optimizer-binding checks: {len(metadata['optimizer_binding_checks'])} rows.",
            f"- Numeric-contract checks: {len(metadata['numeric_contract_checks'])} rows.",
            f"- Independent-process seed check match: {metadata['independent_seed_process']['match']}.",
            f"- v1/v2 comparison available: {metadata['v1_v2_comparison']['available']}; all pass: {metadata['v1_v2_comparison'].get('all_pass')}.",
            "",
            "## Environment and files",
            "",
            f"- Environment summary: {metadata['environment']['python'].splitlines()[0]}; "
            f"torch {metadata['environment']['torch']} (CUDA build {metadata['environment']['torch_cuda_build']}), "
            f"numpy {metadata['environment']['numpy']}, device CPU, torch threads {metadata['environment']['torch_num_threads']}.",
            "- The checked run used an existing torch installation through an isolated environment. "
            "The clean CPU installation method in requirements-training.txt was not verified by this run; "
            "detailed local environment and installation notes remain in this round's local evidence.",
            "- Checkpoint manifests: `c2_checkpoint_manifest.json`; detailed comparison: `c2_resume_comparison.json`.",
            "- C2 test log: `c2_test_log.txt`; no-torch discovery log: `c2_no_torch_discovery_log.txt`.",
            "",
            "## Limits and negative evidence",
            "",
            "- This is a fixed two-sample short-budget overfit check, not a pilot or formal result; no test split or pilot_check was built.",
            "- The full-image MSE can be dominated by sparse background and all-black reference; foreground/motion errors are reported separately.",
            "- No GPU operation was invoked. No A4 run_id, formal metric record, prediction-training result, peak GPU memory, C3 perturbation or C4 pilot is produced.",
            "- README, requirements-training.txt and this generated summary intentionally omit machine-specific absolute paths and install history; those remain in local evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def run_validation(*, output: Path, max_updates: int, v1_root: Path | None = None) -> dict[str, Any]:
    if torch is None or np is None:
        raise RuntimeError(
            "PyTorch is required for C2 validation; install the environment in requirements-training.txt "
            f"or run with a torch interpreter. Import error: {_IMPORT_ERROR}"
        )
    if output.exists():
        raise RuntimeError(f"refusing to overwrite existing C2 evidence directory: {output}")
    if max_updates < 1 or max_updates > SHORT_BUDGET_LIMIT:
        raise RuntimeError(
            f"explicit short --max-updates must be between 1 and {SHORT_BUDGET_LIMIT} for C2 engineering smoke"
        )
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    train_groups = list(iter_groups("SYN-01", "train", limit=3))
    train_samples = [member for group in train_groups for member in group.members]
    if len(train_samples) != 3:
        raise RuntimeError(f"expected 3 B1 SYN-01 train samples, got {len(train_samples)}")
    dev_sample = generate_fixed_group("SYN-01").members[0]
    overfit_samples = train_samples[:2]

    metadata: dict[str, Any] = {
        "schema": "c2-validation-evidence-v2",
        "stage": "C2-v2",
        "record_category": "c2_engineering_validation_not_a4",
        "scope": "synthetic B1 SYN-01 train fixed small-batch CPU ConvLSTM/trainer validation",
        "declared_upstream_commit": DECLARED_UPSTREAM_COMMIT,
        "git_used": False,
        "command": "python -B tools/c2_validate.py " + " ".join(sys.argv[1:]),
        "environment": _environment(),
        "source_hashes": _collect_source_hashes(),
        "generator_version": GENERATOR_VERSION,
        "samples": {
            "train_groups": [
                {"group_id": group.group_id, "sample_ids": [member.sample_id for member in group.members]}
                for group in train_groups
            ],
            "train": [_sample_record(sample) for sample in train_samples],
            "dev": [_sample_record(dev_sample)],
        },
        "overfit": {},
        "continuation": {},
        "negative_resume_checks": {},
        "same_seed_replay": {},
        "best_tie": {},
        "short_budget_checks": [],
        "selection_grid_checks": [],
        "optimizer_binding_checks": [],
        "numeric_contract_checks": [],
        "python_random_checks": [],
        "independent_seed_process": {},
        "v1_v2_comparison": {},
        "flags": {
            "not_a4_record": True,
            "no_a4_run_id": True,
            "no_formal_test": True,
            "no_pilot_check": True,
            "no_real_data": True,
            "no_gpu": True,
            "no_c3_c4": True,
            "no_b6_full_audit": True,
            "no_full_1500_run": True,
            "v2_targeted_fixes": True,
            "no_absolute_paths_in_readme_requirements_generated_summary": True,
        },
        "limits": [
            "fixed B1 SYN-01 train two-sample single-batch short overfit",
            "batch 2 is below the pilot default effective batch 8; 80 updates is below the 1500 default",
            "all-black and last-frame-copy references are reported, foreground/motion errors are separated",
            "no formal test, pilot_check, A4 run_id, C3 perturbation, C4 pilot or GPU work",
        ],
    }
    plan = _plan(
        max_updates=max_updates,
        train_samples=overfit_samples,
        continuation_samples=train_samples,
        dev_sample=dev_sample,
    )
    metadata["plan"] = plan
    _json_write(output / "c2_validation_plan.json", plan)

    curve_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    for window in (2, 10):
        window_curve, window_reference, _ = _run_overfit(
            window=window,
            max_updates=max_updates,
            train_samples=overfit_samples,
            dev_sample=dev_sample,
            output=output,
            metadata=metadata,
        )
        curve_rows.extend(window_curve)
        reference_rows.extend(window_reference)
    _write_csv(output / "c2_overfit_curve.csv", CSV_OVERFIT_FIELDS, curve_rows)
    _write_csv(output / "c2_overfit_reference_metrics.csv", CSV_REFERENCE_FIELDS, reference_rows)

    resume_rows: list[dict[str, Any]] = []
    for window in (2, 10):
        window_rows, comparison, checkpoint_path = _run_continuation(
            window=window,
            samples=train_samples,
            dev_sample=dev_sample,
            output=output,
            metadata=metadata,
        )
        resume_rows.extend(window_rows)
        _run_negative_checks(
            checkpoint_path=checkpoint_path,
            window=window,
            data_identity=_data_identity(
                train_samples,
                context_length=window,
                batch_schedule=[
                    [train_samples[0].sample_id, train_samples[1].sample_id],
                    [train_samples[2].sample_id],
                    [train_samples[0].sample_id, train_samples[1].sample_id],
                    [train_samples[2].sample_id],
                ],
                experiment="batch_switch_exact_continuation",
            ),
            dev_sample=dev_sample,
            metadata=metadata,
        )
    _write_csv(output / "c2_resume_comparison.csv", CSV_RESUME_FIELDS, resume_rows)
    _json_write(output / "c2_resume_comparison.json", metadata["continuation"])
    negative_rows = [row for window in (2, 10) for row in metadata["negative_resume_checks"][str(window)]]
    _write_csv(output / "c2_negative_resume_checks.csv", CSV_NEGATIVE_FIELDS, negative_rows)

    same_seed_rows, same_seed_summary = _same_seed_replay(
        window=2,
        samples=train_samples,
        dev_sample=dev_sample,
        output=output,
        reference_rows=reference_rows,
    )
    metadata["same_seed_replay"] = same_seed_summary
    _write_csv(output / "c2_same_seed_replay.csv", CSV_SAME_SEED_FIELDS, same_seed_rows)

    metadata["best_tie"] = _best_tie_check()
    counterexample_rows: list[dict[str, Any]] = []
    counterexample_rows.extend(_short_budget_evidence(output, metadata))
    counterexample_rows.extend(_selection_grid_evidence(output, metadata))
    counterexample_rows.extend(_optimizer_contract_evidence(output, metadata))
    counterexample_rows.extend(_numeric_contract_evidence(metadata))
    counterexample_rows.extend(_python_seed_evidence(metadata))
    _write_csv(output / "c2_v2_counterexamples.csv", CSV_COUNTEREXAMPLE_FIELDS, counterexample_rows)
    _write_csv(output / "c2_v1_v2_comparison.csv", CSV_V1V2_FIELDS, _v1_v2_comparison(output, metadata, v1_root))
    checkpoint_files = sorted((output / "checkpoints").rglob("*.pt"))
    metadata["checkpoints"] = [
        {
            "path": str(path.relative_to(output)),
            "sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
        for path in checkpoint_files
    ]
    _json_write(output / "c2_checkpoint_manifest.json", {"checkpoints": metadata["checkpoints"]})
    _json_write(output / "c2_validation_metadata.json", metadata)
    (output / "c2_summary.md").write_text(_summary(metadata), encoding="utf-8", newline="\n")
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C2 short-budget ConvLSTM/trainer validation")
    parser.add_argument("--output", required=True, help="new C2 evidence directory")
    parser.add_argument(
        "--max-updates",
        required=True,
        type=int,
        help=f"explicit short overfit update budget (1..{SHORT_BUDGET_LIMIT}); never defaults to 1500",
    )
    parser.add_argument("--v1-evidence", type=Path, help="optional trusted local v1 evidence directory")
    args = parser.parse_args(argv)
    try:
        metadata = run_validation(output=Path(args.output), max_updates=args.max_updates, v1_root=args.v1_evidence)
    except Exception as error:  # noqa: BLE001 - CLI must report dependency/config failures
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(Path(args.output)),
                "update_budget": args.max_updates,
                "overfit_windows": [2, 10],
                "continuation_updates": CONTINUATION_UPDATES,
                "checkpoints": len(metadata["checkpoints"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
