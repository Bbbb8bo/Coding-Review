#!/usr/bin/env python3
"""C4a inference-only adapter validation with reviewed C2-v2 checkpoints.

This script never trains or updates parameters. It verifies the reviewed
checkpoint manifest, checks C2 reference reconstruction, runs the real short
and long models through the accepted C3 generation/checked-summary path, and
records separate synthetic-fixture interface evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from temporal_review import evaluation, perturbations, pilot_adapter, records
from temporal_review.pilot_adapter import PilotAdapterError, PilotModels
from temporal_review.synthetic import iter_groups, split_row_for_sample


MODEL_NAME = "C2-v2-ConvLSTM"
SHORT_RUN_ID = "c4a-c2v2-overfit-T2-dev"
LONG_RUN_ID = "c4a-c2v2-overfit-T10-dev"
A4_CONFIG = ROOT / "configs" / "pilot.toml"
FOREGROUND_TOL = 0.0
MOTION_TOL = 1e-7


class C4aValidationError(RuntimeError):
    pass


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu_operations": False,
        "scope": "C4a_CPU_inference_engineering_validation",
    }


def _frames_np(sample: Any) -> np.ndarray:
    return np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64)


def _frames_torch(sample: Any) -> torch.Tensor:
    return torch.frombuffer(bytearray(sample.frames.tobytes()), dtype=torch.float32).reshape(
        20, 1, 64, 64
    )


def _manifest_verification(
    manifest_path: Path,
    checkpoint_root: Path,
) -> tuple[list[dict[str, Any]], str]:
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)
    rows: list[dict[str, Any]] = []
    entries = document.get("checkpoints")
    if not isinstance(entries, list):
        raise C4aValidationError("manifest must contain a checkpoints list")
    for entry in entries:
        relative = str(entry["path"]).replace("\\", "/")
        path = checkpoint_root / relative
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else None
        actual_sha = _sha256_file(path) if exists else None
        rows.append(
            {
                "manifest_path": manifest_path.name,
                "manifest_sha256": manifest_sha,
                "relative_path": relative,
                "exists": exists,
                "declared_size_bytes": entry.get("size_bytes"),
                "actual_size_bytes": actual_size,
                "declared_sha256": entry.get("sha256"),
                "actual_sha256": actual_sha,
                "size_matches": exists and actual_size == entry.get("size_bytes"),
                "sha_matches": exists and actual_sha == entry.get("sha256"),
            }
        )
    return rows, manifest_sha


def _metric_bundle(prediction: torch.Tensor, target: torch.Tensor, last_history: torch.Tensor) -> dict[str, Any]:
    target64 = target.to(torch.float64)
    prediction64 = prediction.to(torch.float64)
    foreground = target > FOREGROUND_TOL
    motion = (target - last_history).abs() > MOTION_TOL

    def region(mask: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> float | None:
        if not bool(mask.any()):
            return None
        return float(((left - right) ** 2)[mask].mean())

    def full(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(((left - right) ** 2).mean())

    return {
        "full_mse_float32": full(prediction, target),
        "foreground_mse_float32": region(foreground, prediction, target),
        "motion_region_mse_float32": region(motion, prediction, target),
        "full_mse_float64": full(prediction64, target64),
        "foreground_mse_float64": region(foreground, prediction64, target64),
        "motion_region_mse_float64": region(motion, prediction64, target64),
        "target_mean": float(target.mean()),
        "foreground_pixel_fraction": float(foreground.float().mean()),
        "motion_pixel_fraction": float(motion.float().mean()),
    }


def _reference_rows(reference_metrics: Path) -> dict[tuple[str, str], Mapping[str, str]]:
    with reference_metrics.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (str(row["window"]), str(row["method"])): row
        for row in rows
    }


def _train_diagnostics(
    models: PilotModels,
    reference_metrics: Path,
) -> dict[str, Any]:
    samples = pilot_adapter.expected_training_samples()
    seq = torch.stack([_frames_torch(sample) for sample in samples])
    references = _reference_rows(reference_metrics)
    reference_fields = ("full_mse", "foreground_mse", "motion_region_mse")
    metric_rows: list[dict[str, Any]] = []
    compare_rows: list[dict[str, Any]] = []
    input_rows: list[dict[str, Any]] = []
    for window in (2, 10):
        x = seq[:, 10 - window:10]
        y = seq[:, 10:20]
        last_history = x[:, -1:].expand(-1, 10, -1, -1, -1)
        batch = models.predict(window, x)
        prediction = torch.from_numpy(batch.prediction)
        methods = (
            ("model_final", prediction, "reviewed C2-v2 latest after 80 updates"),
            ("all_black", torch.zeros_like(y), "zero prediction reference"),
            ("last_frame_copy", last_history, "repeat final history frame for all ten steps"),
        )
        for method, values, note in methods:
            metrics = _metric_bundle(values, y, last_history)
            row = {"window": window, "method": method, **metrics, "notes": note}
            metric_rows.append(row)
            reference = references.get((str(window), method))
            if reference is None:
                raise C4aValidationError(
                    f"reference metrics missing window {window} method {method}"
                )
            for field in reference_fields:
                reference_value = float(reference[field])
                actual = metrics[f"{field}_float32"]
                if actual is None or not math.isclose(actual, reference_value, rel_tol=0.0, abs_tol=1e-6):
                    raise C4aValidationError(
                        f"C2 reference mismatch: window={window} method={method} field={field} "
                        f"expected={reference_value} actual={actual}"
                    )
                compare_rows.append(
                    {
                        "window": window,
                        "method": method,
                        "metric": field,
                        "reference_value": reference_value,
                        "reproduced_float32": metrics[f"{field}_float32"],
                        "delta_float32": metrics[f"{field}_float32"] - reference_value,
                        "reproduced_float64": metrics[f"{field}_float64"],
                        "delta_float64": metrics[f"{field}_float64"] - reference_value,
                        "notes": "float64 reduction is diagnostic; C2 reference is float32",
                    }
                )
        # Input-only diagnostics, kept apart from C3's five perturbations.
        diagnostic_predictions = {
            "model_final": (prediction, y, last_history, "original model final"),
            "swapped_inputs_fixed_target": (
                torch.from_numpy(models.predict(window, x.flip(0)).prediction),
                y,
                last_history,
                "swap the two training input histories; target fixed",
            ),
            "mean_prediction_frames": (
                prediction.mean(dim=(-2, -1), keepdim=True).expand_as(prediction),
                y,
                last_history,
                "replace each predicted frame by its spatial mean; target fixed (C2 independent-check definition)",
            ),
        }
        mean_history = x.mean(dim=(-2, -1), keepdim=True).expand_as(x)
        mean_last_history = mean_history[:, -1:].expand(-1, 10, -1, -1, -1)
        mean_history_prediction = torch.from_numpy(
            models.predict(window, mean_history).prediction
        )
        diagnostic_predictions["mean_input_history_frames"] = (
            mean_history_prediction,
            y,
            mean_last_history,
            "replace each input history frame by its spatial mean; target fixed",
        )
        mean_target = y.mean(dim=(-2, -1), keepdim=True).expand_as(y)
        diagnostic_predictions["mean_input_and_target_frames"] = (
            mean_history_prediction,
            mean_target,
            mean_last_history,
            "replace both input history and target frames by their spatial means",
        )
        diagnostic_predictions["mean_target_frames"] = (
            prediction,
            mean_target,
            last_history,
            "original model output scored against spatial-mean targets",
        )
        for name, (values, target, motion_reference, note) in diagnostic_predictions.items():
            metrics = _metric_bundle(values, target, motion_reference)
            input_rows.append(
                {
                    "window": window,
                    "diagnostic": name,
                    **metrics,
                    "notes": note,
                }
            )
    return {
        "metric_rows": metric_rows,
        "compare_rows": compare_rows,
        "input_rows": input_rows,
        "reference_max_abs_delta": max(
            abs(float(row["delta_float32"])) for row in compare_rows
        ),
        "float32_float64_max_abs_delta": max(
            abs(float(row["full_mse_float64"]) - float(row["full_mse_float32"]))
            for row in metric_rows
        ),
    }


def _dev_samples() -> list[Any]:
    groups = list(iter_groups("SYN-01", "dev", limit=3))
    samples = [member for group in groups for member in group.members]
    if len(samples) != 3:
        raise C4aValidationError(f"expected three SYN-01 dev samples, got {len(samples)}")
    return samples


def _source_provider(samples: Sequence[Any], split_rows: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], np.ndarray]:
    return {
        evaluation.sample_identity_key(split_row): _frames_np(sample)
        for sample, split_row in zip(samples, split_rows)
    }


def _run_manifest(
    *,
    run_id: str,
    context: int,
    config_sha: str,
    data_sha: str,
    dev_metric: float,
    elapsed_seconds: float,
    peak_memory_bytes: int,
    baseline_commit: str,
    checkpoint: pilot_adapter.CheckpointRecord,
    manifest_path: Path,
    manifest_sha: str,
    evaluation_split_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": records.SCHEMA_VERSION,
        "run_id": run_id,
        "record_type": "synthetic_fixture",
        "dataset": "synthetic_fixture",
        "model": MODEL_NAME,
        "seed": pilot_adapter.EXPECTED_SEED,
        "context": context,
        "prediction_length": 10,
        "config_sha256": config_sha,
        "data_sha256": data_sha,
        "git_sha": baseline_commit,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_operations": False,
            "scope": "C4a_CPU_inference_engineering_validation",
        },
        "device": "cpu",
        "updates": checkpoint.updates_done,
        "selection_rule": (
            "reviewed C2-v2 overfit_T2/overfit_T10 latest after 80 updates; "
            "C4a inference only; no new training or model selection"
        ),
        "dev_metric": float(dev_metric),
        "elapsed_seconds": float(elapsed_seconds),
        "peak_memory_bytes": int(peak_memory_bytes),
        "status": "success",
        "failure_reason": None,
        "training_performed_in_c4a": False,
        "checkpoint_updates_done": checkpoint.updates_done,
        "checkpoint_best_update": checkpoint.best_update,
        "checkpoint_seed": checkpoint.seed,
        "checkpoint_context": checkpoint.context,
        "checkpoint_path": str(checkpoint.path),
        "checkpoint_relative_path": checkpoint.relative_path,
        "checkpoint_sha256": checkpoint.sha256,
        "checkpoint_size_bytes": checkpoint.size_bytes,
        "checkpoint_manifest_path": str(manifest_path),
        "checkpoint_manifest_sha256": manifest_sha,
        "checkpoint_source_info": dict(checkpoint.source_info),
        "checkpoint_data_identity_fingerprint": checkpoint.data_identity_fingerprint,
        "checkpoint_created_utc": checkpoint.created_utc,
        "checkpoint_config": dict(checkpoint.config),
        "checkpoint_model_architecture": dict(checkpoint.model_architecture),
        "evaluation_sample_ids": [str(row["sample_id"]) for row in evaluation_split_rows],
        "evaluation_source_hashes": [str(row["source_sha256"]) for row in evaluation_split_rows],
        "evaluation_target_hashes": [str(row["target_sha256"]) for row in evaluation_split_rows],
        "evaluation_generator_version": "B1-v2",
        "evaluation_scope": "C4a_synthetic_interface_engineering_not_formal_or_c4",
        "dev_metric_definition": (
            "mean full-image MSE of this C4a inference on three SYN-01 dev groups; "
            "not a training-selection dev metric"
        ),
        "elapsed_kind": "total C4a model-inference + C3 row-generation wall time for both T2/T10; not checkpoint training time",
        "peak_memory_kind": "tracemalloc CPU peak for both-window C4a inference/row generation; not GPU memory",
    }


def _build_a4_root(
    *,
    root: Path,
    split_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    source_provider: Mapping[tuple[Any, ...], np.ndarray],
    context_rows: Mapping[int, Sequence[Mapping[str, Any]]],
    short_checkpoint: pilot_adapter.CheckpointRecord,
    long_checkpoint: pilot_adapter.CheckpointRecord,
    manifest_path: Path,
    manifest_sha: str,
    baseline_commit: str,
    elapsed_seconds: float,
    peak_memory_bytes: int,
    include_optional: bool,
    expected_rows: int,
) -> dict[str, Any]:
    records.write_split_manifest(split_rows, A4_CONFIG, root)
    config_sha = _sha256_file(A4_CONFIG)
    data_sha = _sha256_file(root / "data" / "derived" / "split.jsonl")
    short_clean = [
        float(row["mse"]) for row in rows
        if row["context"] == 2 and row["perturbation"] == "clean"
    ]
    long_clean = [
        float(row["mse"]) for row in rows
        if row["context"] == 10 and row["perturbation"] == "clean"
    ]
    short_manifest = _run_manifest(
        run_id=SHORT_RUN_ID,
        context=2,
        config_sha=config_sha,
        data_sha=data_sha,
        dev_metric=float(np.mean(short_clean)),
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        baseline_commit=baseline_commit,
        checkpoint=short_checkpoint,
        manifest_path=manifest_path,
        manifest_sha=manifest_sha,
        evaluation_split_rows=split_rows,
    )
    long_manifest = _run_manifest(
        run_id=LONG_RUN_ID,
        context=10,
        config_sha=config_sha,
        data_sha=data_sha,
        dev_metric=float(np.mean(long_clean)),
        elapsed_seconds=elapsed_seconds,
        peak_memory_bytes=peak_memory_bytes,
        baseline_commit=baseline_commit,
        checkpoint=long_checkpoint,
        manifest_path=manifest_path,
        manifest_sha=manifest_sha,
        evaluation_split_rows=split_rows,
    )
    records.write_run_manifest(short_manifest, A4_CONFIG, root)
    records.write_run_manifest(long_manifest, A4_CONFIG, root)
    records.write_metrics(rows, A4_CONFIG, root)
    metrics_path = root / "runs" / "pilot" / "metrics.csv"
    checked = evaluation.load_checked_evaluation(
        str(A4_CONFIG),
        str(root),
        [SHORT_RUN_ID, LONG_RUN_ID],
        source_provider,
        expected_split="dev",
        expected_config_sha256=config_sha,
        expected_data_sha256=data_sha,
        expected_dataset="synthetic_fixture",
        include_optional=include_optional,
    )
    if len(checked.metric_rows) != expected_rows:
        raise C4aValidationError(
            f"expected {expected_rows} checked rows, got {len(checked.metric_rows)}"
        )
    return {
        "root": str(root),
        "metrics_path": str(metrics_path),
        "config_sha256": config_sha,
        "data_sha256": data_sha,
        "short_manifest": short_manifest,
        "long_manifest": long_manifest,
        "checked": checked,
        "summary": {
            "sample_count": checked.a4_summary.sample_count,
            "row_count": checked.a4_summary.row_count,
            "clean_rows": checked.a4_summary.clean_rows,
            "shuffle_rows": checked.a4_summary.shuffle_rows,
            "optional_rows": checked.a4_summary.optional_rows,
            "run_count": checked.a4_summary.run_count,
            "dataset_count": checked.a4_summary.dataset_count,
        },
    }


def _dev_interface(
    models: PilotModels,
    manifest_path: Path,
    manifest_sha: str,
    baseline_commit: str,
    a4_root: Path,
    output: Path,
) -> dict[str, Any]:
    samples = _dev_samples()
    split_rows = [split_row_for_sample(sample) for sample in samples]
    source_provider = _source_provider(samples, split_rows)
    start = time.perf_counter()
    tracemalloc.start()
    build = pilot_adapter.build_c3_metric_rows(
        models,
        split_rows,
        source_provider,
        short_run_id=SHORT_RUN_ID,
        long_run_id=LONG_RUN_ID,
        model_name=MODEL_NAME,
        seed=pilot_adapter.EXPECTED_SEED,
        base_seed=2024,
        batch_size=2,
    )
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if len(build.main_rows) != 210 or len(build.extended_rows) != 270:
        raise C4aValidationError(
            f"expected 210/270 rows, got {len(build.main_rows)}/{len(build.extended_rows)}"
        )
    main_rows = [dict(row) for row in build.main_rows]
    extended_rows = [dict(row) for row in build.extended_rows]
    main_validation = _build_a4_root(
        root=a4_root / "main",
        split_rows=split_rows,
        rows=main_rows,
        source_provider=source_provider,
        context_rows={2: main_rows, 10: main_rows},
        short_checkpoint=models.checkpoints[0],
        long_checkpoint=models.checkpoints[1],
        manifest_path=manifest_path,
        manifest_sha=manifest_sha,
        baseline_commit=baseline_commit,
        elapsed_seconds=elapsed,
        peak_memory_bytes=peak,
        include_optional=False,
        expected_rows=210,
    )
    extended_validation = _build_a4_root(
        root=a4_root / "extended",
        split_rows=split_rows,
        rows=extended_rows,
        source_provider=source_provider,
        context_rows={2: extended_rows, 10: extended_rows},
        short_checkpoint=models.checkpoints[0],
        long_checkpoint=models.checkpoints[1],
        manifest_path=manifest_path,
        manifest_sha=manifest_sha,
        baseline_commit=baseline_commit,
        elapsed_seconds=elapsed,
        peak_memory_bytes=peak,
        include_optional=True,
        expected_rows=270,
    )
    checked = extended_validation["checked"]
    samples_effects = list(checked.samples)
    groups = list(checked.groups)
    strata = list(checked.strata)
    d_identity_max = max(
        [abs(effect.s - effect.g - effect.d) for effect in samples_effects]
        + [abs(effect.s - effect.g - effect.d) for effect in groups]
        + [abs(effect.s - effect.g - effect.d) for effect in strata]
    )
    _write_csv(
        output / "c4a_dev_main_metrics.csv",
        list(records.METRICS_REQUIRED_FIELDS) + ["mechanism", "record_type"],
        main_rows,
    )
    _write_csv(
        output / "c4a_dev_extended_metrics.csv",
        list(records.METRICS_REQUIRED_FIELDS) + ["mechanism", "record_type"],
        extended_rows,
    )
    _write_csv(
        output / "c4a_dev_prediction_batches.csv",
        [
            "context", "perturbation", "repeat", "batch_size", "sample_ids",
            "input_sha256", "prediction_sha256", "input_unchanged",
        ],
        [
            {
                **check,
                "sample_ids": ";".join(check["sample_ids"]),
            }
            for check in build.batch_checks
        ],
    )
    _write_csv(
        output / "c4a_dev_sample_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_id", "sample_id",
            "origin", "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d",
        ],
        [
            {
                "dataset": effect.dataset,
                "mechanism": effect.mechanism,
                "split": effect.split,
                "model": effect.model,
                "seed": effect.seed,
                "group_id": effect.group_id,
                "sample_id": effect.sample_id,
                "origin": effect.origin,
                "e2": effect.e2,
                "e10": effect.e10,
                "ep": effect.ep,
                "e_reverse": "" if effect.e_reverse is None else effect.e_reverse,
                "e_fill": "" if effect.e_fill is None else effect.e_fill,
                "s": effect.s,
                "g": effect.g,
                "d": effect.d,
            }
            for effect in samples_effects
        ],
    )
    _write_csv(
        output / "c4a_dev_group_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_id", "member_count",
            "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d",
        ],
        [
            {
                "dataset": group.dataset,
                "mechanism": group.mechanism,
                "split": group.split,
                "model": group.model,
                "seed": group.seed,
                "group_id": group.group_id,
                "member_count": group.member_count,
                "e2": group.e2,
                "e10": group.e10,
                "ep": group.ep,
                "e_reverse": "" if group.e_reverse is None else group.e_reverse,
                "e_fill": "" if group.e_fill is None else group.e_fill,
                "s": group.s,
                "g": group.g,
                "d": group.d,
            }
            for group in groups
        ],
    )
    _write_csv(
        output / "c4a_dev_stratum_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_count", "sample_count",
            "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d",
        ],
        [
            {
                "dataset": stratum.dataset,
                "mechanism": stratum.mechanism,
                "split": stratum.split,
                "model": stratum.model,
                "seed": stratum.seed,
                "group_count": stratum.group_count,
                "sample_count": stratum.sample_count,
                "e2": stratum.e2,
                "e10": stratum.e10,
                "ep": stratum.ep,
                "e_reverse": "" if stratum.e_reverse is None else stratum.e_reverse,
                "e_fill": "" if stratum.e_fill is None else stratum.e_fill,
                "s": stratum.s,
                "g": stratum.g,
                "d": stratum.d,
            }
            for stratum in strata
        ],
    )
    dev_reference_rows: list[dict[str, Any]] = []
    for window in (2, 10):
        target = torch.stack([_frames_torch(sample)[10:20] for sample in samples])
        last_history = torch.stack(
            [
                _frames_torch(sample)[8:10] if window == 2 else _frames_torch(sample)[0:10]
                for sample in samples
            ]
        )[:, -1:].expand(-1, 10, -1, -1, -1)
        clean_rows = [
            row for row in extended_rows
            if row["context"] == window and row["perturbation"] == "clean"
        ]
        model_full = float(np.mean([float(row["mse"]) for row in clean_rows]))
        methods = (
            ("model_final", None, "C3 clean full-image MSE on three dev groups"),
            ("all_black", torch.zeros_like(target), "zero prediction"),
            ("last_frame_copy", last_history, "repeat final history frame"),
        )
        for method, values, note in methods:
            if values is None:
                dev_reference_rows.append(
                    {
                        "window": window,
                        "method": method,
                        "full_mse_float64": model_full,
                        "foreground_mse_float64": None,
                        "motion_region_mse_float64": None,
                        "target_mean": float(target.mean()),
                        "notes": note,
                    }
                )
            else:
                metrics = _metric_bundle(values, target, last_history)
                dev_reference_rows.append(
                    {
                        "window": window,
                        "method": method,
                        "full_mse_float64": metrics["full_mse_float64"],
                        "foreground_mse_float64": metrics["foreground_mse_float64"],
                        "motion_region_mse_float64": metrics["motion_region_mse_float64"],
                        "target_mean": metrics["target_mean"],
                        "notes": note,
                    }
                )
    _write_csv(
        output / "c4a_dev_reference_metrics.csv",
        [
            "window", "method", "full_mse_float64", "foreground_mse_float64",
            "motion_region_mse_float64", "target_mean", "notes",
        ],
        dev_reference_rows,
    )
    return {
        "samples": len(samples),
        "groups": len(groups),
        "strata": len(strata),
        "main_rows": len(main_rows),
        "extended_rows": len(extended_rows),
        "main_validation": {
            "summary": main_validation["summary"],
            "config_sha256": main_validation["config_sha256"],
            "data_sha256": main_validation["data_sha256"],
            "prewrite_source_checks": len(build.source_checks),
        },
        "extended_validation": {
            "summary": extended_validation["summary"],
            "prewrite_source_checks": len(build.source_checks),
        },
        "batch_checks": len(build.batch_checks),
        "batch_checks_rows": [dict(check) for check in build.batch_checks],
        "batch_sizes": sorted({int(check["batch_size"]) for check in build.batch_checks}),
        "plans": len(build.plans),
        "source_checks": len(build.source_checks),
        "d_identity_max_abs": d_identity_max,
        "sample_effects": [
            {
                "sample_id": effect.sample_id,
                "e2": effect.e2,
                "e10": effect.e10,
                "ep": effect.ep,
                "s": effect.s,
                "g": effect.g,
                "d": effect.d,
            }
            for effect in samples_effects
        ],
        "group_effects": [
            {
                "group_id": group.group_id,
                "member_count": group.member_count,
                "s": group.s,
                "g": group.g,
                "d": group.d,
            }
            for group in groups
        ],
        "dev_reference_rows": dev_reference_rows,
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak,
    }


def _negative_checks(
    models: PilotModels,
    manifest_path: Path,
    manifest_sha: str,
    checkpoint_root: Path,
    dev_split_rows: Sequence[Mapping[str, Any]],
    dev_source_provider: Mapping[tuple[Any, ...], np.ndarray],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def record(name: str, function: Any, expected_field: str) -> None:
        try:
            function()
        except Exception as error:  # noqa: BLE001
            results.append(
                {
                    "case": name,
                    "failed_as_expected": True,
                    "error_type": type(error).__name__,
                    "field": getattr(error, "field", expected_field),
                    "message": str(error)[:300],
                }
            )
        else:
            results.append(
                {
                    "case": name,
                    "failed_as_expected": False,
                    "error_type": "",
                    "field": "",
                    "message": "unexpectedly accepted",
                }
            )

    first_split = dev_split_rows[0]
    first_frames = dev_source_provider[evaluation.sample_identity_key(first_split)]
    short_history = torch.from_numpy(first_frames[8:10][None].copy())
    long_history = torch.from_numpy(first_frames[:10][None].copy())
    record("checkpoint_swap", lambda: PilotModels(models.long, models.short, models.checkpoints), "checkpoint_swap")
    record("wrong_context_long_request_with_short_history", lambda: models.predict(10, short_history), "history")
    record("wrong_context_short_request_with_long_history", lambda: models.predict(2, long_history), "history")
    # Manifest digest/size negatives use temporary manifest copies only.
    original = json.loads(manifest_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        for name, field, mutate in (
            ("checkpoint_sha_mismatch", "sha256", lambda entry: entry.__setitem__("sha256", "0" * 64)),
            ("checkpoint_size_mismatch", "size_bytes", lambda entry: entry.__setitem__("size_bytes", int(entry["size_bytes"]) + 1)),
        ):
            document = json.loads(json.dumps(original))
            target = next(
                entry for entry in document["checkpoints"]
                if str(entry["path"]).replace("\\", "/") == "checkpoints/overfit_T2/latest.pt"
            )
            mutate(target)
            temp_manifest = temp / f"{name}.json"
            temp_manifest.write_text(json.dumps(document), encoding="utf-8")
            record(
                name,
                lambda manifest=temp_manifest: pilot_adapter.load_reviewed_models(manifest, checkpoint_root),
                field,
            )
    # The C3 history/source gate must reject raw long history used for shuffle.
    plans = perturbations.shuffle_plans_for_sample(
        perturbations.SampleIdentity(
            dataset=first_split["dataset"],
            split=first_split["split"],
            mechanism=first_split["parameters"]["mechanism"],
            group_id=first_split["group_id"],
            sample_id=first_split["sample_id"],
            origin=first_split["origin"],
        ),
        base_seed=2024,
    )
    plan = plans[0]
    perturbed = perturbations.apply_permutation(first_frames[:10][None], plan.permutation)
    raw_prediction = models.predict(10, torch.from_numpy(perturbed.copy())).prediction
    record(
        "raw_long_history_for_shuffle",
        lambda: evaluation.metric_rows_for_prediction(
            first_split,
            raw_prediction,
            first_frames[10:20][None],
            run_id=LONG_RUN_ID,
            model=MODEL_NAME,
            seed=2024,
            context=10,
            perturbation="shuffle",
            repeat=1,
            perturbation_seed=plan.seed,
            permutation=plan.permutation,
            pixels_changed=perturbations.changed_pixel_count(
                first_frames[:10][None], perturbed
            ),
            mechanism=first_split["parameters"]["mechanism"],
            history=torch.from_numpy(first_frames[:10][None].copy()).numpy(),
        ),
        "history",
    )
    # A corrupted source frame must fail the independent split source gate.
    bad_source = dict(dev_source_provider)
    bad_key = evaluation.sample_identity_key(first_split)
    bad_frames = bad_source[bad_key].copy()
    bad_frames[8, 0, 0, 0] = float(1.0 if bad_frames[8, 0, 0, 0] < 0.5 else 0.0)
    bad_source[bad_key] = bad_frames
    record(
        "source_frame_mismatch",
        lambda: evaluation.verify_split_sources(dev_split_rows, bad_source),
        "source_sha256",
    )
    return results


def _gpu_gap_rows() -> list[dict[str, Any]]:
    return [
        {
            "area": "device_selection",
            "current_cpu_path": "C2 TrainConfig rejects device != cpu; C4a adapter is CPU-only; torch threads=1.",
            "missing_for_single_gpu_50_step": "Explicit CUDA device selection, device-aware model/optimizer placement and deterministic CPU/GPU path.",
            "required_records": "device, GPU model, CUDA/cuDNN versions, torch seed, thread settings.",
        },
        {
            "area": "random_state",
            "current_cpu_path": "C2 saves Torch CPU RNG and Python random; C4a inference adds no random state.",
            "missing_for_single_gpu_50_step": "CUDA RNG state save/restore, per-device seed handling, deterministic-algorithm policy.",
            "required_records": "CPU/CUDA RNG state hashes, seed, deterministic flags.",
        },
        {
            "area": "batch_and_accumulation",
            "current_cpu_path": "C2 protocol batch=8, physical batch=2 in reviewed checkpoints; C4a eval uses 2+1 batches.",
            "missing_for_single_gpu_50_step": "GPU physical batch and accumulation configuration with effective batch 8; OOM fallback policy.",
            "required_records": "physical batch, accumulation steps, effective batch, per-step sample order, OOM events.",
        },
        {
            "area": "timing_and_memory",
            "current_cpu_path": "C4a records CPU tracemalloc peak and wall time for inference/scoring only.",
            "missing_for_single_gpu_50_step": "Synchronized CUDA step timing, warmup, peak allocated/reserved memory, throughput, CPU/GPU memory and 50-step calibration harness.",
            "required_records": "per-step wall time, CUDA event time, peak allocated/reserved bytes, device, batch, warmup, 50-step total.",
        },
        {
            "area": "checkpoint_and_resume",
            "current_cpu_path": "C2 checkpoint schema stores CPU model/optimizer states, sample order, batch sizes and CPU/Python RNG; C4a loads latest only.",
            "missing_for_single_gpu_50_step": "GPU checkpoint save/load with device mapping, mid-run resume checks, CUDA RNG/optimizer state device migration.",
            "required_records": "checkpoint SHA/size, map_location, update/sample/batch counters, RNG states, optimizer device, resume comparison.",
        },
        {
            "area": "data_pipeline",
            "current_cpu_path": "B1 synthetic fixtures are generated on CPU; C4a copies histories to CPU tensors.",
            "missing_for_single_gpu_50_step": "Host-to-device transfer policy, pinned-memory decision, source-hash/order logging for each GPU run.",
            "required_records": "source/pixel hashes, sample order, device placement, batch schedule.",
        },
        {
            "area": "history_contract",
            "current_cpu_path": "C4a passes history-only T2/T10 tensors and the same histories to C3; target never enters predictors.",
            "missing_for_single_gpu_50_step": "Device-aware history validation and adapter path for future multi-GPU or mixed-precision runs.",
            "required_records": "history shape/dtype/range, actual input digest, context/model binding.",
        },
        {
            "area": "evaluation_and_selection",
            "current_cpu_path": "C3/C4a eval uses three SYN-01 dev groups and C3 checked summaries; no thresholds.",
            "missing_for_single_gpu_50_step": "C4 protocol dev/pilot_check separation, fixed selection schedule, candidate comparison and final-selection logging.",
            "required_records": "dev/pilot_check split identity, metric definition, selection update, no threshold leakage.",
        },
        {
            "area": "authorization",
            "current_cpu_path": "Only C4a CPU interface validation is authorized in this round.",
            "missing_for_single_gpu_50_step": "Explicit authorization for 50-step GPU calibration and later 1500/3000-step pilot; cost/budget decision.",
            "required_records": "authorization reference, scope, run count, stopping rule, no rent estimate in C4a.",
        },
    ]


def _summary(
    models: PilotModels,
    manifest_rows: Sequence[Mapping[str, Any]],
    manifest_sha: str,
    train: Mapping[str, Any],
    dev: Mapping[str, Any],
    negative_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    train_model = {
        (int(row["window"]), row["method"]): row
        for row in train["metric_rows"]
    }
    return {
        "stage": "C4a",
        "schema": "c4a-validation-evidence-v1",
        "record_type": "synthetic_fixture",
        "record_category": "C4a_CPU_inference_interface_engineering_validation",
        "epoch_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "reviewed C2-v2 checkpoints -> C4a adapter -> C3 checked dev interface; no training",
        "environment": _environment(),
        "checkpoint_manifest_sha256": manifest_sha,
        "checkpoint_manifest_entries": len(manifest_rows),
        "checkpoint_manifest_all_valid": all(
            bool(row["size_matches"]) and bool(row["sha_matches"]) for row in manifest_rows
        ),
        "selected_checkpoints": [
            {
                "context": record.context,
                "relative_path": record.relative_path,
                "size_bytes": record.size_bytes,
                "sha256": record.sha256,
                "updates_done": record.updates_done,
                "best_update": record.best_update,
                "seed": record.seed,
                "source_info": record.source_info,
                "data_identity_fingerprint": record.data_identity_fingerprint,
                "model_architecture": record.model_architecture,
                "config": record.config,
            }
            for record in models.checkpoints
        ],
        "train_reference": {
            "model_final_window2": train_model[(2, "model_final")],
            "model_final_window10": train_model[(10, "model_final")],
            "all_black_window2": train_model[(2, "all_black")],
            "all_black_window10": train_model[(10, "all_black")],
            "last_frame_copy_window2": train_model[(2, "last_frame_copy")],
            "last_frame_copy_window10": train_model[(10, "last_frame_copy")],
            "reference_max_abs_delta": train["reference_max_abs_delta"],
            "float32_float64_max_abs_delta": train["float32_float64_max_abs_delta"],
            "input_diagnostics": train["input_rows"],
        },
        "dev_interface": {
            "samples": dev["samples"],
            "groups": dev["groups"],
            "strata": dev["strata"],
            "main_rows": dev["main_rows"],
            "extended_rows": dev["extended_rows"],
            "main_validation": dev["main_validation"],
            "extended_validation": dev["extended_validation"],
            "batch_checks": dev["batch_checks"],
            "batch_sizes": dev["batch_sizes"],
            "plans": dev["plans"],
            "source_checks": dev["source_checks"],
            "d_identity_max_abs": dev["d_identity_max_abs"],
            "sample_effects": dev["sample_effects"],
            "group_effects": dev["group_effects"],
            "dev_reference_rows": dev["dev_reference_rows"],
            "elapsed_seconds": dev["elapsed_seconds"],
            "peak_memory_bytes": dev["peak_memory_bytes"],
        },
        "negative_checks": {
            "rows": len(negative_rows),
            "all_expected": all(bool(row["failed_as_expected"]) for row in negative_rows),
        },
        "flags": {
            "record_type": "synthetic_fixture",
            "no_training": True,
            "no_parameter_update": True,
            "no_gpu": True,
            "no_real_data": True,
            "no_network": True,
            "no_git": True,
            "no_pilot_check": True,
            "no_formal_evaluation": True,
            "no_c4_1500_step": True,
            "no_threshold_or_g1": True,
            "separate_train_and_dev": True,
        },
        "notes": [
            "Model outputs are real C2-v2 80-update reviewed checkpoints, but the evaluation is a synthetic interface engineering check, not a formal contrast or C4 pilot.",
            "The short-window and long-window models are independently loaded reviewed checkpoints; predictions use history only.",
            "The C3 five perturbations are applied only to the long model on SYN-01 dev groups; train diagnostics are separate.",
            "C2 reference model_final and reference baselines are reproduced; float32/float64 differences are recorded separately.",
            "The C4a adapter uses the same actual input histories for model inference and C3 scoring, and checks input/parameter immutability.",
            "No threshold, significance or G1 decision is performed; no hardware calibration, rental estimate or GPU change is performed.",
        ],
    }


def _summary_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# C4a CPU small-pilot preparation: real model-to-C3 interface",
        "",
        "This is synthetic-fixture engineering validation. It is not a C4 pilot, formal evaluation, pilot_check, paper result or training run. Only reviewed C2-v2 latest checkpoints are read; parameters are never updated.",
        "",
        "## Checkpoint verification",
        "",
        f"- Manifest entries: {summary['checkpoint_manifest_entries']}; all size/SHA checks: {summary['checkpoint_manifest_all_valid']}.",
        f"- Manifest SHA-256: `{summary['checkpoint_manifest_sha256']}`.",
    ]
    for record in summary["selected_checkpoints"]:
        lines.append(
            f"- T={record['context']} `{record['relative_path']}`: {record['size_bytes']} bytes, "
            f"SHA-256 `{record['sha256']}`, updates {record['updates_done']}, "
            f"best update {record['best_update']}, seed {record['seed']}, source {record['source_info']}."
        )
    lines.extend(
        [
            "",
            "## C2 training-reference reconstruction",
            "",
            "| window | method | full MSE float32 | full MSE float64 | foreground float64 | motion float64 |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for window in (2, 10):
        for method in ("model_final", "all_black", "last_frame_copy"):
            row = summary["train_reference"][
                f"{method.replace('_', '_')}_window{window}"
            ]
            lines.append(
                f"| {window} | {method} | {row['full_mse_float32']:.12g} | "
                f"{row['full_mse_float64']:.12g} | {row['foreground_mse_float64']:.12g} | "
                f"{row['motion_region_mse_float64']:.12g} |"
            )
    lines.extend(
        [
            "",
            f"- C2 reference max absolute delta (float32): {summary['train_reference']['reference_max_abs_delta']}.",
            f"- Maximum float32/float64 full-MSE reduction difference: {summary['train_reference']['float32_float64_max_abs_delta']}.",
            "- Input-swap and mean-brightness diagnostics are in `c4a_train_input_diagnostics.csv`; they are independent diagnostics, not C3 perturbations.",
            "",
            "## Engineering diagnostic interpretation (not a research conclusion)",
            "",
        ]
    )
    train_reference = summary["train_reference"]
    input_diagnostics = {
        (int(row["window"]), row["diagnostic"]): row
        for row in train_reference["input_diagnostics"]
    }
    dev_request = summary["dev_interface"]
    dev_reference = {
        (int(row["window"]), row["method"]): row
        for row in dev_request["dev_reference_rows"]
    }
    dev_s = [float(row["s"]) for row in dev_request["sample_effects"]]
    lines.extend(
        [
            f"- Train two samples: full MSE model_final T2={train_reference['model_final_window2']['full_mse_float64']:.9g}, "
            f"T10={train_reference['model_final_window10']['full_mse_float64']:.9g}; "
            f"all-black T2=T10={train_reference['all_black_window2']['full_mse_float64']:.9g}; "
            f"last-frame-copy T2=T10={train_reference['last_frame_copy_window2']['full_mse_float64']:.9g}.",
            f"- The short-window model is worse than both controls; the long-window model is worse than all-black "
            f"but better than last-frame copy. Foreground MSE remains high "
            f"(model final T2={train_reference['model_final_window2']['foreground_mse_float64']:.9g}, "
            f"T10={train_reference['model_final_window10']['foreground_mse_float64']:.9g}).",
            f"- Swapping the two inputs with targets fixed does not worsen full MSE "
            f"(T2={input_diagnostics[(2, 'swapped_inputs_fixed_target')]['full_mse_float64']:.9g}, "
            f"T10={input_diagnostics[(10, 'swapped_inputs_fixed_target')]['full_mse_float64']:.9g}); "
            f"replacing predicted frames by their spatial mean also does not worsen it "
            f"(T2={input_diagnostics[(2, 'mean_prediction_frames')]['full_mse_float64']:.9g}, "
            f"T10={input_diagnostics[(10, 'mean_prediction_frames')]['full_mse_float64']:.9g}).",
            f"- Dev three groups: model clean full MSE T2={dev_reference[(2, 'model_final')]['full_mse_float64']:.9g}, "
            f"T10={dev_reference[(10, 'model_final')]['full_mse_float64']:.9g}; "
            f"all-black={dev_reference[(2, 'all_black')]['full_mse_float64']:.9g}; "
            f"last-frame-copy={dev_reference[(2, 'last_frame_copy')]['full_mse_float64']:.9g}. "
            f"Both models remain above all-black; the long model is below last-frame copy.",
            f"- On the three dev groups the long-window shuffle effect S is tiny "
            f"({min(dev_s):.9g} to {max(dev_s):.9g}); the long model is nearly insensitive to early-history order.",
            "- These engineering diagnostics are consistent with a background-dominated, low-history-sensitivity predictor; "
            "they do not demonstrate motion learning and are not a formal or C4 research conclusion.",
            "",
            "## Real-model C3 dev interface",
            "",
            f"- Samples: {summary['dev_interface']['samples']}; groups: {summary['dev_interface']['groups']}; strata: {summary['dev_interface']['strata']}.",
            f"- Main rows: {summary['dev_interface']['main_rows']}; extended rows: {summary['dev_interface']['extended_rows']}.",
            f"- Batch checks: {summary['dev_interface']['batch_checks']}; batch sizes: {summary['dev_interface']['batch_sizes']}.",
            f"- D identity max |S-G-D|: {summary['dev_interface']['d_identity_max_abs']}.",
            f"- A4 main summary: {json.dumps(summary['dev_interface']['main_validation']['summary'], ensure_ascii=True)}.",
            f"- A4 extended summary: {json.dumps(summary['dev_interface']['extended_validation']['summary'], ensure_ascii=True)}.",
            f"- Negative checks expected failure: {summary['negative_checks']['all_expected']} ({summary['negative_checks']['rows']} rows).",
            "",
            "## Interpretation limits",
            "",
            "- The models are only reviewed 80-update C2-v2 checkpoints; this is not a formal short-vs-long comparison.",
            "- Full-image MSE, foreground MSE and independent input-swap/mean diagnostics must be read together; no motion-learning claim is made.",
            "- Train diagnostics and dev interface are separate; the three dev groups do not define a threshold.",
            "- No GPU work, training, real data, pilot_check, formal-test access, C4 1500-step run, network or Git was used.",
            "- The follow-up single-GPU 50-step calibration needs explicit device/RNG/batch/timing/memory/checkpoint-resume interfaces; the gaps table is in the evidence.",
            "",
        ]
    )
    return "\n".join(lines)


def run_validation(
    *,
    checkpoint_manifest: Path,
    checkpoint_root: Path,
    output: Path,
    reference_metrics: Path | None = None,
    baseline_commit: str = pilot_adapter.C4A_BASELINE_COMMIT,
) -> dict[str, Any]:
    if output.exists():
        raise C4aValidationError(f"refusing to overwrite existing evidence directory: {output}")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    reference_path = reference_metrics or (checkpoint_root / "c2_overfit_reference_metrics.csv")
    manifest_rows, manifest_sha = _manifest_verification(checkpoint_manifest, checkpoint_root)
    models = pilot_adapter.load_reviewed_models(checkpoint_manifest, checkpoint_root)
    parameter_before = models.parameter_digests()
    train = _train_diagnostics(models, reference_path)
    dev = _dev_interface(
        models,
        checkpoint_manifest,
        manifest_sha,
        baseline_commit,
        output / "a4_c4a_dev",
        output,
    )
    negative_rows = _negative_checks(
        models,
        checkpoint_manifest,
        manifest_sha,
        checkpoint_root,
        [split_row_for_sample(sample) for sample in _dev_samples()],
        _source_provider(
            _dev_samples(),
            [split_row_for_sample(sample) for sample in _dev_samples()],
        ),
    )
    parameter_after = models.parameter_digests()
    if parameter_before != parameter_after:
        raise C4aValidationError("inference changed model parameters")
    summary = _summary(models, manifest_rows, manifest_sha, train, dev, negative_rows)
    summary["parameters_before"] = parameter_before
    summary["parameters_after"] = parameter_after
    summary["parameters_unchanged"] = parameter_before == parameter_after
    summary["input_immutability"] = all(
        bool(row["input_unchanged"]) for row in dev["batch_checks_rows"]
    )
    summary["run_manifests"] = {
        "short": dev["main_validation"],
        "extended": dev["extended_validation"],
    }
    _write_json(output / "c4a_validation_metadata.json", summary)
    _write_csv(
        output / "c4a_checkpoint_manifest_verification.csv",
        [
            "manifest_path", "manifest_sha256", "relative_path", "exists",
            "declared_size_bytes", "actual_size_bytes", "declared_sha256",
            "actual_sha256", "size_matches", "sha_matches",
        ],
        manifest_rows,
    )
    _write_csv(
        output / "c4a_train_reference_metrics.csv",
        [
            "window", "method", "full_mse_float32", "full_mse_float64",
            "foreground_mse_float32", "foreground_mse_float64",
            "motion_region_mse_float32", "motion_region_mse_float64",
            "target_mean", "foreground_pixel_fraction", "motion_pixel_fraction", "notes",
        ],
        train["metric_rows"],
    )
    _write_csv(
        output / "c4a_train_reference_compare.csv",
        [
            "window", "method", "metric", "reference_value", "reproduced_float32",
            "delta_float32", "reproduced_float64", "delta_float64", "notes",
        ],
        train["compare_rows"],
    )
    _write_csv(
        output / "c4a_train_input_diagnostics.csv",
        [
            "window", "diagnostic", "full_mse_float32", "foreground_mse_float32",
            "motion_region_mse_float32", "full_mse_float64", "foreground_mse_float64",
            "motion_region_mse_float64", "target_mean", "foreground_pixel_fraction",
            "motion_pixel_fraction", "notes",
        ],
        train["input_rows"],
    )
    _write_csv(
        output / "c4a_negative_checks.csv",
        ["case", "failed_as_expected", "error_type", "field", "message"],
        negative_rows,
    )
    _write_csv(
        output / "c4a_cpu_to_gpu_gaps.csv",
        ["area", "current_cpu_path", "missing_for_single_gpu_50_step", "required_records"],
        _gpu_gap_rows(),
    )
    _write_json(output / "c4a_environment.json", _environment())
    (output / "c4a_environment.txt").write_text(
        "\n".join(
            [
                f"python: {sys.version.splitlines()[0]}",
                f"interpreter: {sys.executable}",
                f"torch: {torch.__version__}",
                f"numpy: {np.__version__}",
                "device: cpu",
                "gpu_operations: false",
                "scope: C4a CPU inference engineering validation",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    (output / "c4a_summary.md").write_text(
        _summary_markdown(summary),
        encoding="utf-8",
        newline="\n",
    )
    if not summary["checkpoint_manifest_all_valid"]:
        raise C4aValidationError("checkpoint manifest verification failed")
    if not summary["negative_checks"]["all_expected"] or not summary["input_immutability"]:
        raise C4aValidationError("input immutability or negative validation failed")
    if not abs(summary["dev_interface"]["d_identity_max_abs"]) <= 1e-12:
        raise C4aValidationError("D identity check failed")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C4a CPU model-to-C3 interface validation")
    parser.add_argument("--checkpoint-manifest", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-metrics", default=None)
    parser.add_argument(
        "--baseline-commit",
        default=pilot_adapter.C4A_BASELINE_COMMIT,
    )
    args = parser.parse_args(argv)
    try:
        summary = run_validation(
            checkpoint_manifest=Path(args.checkpoint_manifest),
            checkpoint_root=Path(args.checkpoint_root),
            output=Path(args.output),
            reference_metrics=(
                None if args.reference_metrics is None else Path(args.reference_metrics)
            ),
            baseline_commit=args.baseline_commit,
        )
    except Exception as error:  # noqa: BLE001
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(args.output),
                "manifest_all_valid": summary["checkpoint_manifest_all_valid"],
                "main_rows": summary["dev_interface"]["main_rows"],
                "extended_rows": summary["dev_interface"]["extended_rows"],
                "negative_all_expected": summary["negative_checks"]["all_expected"],
                "parameters_unchanged": summary["parameters_unchanged"],
                "d_identity_max_abs": summary["dev_interface"]["d_identity_max_abs"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
