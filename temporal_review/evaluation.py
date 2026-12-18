"""Synthetic-fixture scoring, A4 metric construction and paired summaries.

The module is deliberately independent of PyTorch and of trained C2 weights.
It scores supplied predictions, builds A4-compatible metric rows, aggregates
per-sample and group-level effects, and runs the protocol's paired group
bootstrap. It does not set thresholds or make significance/G1 decisions.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from temporal_review import perturbations, records
from temporal_review.bootstrap import load_config, validate_config


class EvaluationError(ValueError):
    """Field-localized evaluation/summary error."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


@dataclass(frozen=True)
class StepScores:
    """Per-sample, per-prediction-step full-image MSE and MAE."""

    mse: np.ndarray
    mae: np.ndarray


@dataclass(frozen=True)
class SampleEffect:
    """Per-sample window/perturbation energies and paired effects."""

    dataset: str
    mechanism: str
    split: str
    model: str
    seed: int
    group_id: str
    sample_id: str
    origin: int
    e2: float
    e10: float
    ep: float
    e_reverse: float | None
    e_fill: float | None
    s: float
    g: float
    d: float
    short_step_mse: tuple[float, ...]
    long_step_mse: tuple[float, ...]
    shuffle_step_mse: tuple[float, ...]
    shuffle_repeat_means: tuple[float, ...]
    reverse_step_mse: tuple[float, ...] | None
    fill_step_mse: tuple[float, ...] | None


@dataclass(frozen=True)
class GroupEffect:
    """Equal-member group effect."""

    dataset: str
    mechanism: str
    split: str
    model: str
    seed: int
    group_id: str
    members: tuple[str, ...]
    member_count: int
    e2: float
    e10: float
    ep: float
    e_reverse: float | None
    e_fill: float | None
    s: float
    g: float
    d: float


@dataclass(frozen=True)
class StratumEffect:
    """Equal-group stratum effect after member and group weighting."""

    dataset: str
    mechanism: str
    split: str
    model: str
    seed: int
    group_count: int
    sample_count: int
    e2: float
    e10: float
    ep: float
    e_reverse: float | None
    e_fill: float | None
    s: float
    g: float
    d: float


@dataclass(frozen=True)
class CheckedEvaluation:
    """A4-validated evaluation independently checked against source pixels."""

    a4_summary: records.EvaluationSummary
    split_rows: tuple[dict[str, Any], ...]
    metric_rows: tuple[dict[str, Any], ...]
    run_manifests: tuple[dict[str, Any], ...]
    source_checks: tuple[dict[str, Any], ...]
    metric_checks: tuple[dict[str, Any], ...]
    samples: tuple[SampleEffect, ...]
    groups: tuple[GroupEffect, ...]
    strata: tuple[StratumEffect, ...]


@dataclass(frozen=True)
class BootstrapResult:
    """Protocol paired group bootstrap output for one stratum."""

    dataset: str
    mechanism: str
    split: str
    model: str
    seed: int
    group_ids: tuple[str, ...]
    resamples: int
    bootstrap_seed: int
    generator: str
    quantile_method: str
    quantiles: tuple[float, float]
    group_s: tuple[float, ...]
    group_g: tuple[float, ...]
    group_d: tuple[float, ...]
    indices: tuple[tuple[int, ...], ...]
    s_bootstrap: tuple[float, ...]
    g_bootstrap: tuple[float, ...]
    d_bootstrap: tuple[float, ...]
    s_interval: tuple[float, float]
    g_interval: tuple[float, float]
    d_interval: tuple[float, float]
    s_point: float
    g_point: float
    d_point: float


def _validate_eval_batch(values: Any, name: str) -> None:
    if not isinstance(values, np.ndarray):
        raise EvaluationError(name, "must be a NumPy array")
    if values.dtype != np.float32:
        raise EvaluationError(name, "must be float32")
    if values.ndim != 5 or values.shape[0] < 1:
        raise EvaluationError(name, "must have shape [B,10,1,64,64] with B>0")
    if values.shape[1:] != (10, 1, 64, 64):
        raise EvaluationError(name, "must have shape [B,10,1,64,64]")
    if not bool(np.isfinite(values).all()):
        raise EvaluationError(name, "must contain only finite values")
    if bool((values < 0).any()) or bool((values > 1).any()):
        raise EvaluationError(name, "must be in [0,1]")


def _source_identity_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Full sample identity used for source lookup and split-derived summaries."""

    return (
        row["dataset"],
        row["split"],
        row["source_id"],
        row["group_id"],
        row["sample_id"],
        row["origin"],
    )


def _split_mechanism(row: Mapping[str, Any]) -> str:
    parameters = row.get("parameters")
    if not isinstance(parameters, Mapping):
        raise EvaluationError("parameters", "split row must carry a parameters object")
    mechanism = parameters.get("mechanism")
    if not isinstance(mechanism, str) or not mechanism.strip():
        raise EvaluationError("parameters.mechanism", "split row parameters.mechanism must be a non-empty string")
    return mechanism


def _canonical_float32_sha256(values: np.ndarray) -> str:
    """SHA-256 of contiguous little-endian float32 bytes in T/C/H/W order."""

    if not isinstance(values, np.ndarray):
        raise EvaluationError("values", "must be a NumPy array")
    if values.dtype != np.float32:
        raise EvaluationError("values", "must be float32")
    contiguous = np.ascontiguousarray(values, dtype="<f4")
    return hashlib.sha256(contiguous.tobytes(order="C")).hexdigest()


def _validate_source_frames(frames: Any, *, label: str) -> np.ndarray:
    if not isinstance(frames, np.ndarray):
        raise EvaluationError(label, "source provider must return a NumPy array")
    if frames.dtype != np.float32:
        raise EvaluationError(label, "source frames must be float32")
    if frames.shape != (20, 1, 64, 64):
        raise EvaluationError(label, "source frames must have shape [20,1,64,64]")
    if not bool(np.isfinite(frames).all()):
        raise EvaluationError(label, "source frames must be finite")
    if bool((frames < 0).any()) or bool((frames > 1).any()):
        raise EvaluationError(label, "source frames must be in [0,1]")
    return frames


def _source_frames(
    split_row: Mapping[str, Any],
    source_provider: Callable[[Mapping[str, Any]], np.ndarray] | Mapping[tuple[Any, ...], np.ndarray],
) -> np.ndarray:
    key = _source_identity_key(split_row)
    if isinstance(source_provider, Mapping):
        if key not in source_provider:
            raise EvaluationError(
                "source_provider",
                f"missing original source for sample {split_row['sample_id']}",
            )
        frames = source_provider[key]
    elif callable(source_provider):
        frames = source_provider(split_row)
    else:
        raise EvaluationError("source_provider", "must be a callable or a mapping keyed by full sample identity")
    return _validate_source_frames(frames, label=f"source:{split_row['sample_id']}")


def _source_hashes(frames: np.ndarray) -> dict[str, str]:
    return {
        "source_sha256": _canonical_float32_sha256(frames),
        "protected_tail_sha256": _canonical_float32_sha256(frames[8:10]),
        "target_sha256": _canonical_float32_sha256(frames[10:20]),
    }


def score_predictions(predictions: np.ndarray, targets: np.ndarray) -> StepScores:
    """Return float64 full-image MSE/MAE at every sample and prediction step."""

    _validate_eval_batch(predictions, "predictions")
    _validate_eval_batch(targets, "targets")
    if predictions.shape != targets.shape:
        raise EvaluationError("shape", "predictions and targets must have identical shapes")
    prediction64 = predictions.astype(np.float64)
    target64 = targets.astype(np.float64)
    difference = prediction64 - target64
    mse = np.mean(difference * difference, axis=(2, 3, 4))
    mae = np.mean(np.abs(difference), axis=(2, 3, 4))
    if not bool(np.isfinite(mse).all()) or not bool(np.isfinite(mae).all()):
        raise EvaluationError("scores", "non-finite MSE/MAE")
    return StepScores(mse=mse, mae=mae)


def _validate_metric_row_inputs(
    split_row: Mapping[str, Any],
    *,
    run_id: str,
    model: str,
    seed: int,
    context: int,
    perturbation: str,
    repeat: int,
    perturbation_seed: int | None,
    permutation: Sequence[int] | None,
    pixels_changed: int,
) -> None:
    if not isinstance(split_row, Mapping):
        raise EvaluationError("split_row", "must be a mapping")
    if type(seed) is not int:
        raise EvaluationError("seed", "must be an integer")
    if context not in (2, 10):
        raise EvaluationError("context", "must be 2 or 10")
    if perturbation not in ("clean", "shuffle", "reverse", "fill"):
        raise EvaluationError("perturbation", "must be clean, shuffle, reverse or fill")
    if type(repeat) is not int or repeat < 0:
        raise EvaluationError("repeat", "must be a non-negative integer")
    if type(pixels_changed) is not int or pixels_changed < 0:
        raise EvaluationError("pixels_changed", "must be a non-negative integer")
    if perturbation == "clean":
        if repeat != 0 or perturbation_seed is not None or permutation is not None:
            raise EvaluationError("clean", "clean rows must have repeat=0 and no random parameters")
        if pixels_changed != 0:
            raise EvaluationError("pixels_changed", "clean rows must report zero changed pixels")
    elif perturbation == "shuffle":
        if context != 10 or not 1 <= repeat <= 5:
            raise EvaluationError("shuffle", "shuffle rows require long context and repeat 1..5")
        if type(perturbation_seed) is not int:
            raise EvaluationError("perturbation_seed", "shuffle rows require an integer seed")
        if permutation is None:
            raise EvaluationError("permutation", "shuffle rows require a permutation")
        values = tuple(permutation)
        if len(values) != 8 or sorted(values) != list(range(8)) or values == tuple(range(8)):
            raise EvaluationError("permutation", "must be a non-identity permutation of 0..7")
    else:
        if context != 10 or repeat != 0:
            raise EvaluationError(perturbation, "reverse/fill require long context and repeat=0")
        if perturbation_seed is not None or permutation is not None:
            raise EvaluationError("perturbation", "reverse/fill must not have random parameters")
    del run_id, model


def metric_rows_for_prediction(
    split_row: Mapping[str, Any],
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    run_id: str,
    model: str,
    seed: int,
    context: int,
    perturbation: str,
    repeat: int,
    perturbation_seed: int | None = None,
    permutation: Sequence[int] | None = None,
    pixels_changed: int = 0,
    mechanism: str | None = None,
    history: np.ndarray,
) -> list[dict[str, Any]]:
    """Build ten A4 metric rows for one sample, independently checking content.

    Verify the target, window length and actual transformed history before
    emitting records. The checked entry also verifies the plan and counts.
    """

    _validate_metric_row_inputs(
        split_row,
        run_id=run_id,
        model=model,
        seed=seed,
        context=context,
        perturbation=perturbation,
        repeat=repeat,
        perturbation_seed=perturbation_seed,
        permutation=permutation,
        pixels_changed=pixels_changed,
    )
    scores = score_predictions(prediction, target)
    if scores.mse.shape != (1, 10):
        raise EvaluationError("shape", "one sample and ten prediction steps are required")
    target_digest = _canonical_float32_sha256(target)
    if target_digest != split_row["target_sha256"]:
        raise EvaluationError(
            "target_sha256",
            "actual target bytes do not match the split target digest",
        )
    if not isinstance(history, np.ndarray) or history.dtype != np.float32:
        raise EvaluationError("history", "must be a float32 NumPy array")
    if history.ndim != 5 or history.shape[0] != 1 or history.shape[1] not in (2, 10):
        raise EvaluationError("history", "must have shape [1,T,1,64,64] with T=2 or 10")
    if history.shape[2:] != (1, 64, 64):
        raise EvaluationError("history", "must have one 64x64 channel")
    if not bool(np.isfinite(history).all()):
        raise EvaluationError("history", "must contain only finite values")
    if bool((history < 0).any()) or bool((history > 1).any()):
        raise EvaluationError("history", "must be in [0,1]")
    tail_digest = _canonical_float32_sha256(history[:, -2:])
    if tail_digest != split_row["protected_tail_sha256"]:
        raise EvaluationError(
            "protected_tail_sha256",
            "actual final two history frames do not match the split protected-tail digest",
        )
    if history.shape[1] != context:
        raise EvaluationError("history", "history length differs from the declared context")
    if context == 10:
        # Recover the original history for all invertible transforms. For fill,
        # every overwritten prefix frame must equal the protected ninth frame.
        if perturbation == "fill":
            if not np.all(history[:, :8] == history[:, 8:9]):
                raise EvaluationError("history", "fill did not repeat frame 8 throughout the prefix")
        else:
            original = history.copy()
            if perturbation == "shuffle":
                original[:, :8] = history[:, np.argsort(permutation)]
            elif perturbation == "reverse":
                original[:, :8] = history[:, 7::-1]
            source = np.concatenate((original, target), axis=1)
            if _canonical_float32_sha256(source) != split_row["source_sha256"]:
                raise EvaluationError("history", "history does not match the declared transformation")
    target_ids = list(split_row["target_ids"])
    rows: list[dict[str, Any]] = []
    for index in range(10):
        row: dict[str, Any] = {
            "run_id": run_id,
            "dataset": split_row["dataset"],
            "split": split_row["split"],
            "source_id": split_row["source_id"],
            "group_id": split_row["group_id"],
            "sample_id": split_row["sample_id"],
            "origin": split_row["origin"],
            "target_ids": target_ids,
            "seed": seed,
            "model": model,
            "context": context,
            "horizon": index + 1,
            "perturbation": perturbation,
            "repeat": repeat,
            "mse": float(scores.mse[0, index]),
            "mae": float(scores.mae[0, index]),
            "perturbation_seed": perturbation_seed,
            "permutation": None if permutation is None else list(permutation),
            "protected_tail_sha256": split_row["protected_tail_sha256"],
            "target_sha256": split_row["target_sha256"],
            "pixels_changed": pixels_changed,
            "record_type": "synthetic_fixture",
        }
        if mechanism is not None:
            row["mechanism"] = mechanism
        rows.append(row)
    return rows


def sample_identity_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Public full sample identity used for source/split lookup."""

    return _source_identity_key(row)


def canonical_float32_sha256(values: np.ndarray) -> str:
    """Public canonical hash for independent source-basis checks."""

    return _canonical_float32_sha256(values)


def source_frame_hashes(frames: np.ndarray) -> dict[str, str]:
    """Recompute source, protected-tail and target digests from raw pixels."""

    return dict(_source_hashes(_validate_source_frames(frames, label="source frames")))


def verify_split_sources(
    split_rows: Sequence[Mapping[str, Any]],
    source_provider: Callable[[Mapping[str, Any]], np.ndarray] | Mapping[tuple[Any, ...], np.ndarray],
) -> tuple[dict[str, Any], ...]:
    """Recompute split digests from original pixels; never use metric rows."""

    split_list = [dict(row) for row in split_rows]
    records.validate_split_manifest(split_list)
    checks: list[dict[str, Any]] = []
    for split in split_list:
        frames = _source_frames(split, source_provider)
        actual = _source_hashes(frames)
        for field in ("source_sha256", "protected_tail_sha256", "target_sha256"):
            if actual[field] != split[field]:
                raise EvaluationError(
                    field,
                    f"source pixels for sample {split['sample_id']!r} do not match the split {field}",
                )
        checks.append(
            {
                "dataset": split["dataset"],
                "split": split["split"],
                "source_id": split["source_id"],
                "mechanism": _split_mechanism(split),
                "group_id": split["group_id"],
                "sample_id": split["sample_id"],
                "origin": split["origin"],
                "source_sha256": actual["source_sha256"],
                "protected_tail_sha256": actual["protected_tail_sha256"],
                "target_sha256": actual["target_sha256"],
                "matches_split": True,
            }
        )
    return tuple(checks)


def _plan_map(
    split_rows: Sequence[Mapping[str, Any]],
    *,
    base_seed: int,
) -> dict[tuple[Any, ...], dict[int, perturbations.ShufflePlan]]:
    plans: dict[tuple[Any, ...], dict[int, perturbations.ShufflePlan]] = {}
    for split in split_rows:
        key = _source_identity_key(split)
        identity = perturbations.SampleIdentity(
            dataset=split["dataset"],
            split=split["split"],
            mechanism=_split_mechanism(split),
            group_id=split["group_id"],
            sample_id=split["sample_id"],
            origin=split["origin"],
        )
        plans[key] = {
            plan.repeat: plan
            for plan in perturbations.shuffle_plans_for_sample(identity, base_seed=base_seed)
        }
    return plans


def verify_metric_rows_against_sources(
    split_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
    source_provider: Callable[[Mapping[str, Any]], np.ndarray] | Mapping[tuple[Any, ...], np.ndarray],
    *,
    base_seed: int = 2024,
) -> tuple[dict[str, Any], ...]:
    """Independently bind every metric row to split and original pixels.

    Expected seeds/permutations are rebuilt from complete sample identity,
    frozen base seed and the full five-repeat dedup order. Metric-row seeds are
    never used as truth. Actual target/tail digests, changed-pixel counts,
    reverse/fill transforms, mechanism and complete sample membership are
    checked for every horizon before any summary is produced.
    """

    split_list = [dict(row) for row in split_rows]
    metric_list = [dict(row) for row in metric_rows]
    records.validate_split_manifest(split_list)
    records.validate_metrics(metric_list)
    split_by_key = {_source_identity_key(row): row for row in split_list}
    if len(split_by_key) != len(split_list):
        raise EvaluationError("sample_id", "split contains duplicate complete sample identities")
    group_mechanisms: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for split in split_list:
        group_mechanisms[(split["dataset"], split["split"], split["group_id"])].add(
            _split_mechanism(split)
        )
    for group_key, mechanisms in group_mechanisms.items():
        if len(mechanisms) != 1:
            raise EvaluationError(
                "group_id",
                f"split group {group_key[2]!r} contains conflicting mechanisms",
            )
    metric_keys = {_source_identity_key(row) for row in metric_list}
    if metric_keys != set(split_by_key):
        raise EvaluationError(
            "sample_id",
            "metric sample set must equal the complete split; no intersection fallback is used",
        )
    plan_map = _plan_map(split_list, base_seed=base_seed)
    source_cache: dict[tuple[Any, ...], np.ndarray] = {}
    checks: list[dict[str, Any]] = []
    for row in metric_list:
        key = _source_identity_key(row)
        split = split_by_key.get(key)
        if split is None:
            raise EvaluationError(
                "sample_id",
                f"metric row refers to sample {row['sample_id']!r} absent from the complete split",
            )
        if key not in source_cache:
            source_cache[key] = _source_frames(split, source_provider)
        frames = source_cache[key]
        split_mechanism = _split_mechanism(split)
        if row["mechanism"] != split_mechanism:
            raise EvaluationError(
                "mechanism",
                f"metric mechanism {row['mechanism']!r} does not match split parameters.mechanism "
                f"{split_mechanism!r} for sample {row['sample_id']!r}",
            )
        if row["target_ids"] != list(split["target_ids"]):
            raise EvaluationError(
                "target_ids",
                f"metric target_ids do not match the split for sample {row['sample_id']!r}",
            )
        actual = _source_hashes(frames)
        if row["target_sha256"] != actual["target_sha256"]:
            raise EvaluationError(
                "target_sha256",
                f"metric target digest does not match original target pixels for sample {row['sample_id']!r}",
            )
        if row["protected_tail_sha256"] != actual["protected_tail_sha256"]:
            raise EvaluationError(
                "protected_tail_sha256",
                f"metric protected-tail digest does not match original pixels for sample {row['sample_id']!r}",
            )
        perturbation = row["perturbation"]
        repeat = int(row["repeat"])
        expected_seed: int | None = None
        expected_permutation: list[int] | None = None
        if perturbation == "clean":
            transformed = frames[:10][None]
            expected_pixels = 0
        elif perturbation == "shuffle":
            plans = plan_map[key]
            plan = plans.get(repeat)
            if plan is None:
                raise EvaluationError(
                    "repeat",
                    f"no independent shuffle plan exists for repeat {repeat} of sample {row['sample_id']!r}",
                )
            expected_seed = plan.seed
            expected_permutation = list(plan.permutation)
            transformed = perturbations.apply_permutation(frames[:10][None], plan.permutation)
            expected_pixels = perturbations.changed_pixel_count(frames[:10][None], transformed)
        elif perturbation == "reverse":
            transformed = perturbations.reverse_prefix(frames[:10][None])
            expected_pixels = perturbations.changed_pixel_count(frames[:10][None], transformed)
        elif perturbation == "fill":
            transformed = perturbations.fill_prefix(frames[:10][None])
            expected_pixels = perturbations.changed_pixel_count(frames[:10][None], transformed)
        else:
            raise EvaluationError("perturbation", f"unsupported perturbation {perturbation!r}")
        if int(row["pixels_changed"]) != expected_pixels:
            raise EvaluationError(
                "pixels_changed",
                f"row reports {row['pixels_changed']} changed pixels; independent pixels give "
                f"{expected_pixels} for sample {row['sample_id']!r}, {perturbation}, repeat {repeat}",
            )
        if row["perturbation_seed"] != expected_seed:
            raise EvaluationError(
                "perturbation_seed",
                f"row seed {row['perturbation_seed']!r} does not match independent plan seed "
                f"{expected_seed!r} for sample {row['sample_id']!r}, {perturbation}, repeat {repeat}",
            )
        actual_permutation = None if row["permutation"] is None else list(row["permutation"])
        if actual_permutation != expected_permutation:
            raise EvaluationError(
                "permutation",
                f"row permutation does not match the independent plan for sample "
                f"{row['sample_id']!r}, {perturbation}, repeat {repeat}",
            )
        tail_digest = _canonical_float32_sha256(transformed[:, -2:])
        if tail_digest != actual["protected_tail_sha256"]:
            raise EvaluationError(
                "protected_tail_sha256",
                f"processed history changed protected frames for sample {row['sample_id']!r}",
            )
        checks.append(
            {
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "mechanism": row["mechanism"],
                "context": row["context"],
                "perturbation": perturbation,
                "repeat": repeat,
                "horizon": row["horizon"],
                "expected_seed": expected_seed,
                "actual_seed": row["perturbation_seed"],
                "expected_permutation": expected_permutation,
                "actual_permutation": actual_permutation,
                "expected_pixels_changed": expected_pixels,
                "actual_pixels_changed": row["pixels_changed"],
                "expected_target_sha256": actual["target_sha256"],
                "actual_target_sha256": row["target_sha256"],
                "expected_protected_tail_sha256": actual["protected_tail_sha256"],
                "actual_protected_tail_sha256": row["protected_tail_sha256"],
                "source_sha256": actual["source_sha256"],
                "matches": True,
            }
        )
    return tuple(checks)


def checked_evaluation(
    split_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
    run_manifests: Sequence[Mapping[str, Any]],
    source_provider: Callable[[Mapping[str, Any]], np.ndarray] | Mapping[tuple[Any, ...], np.ndarray],
    *,
    expected_split: str,
    expected_config_sha256: str,
    expected_data_sha256: str,
    expected_dataset: str | None = None,
    include_optional: bool = False,
    base_seed: int = 2024,
) -> CheckedEvaluation:
    """The checked entry: A4 structure then C3 source/perturbation basis.

    Order: (1) A4 complete pairing/run/version/duplicate validation;
    (2) independent split source/tail/target recomputation; (3) independent
    per-row target, plan, seed, permutation, changed-pixel, protected-frame and
    mechanism checks; (4) split-authoritative per-sample/group/stratum effects.
    Call this before producing or presenting summaries and intervals.
    """

    split_list = [dict(row) for row in split_rows]
    metric_list = [dict(row) for row in metric_rows]
    manifest_list = [dict(row) for row in run_manifests]
    a4_summary = records.validate_evaluation(
        split_list,
        metric_list,
        manifest_list,
        expected_split=expected_split,
        expected_config_sha256=expected_config_sha256,
        expected_data_sha256=expected_data_sha256,
        expected_dataset=expected_dataset,
        include_optional=include_optional,
    )
    source_checks = verify_split_sources(split_list, source_provider)
    metric_checks = verify_metric_rows_against_sources(
        split_list,
        metric_list,
        source_provider,
        base_seed=base_seed,
    )
    samples = per_sample_effects(metric_list, split_rows=split_list)
    groups = group_effects(samples)
    strata = stratum_effects(groups)
    return CheckedEvaluation(
        a4_summary=a4_summary,
        split_rows=tuple(split_list),
        metric_rows=tuple(metric_list),
        run_manifests=tuple(manifest_list),
        source_checks=source_checks,
        metric_checks=metric_checks,
        samples=tuple(samples),
        groups=tuple(groups),
        strata=tuple(strata),
    )


def load_checked_evaluation(
    config_path: str,
    root: str,
    run_ids: Sequence[str],
    source_provider: Callable[[Mapping[str, Any]], np.ndarray] | Mapping[tuple[Any, ...], np.ndarray],
    *,
    expected_split: str,
    expected_config_sha256: str,
    expected_data_sha256: str,
    expected_dataset: str | None = None,
    include_optional: bool = False,
    base_seed: int = 2024,
) -> CheckedEvaluation:
    """Read A4 files back and run the full checked entry on the readback."""

    paths = validate_config(load_config(config_path), root)
    split_path = paths["derived"] / records.SPLIT_MANIFEST_FILENAME
    for path, expected, field in (
        (Path(config_path), expected_config_sha256, "config_sha256"),
        (split_path, expected_data_sha256, "data_sha256"),
    ):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise EvaluationError(field, f"{path.name} bytes differ from the expected digest")
    split_rows = records.read_split_manifest(config_path, root)
    metric_rows = records.read_metrics(config_path, root)
    run_manifests = [
        records.read_run_manifest(config_path, root, run_id)
        for run_id in run_ids
    ]
    return checked_evaluation(
        split_rows,
        metric_rows,
        run_manifests,
        source_provider,
        expected_split=expected_split,
        expected_config_sha256=expected_config_sha256,
        expected_data_sha256=expected_data_sha256,
        expected_dataset=expected_dataset,
        include_optional=include_optional,
        base_seed=base_seed,
    )


def _sample_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row["dataset"],
        row.get("mechanism"),
        row["split"],
        row["model"],
        row["seed"],
        row["group_id"],
        row["sample_id"],
        row["origin"],
        tuple(row["target_ids"]),
    )


def _validate_exact_horizons(rows: Sequence[Mapping[str, Any]], *, label: str) -> None:
    horizons = sorted(row["horizon"] for row in rows)
    if horizons != list(range(1, 11)):
        raise EvaluationError(label, "requires exactly horizons 1..10")


def per_sample_effects(
    metric_rows: Sequence[Mapping[str, Any]],
    *,
    split_rows: Sequence[Mapping[str, Any]] | None = None,
) -> list[SampleEffect]:
    """Compute E2/E10/Ep, reverse/fill and S/G/D per sample from A4 rows.

    Without ``split_rows`` this is the pure algebraic helper for already
    reviewed rows; metric labels supply the mechanism. With ``split_rows`` the
    complete split and its complete member lists are authoritative: metric
    mechanism labels are checked against parameters.mechanism and the split
    mechanism/group/sample identity is used for grouping.
    """

    rows = [dict(row) for row in metric_rows]
    records.validate_metrics(rows)
    split_by_key: dict[tuple[Any, ...], dict[str, Any]] | None = None
    if split_rows is not None:
        split_list = [dict(row) for row in split_rows]
        records.validate_split_manifest(split_list)
        split_by_key = {_source_identity_key(row): row for row in split_list}
        group_mechanisms: dict[tuple[Any, ...], set[str]] = defaultdict(set)
        for split in split_list:
            group_mechanisms[
                (split["dataset"], split["split"], split["group_id"])
            ].add(_split_mechanism(split))
        for group_key, mechanisms in group_mechanisms.items():
            if len(mechanisms) != 1:
                raise EvaluationError(
                    "group_id",
                    f"split group {group_key[2]!r} contains conflicting mechanisms",
                )
        metric_keys = {_source_identity_key(row) for row in rows}
        expected_keys = set(split_by_key)
        if metric_keys != expected_keys:
            missing = sorted(str(key[-2]) for key in expected_keys - metric_keys)
            extra = sorted(str(key[-2]) for key in metric_keys - expected_keys)
            raise EvaluationError(
                "sample_id",
                f"metric sample set must equal the complete split; missing={missing}, extra={extra}",
            )
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        _validate_metric_row_inputs(
            row,
            run_id=row["run_id"],
            model=row["model"],
            seed=row["seed"],
            context=row["context"],
            perturbation=row["perturbation"],
            repeat=row["repeat"],
            perturbation_seed=row["perturbation_seed"],
            permutation=row["permutation"],
            pixels_changed=row["pixels_changed"],
        )
        if "mechanism" not in row or not isinstance(row["mechanism"], str) or not row["mechanism"]:
            raise EvaluationError("mechanism", "metric rows must carry a non-empty mechanism for grouped summaries")
        if split_by_key is not None:
            split = split_by_key[_source_identity_key(row)]
            split_mechanism = _split_mechanism(split)
            if row["mechanism"] != split_mechanism:
                raise EvaluationError(
                    "mechanism",
                    f"metric mechanism {row['mechanism']!r} does not match split mechanism "
                    f"{split_mechanism!r} for sample {row['sample_id']!r}",
                )
            if row["target_ids"] != list(split["target_ids"]):
                raise EvaluationError(
                    "target_ids",
                    f"metric target_ids do not match the split for sample {row['sample_id']!r}",
                )
            # The split is authoritative; keep the checked label for the pure
            # aggregation below after proving it agrees with split metadata.
            row["mechanism"] = split_mechanism
        grouped.setdefault(_sample_key(row), []).append(row)

    effects: list[SampleEffect] = []
    for key, sample_rows in sorted(grouped.items(), key=lambda item: tuple(str(value) for value in item[0])):
        dataset, mechanism, split, model, seed, group_id, sample_id, origin, target_ids = key
        short_clean = [
            row for row in sample_rows
            if row["context"] == 2 and row["perturbation"] == "clean" and row["repeat"] == 0
        ]
        long_clean = [
            row for row in sample_rows
            if row["context"] == 10 and row["perturbation"] == "clean" and row["repeat"] == 0
        ]
        shuffle_rows = [
            row for row in sample_rows
            if row["context"] == 10 and row["perturbation"] == "shuffle"
        ]
        reverse_rows = [
            row for row in sample_rows
            if row["context"] == 10 and row["perturbation"] == "reverse" and row["repeat"] == 0
        ]
        fill_rows = [
            row for row in sample_rows
            if row["context"] == 10 and row["perturbation"] == "fill" and row["repeat"] == 0
        ]
        _validate_exact_horizons(short_clean, label="short clean")
        _validate_exact_horizons(long_clean, label="long clean")
        repeats: dict[int, list[Mapping[str, Any]]] = {}
        for row in shuffle_rows:
            repeats.setdefault(int(row["repeat"]), []).append(row)
        if sorted(repeats) != [1, 2, 3, 4, 5]:
            raise EvaluationError("shuffle", "requires five distinct shuffle repeats 1..5 for every sample")
        ordered_repeats: dict[int, list[Mapping[str, Any]]] = {}
        for repeat, repeat_rows in repeats.items():
            _validate_exact_horizons(repeat_rows, label=f"shuffle repeat {repeat}")
            ordered_repeats[repeat] = sorted(repeat_rows, key=lambda row: row["horizon"])
        if reverse_rows and not fill_rows or fill_rows and not reverse_rows:
            raise EvaluationError("optional", "reverse and fill must be complete together")
        if reverse_rows:
            _validate_exact_horizons(reverse_rows, label="reverse")
        if fill_rows:
            _validate_exact_horizons(fill_rows, label="fill")

        short_step = tuple(float(row["mse"]) for row in sorted(short_clean, key=lambda row: row["horizon"]))
        long_step = tuple(float(row["mse"]) for row in sorted(long_clean, key=lambda row: row["horizon"]))
        shuffle_repeat_means = tuple(
            float(np.mean([row["mse"] for row in ordered_repeats[repeat]]))
            for repeat in range(1, 6)
        )
        shuffle_step = tuple(
            float(np.mean([ordered_repeats[repeat][horizon - 1]["mse"] for repeat in range(1, 6)]))
            for horizon in range(1, 11)
        )
        reverse_step = None
        fill_step = None
        if reverse_rows and fill_rows:
            reverse_step = tuple(float(row["mse"]) for row in sorted(reverse_rows, key=lambda row: row["horizon"]))
            fill_step = tuple(float(row["mse"]) for row in sorted(fill_rows, key=lambda row: row["horizon"]))
        e2 = float(np.mean(short_step))
        e10 = float(np.mean(long_step))
        ep = float(np.mean(shuffle_repeat_means))
        e_reverse = float(np.mean(reverse_step)) if reverse_step is not None else None
        e_fill = float(np.mean(fill_step)) if fill_step is not None else None
        effects.append(
            SampleEffect(
                dataset=str(dataset),
                mechanism=str(mechanism),
                split=str(split),
                model=str(model),
                seed=int(seed),
                group_id=str(group_id),
                sample_id=str(sample_id),
                origin=int(origin),
                e2=e2,
                e10=e10,
                ep=ep,
                e_reverse=e_reverse,
                e_fill=e_fill,
                s=ep - e10,
                g=e2 - e10,
                d=ep - e2,
                short_step_mse=short_step,
                long_step_mse=long_step,
                shuffle_step_mse=shuffle_step,
                shuffle_repeat_means=shuffle_repeat_means,
                reverse_step_mse=reverse_step,
                fill_step_mse=fill_step,
            )
        )
    if not effects:
        raise EvaluationError("samples", "no per-sample effects were produced")
    return effects


def group_effects(samples: Sequence[SampleEffect]) -> list[GroupEffect]:
    """Average members equally inside each complete group."""

    grouped: dict[tuple[Any, ...], list[SampleEffect]] = {}
    for sample in samples:
        if not isinstance(sample, SampleEffect):
            raise EvaluationError("samples", "must contain SampleEffect")
        key = (sample.dataset, sample.mechanism, sample.split, sample.model, sample.seed, sample.group_id)
        grouped.setdefault(key, []).append(sample)
    groups: list[GroupEffect] = []
    for key, members in sorted(grouped.items(), key=lambda item: tuple(str(value) for value in item[0])):
        dataset, mechanism, split, model, seed, group_id = key
        member_ids = tuple(sorted(member.sample_id for member in members))
        if len(set(member_ids)) != len(member_ids):
            raise EvaluationError("group_id", "duplicate member sample_id inside a group")
        e2 = float(np.mean([member.e2 for member in members]))
        e10 = float(np.mean([member.e10 for member in members]))
        ep = float(np.mean([member.ep for member in members]))
        reverse_values = [member.e_reverse for member in members]
        fill_values = [member.e_fill for member in members]
        e_reverse = None if any(value is None for value in reverse_values) else float(np.mean(reverse_values))
        e_fill = None if any(value is None for value in fill_values) else float(np.mean(fill_values))
        groups.append(
            GroupEffect(
                dataset=str(dataset),
                mechanism=str(mechanism),
                split=str(split),
                model=str(model),
                seed=int(seed),
                group_id=str(group_id),
                members=member_ids,
                member_count=len(members),
                e2=e2,
                e10=e10,
                ep=ep,
                e_reverse=e_reverse,
                e_fill=e_fill,
                s=ep - e10,
                g=e2 - e10,
                d=ep - e2,
            )
        )
    if not groups:
        raise EvaluationError("groups", "no group effects were produced")
    return groups


def stratum_effects(groups: Sequence[GroupEffect]) -> list[StratumEffect]:
    """Average complete groups equally inside each dataset/mechanism/model/seed stratum."""

    grouped: dict[tuple[Any, ...], list[GroupEffect]] = {}
    for group in groups:
        if not isinstance(group, GroupEffect):
            raise EvaluationError("groups", "must contain GroupEffect")
        key = (group.dataset, group.mechanism, group.split, group.model, group.seed)
        grouped.setdefault(key, []).append(group)
    strata: list[StratumEffect] = []
    for key, members in sorted(grouped.items(), key=lambda item: tuple(str(value) for value in item[0])):
        dataset, mechanism, split, model, seed = key
        e2 = float(np.mean([member.e2 for member in members]))
        e10 = float(np.mean([member.e10 for member in members]))
        ep = float(np.mean([member.ep for member in members]))
        reverse_values = [member.e_reverse for member in members]
        fill_values = [member.e_fill for member in members]
        e_reverse = None if any(value is None for value in reverse_values) else float(np.mean(reverse_values))
        e_fill = None if any(value is None for value in fill_values) else float(np.mean(fill_values))
        strata.append(
            StratumEffect(
                dataset=str(dataset),
                mechanism=str(mechanism),
                split=str(split),
                model=str(model),
                seed=int(seed),
                group_count=len(members),
                sample_count=sum(member.member_count for member in members),
                e2=e2,
                e10=e10,
                ep=ep,
                e_reverse=e_reverse,
                e_fill=e_fill,
                s=ep - e10,
                g=e2 - e10,
                d=ep - e2,
            )
        )
    if not strata:
        raise EvaluationError("strata", "no stratum effects were produced")
    return strata


def paired_group_bootstrap(
    groups: Sequence[GroupEffect],
    *,
    resamples: int = 2000,
    seed: int = 731,
    quantiles: tuple[float, float] = (0.025, 0.975),
) -> BootstrapResult:
    """Paired bootstrap over sorted complete group_ids for one stratum."""

    if not groups:
        raise EvaluationError("groups", "must not be empty")
    first = groups[0]
    stratum = (first.dataset, first.mechanism, first.split, first.model, first.seed)
    for group in groups:
        if (group.dataset, group.mechanism, group.split, group.model, group.seed) != stratum:
            raise EvaluationError("groups", "bootstrap must remain inside one dataset/mechanism/model/seed stratum")
    if type(resamples) is not int or resamples < 1:
        raise EvaluationError("resamples", "must be a positive integer")
    if type(seed) is not int:
        raise EvaluationError("seed", "must be an integer")
    if len(quantiles) != 2 or not all(isinstance(value, (int, float)) and 0.0 <= float(value) <= 1.0 for value in quantiles):
        raise EvaluationError("quantiles", "must be two probabilities in [0,1]")
    if not float(quantiles[0]) < float(quantiles[1]):
        raise EvaluationError("quantiles", "lower quantile must be below upper quantile")
    ordered = sorted(groups, key=lambda group: group.group_id)
    group_ids = tuple(group.group_id for group in ordered)
    if len(set(group_ids)) != len(group_ids):
        raise EvaluationError("group_id", "duplicate complete group_id in bootstrap input")
    s_values = np.array([group.s for group in ordered], dtype=np.float64)
    g_values = np.array([group.g for group in ordered], dtype=np.float64)
    d_values = np.array([group.d for group in ordered], dtype=np.float64)
    if not (np.isfinite(s_values).all() and np.isfinite(g_values).all() and np.isfinite(d_values).all()):
        raise EvaluationError("effects", "bootstrap inputs must be finite")
    rng = random.Random(seed)
    count = len(ordered)
    indices = tuple(
        tuple(rng.randrange(count) for _ in range(count))
        for _ in range(resamples)
    )
    s_bootstrap = np.array([float(s_values[list(index)].mean()) for index in indices], dtype=np.float64)
    g_bootstrap = np.array([float(g_values[list(index)].mean()) for index in indices], dtype=np.float64)
    d_bootstrap = np.array([float(d_values[list(index)].mean()) for index in indices], dtype=np.float64)
    s_interval = np.quantile(s_bootstrap, quantiles, method="linear")
    g_interval = np.quantile(g_bootstrap, quantiles, method="linear")
    d_interval = np.quantile(d_bootstrap, quantiles, method="linear")
    return BootstrapResult(
        dataset=first.dataset,
        mechanism=first.mechanism,
        split=first.split,
        model=first.model,
        seed=first.seed,
        group_ids=group_ids,
        resamples=resamples,
        bootstrap_seed=seed,
        generator="python random.Random (Mersenne Twister)",
        quantile_method="numpy.quantile(method='linear')",
        quantiles=(float(quantiles[0]), float(quantiles[1])),
        group_s=tuple(float(value) for value in s_values),
        group_g=tuple(float(value) for value in g_values),
        group_d=tuple(float(value) for value in d_values),
        indices=indices,
        s_bootstrap=tuple(float(value) for value in s_bootstrap),
        g_bootstrap=tuple(float(value) for value in g_bootstrap),
        d_bootstrap=tuple(float(value) for value in d_bootstrap),
        s_interval=(float(s_interval[0]), float(s_interval[1])),
        g_interval=(float(g_interval[0]), float(g_interval[1])),
        d_interval=(float(d_interval[0]), float(d_interval[1])),
        s_point=float(s_values.mean()),
        g_point=float(g_values.mean()),
        d_point=float(d_values.mean()),
    )


def last_frame_copy_predictor(history: np.ndarray) -> np.ndarray:
    """Deterministic negative-control interface: repeat the final history frame."""

    if not isinstance(history, np.ndarray) or history.dtype != np.float32:
        raise EvaluationError("history", "must be a float32 NumPy array")
    if history.ndim != 5 or history.shape[0] < 1 or history.shape[1] not in (2, 10):
        raise EvaluationError("history", "must have shape [B,T,1,64,64] with T=2 or 10")
    if history.shape[2:] != (1, 64, 64):
        raise EvaluationError("history", "must have one 64x64 channel")
    if not bool(np.isfinite(history).all()) or bool((history < 0).any()) or bool((history > 1).any()):
        raise EvaluationError("history", "must be finite in [0,1]")
    return np.repeat(history[:, -1:, :, :, :], 10, axis=1).astype(np.float32, copy=True)


def prefix_order_probe_predictor(history: np.ndarray) -> np.ndarray:
    """Deterministic long-window probe explicitly dependent on early-frame order.

    Weights 8..1 apply to frames 0..7; frames 8..9 have zero weight. The
    weighted image is repeated for all ten future steps. This is a test probe,
    not a model or a claim about motion.
    """

    if not isinstance(history, np.ndarray) or history.dtype != np.float32:
        raise EvaluationError("history", "must be a float32 NumPy array")
    if history.ndim != 5 or history.shape[0] < 1 or history.shape[1] != 10:
        raise EvaluationError("history", "prefix probe requires [B,10,1,64,64]")
    if history.shape[2:] != (1, 64, 64):
        raise EvaluationError("history", "must have one 64x64 channel")
    if not bool(np.isfinite(history).all()) or bool((history < 0).any()) or bool((history > 1).any()):
        raise EvaluationError("history", "must be finite in [0,1]")
    weights = np.array([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0], dtype=np.float64)
    weights = weights.reshape((1, 10, 1, 1, 1))
    weighted = np.sum(history.astype(np.float64) * weights, axis=1) / float(weights.sum())
    weighted = np.clip(weighted, 0.0, 1.0).astype(np.float32)
    return np.repeat(weighted[:, None, :, :, :], 10, axis=1)


def validate_a4_evaluation(
    split_rows: Sequence[Mapping[str, Any]],
    metric_rows: Sequence[Mapping[str, Any]],
    run_manifests: Sequence[Mapping[str, Any]],
    *,
    expected_split: str,
    expected_config_sha256: str,
    expected_data_sha256: str,
    expected_dataset: str | None = None,
    include_optional: bool = False,
):
    """Thin A4 pairing wrapper; all substantive checks stay in records.py."""

    return records.validate_evaluation(
        split_rows,
        metric_rows,
        run_manifests,
        expected_split=expected_split,
        expected_config_sha256=expected_config_sha256,
        expected_data_sha256=expected_data_sha256,
        expected_dataset=expected_dataset,
        include_optional=include_optional,
    )


__all__ = [
    "BootstrapResult",
    "CheckedEvaluation",
    "EvaluationError",
    "GroupEffect",
    "SampleEffect",
    "StratumEffect",
    "StepScores",
    "canonical_float32_sha256",
    "checked_evaluation",
    "group_effects",
    "last_frame_copy_predictor",
    "load_checked_evaluation",
    "metric_rows_for_prediction",
    "paired_group_bootstrap",
    "per_sample_effects",
    "prefix_order_probe_predictor",
    "sample_identity_key",
    "score_predictions",
    "source_frame_hashes",
    "stratum_effects",
    "validate_a4_evaluation",
    "verify_metric_rows_against_sources",
    "verify_split_sources",
]
