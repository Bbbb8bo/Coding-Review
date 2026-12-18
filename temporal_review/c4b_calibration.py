"""C4b offline preparation for single-GPU 50-step calibration.

The module is deliberately separate from B5's analytic calibration module
(``temporal_review.calibration``). It builds deterministic paired SYN-01/SYN-03
training plans, provides a small device-aware update loop with sample-count
accumulation, and records measurement/failure evidence. It never runs the
future 50-step single-GPU calibration by itself and never touches the C2
trainer or its checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from temporal_review import occlusion, synthetic
from temporal_review.rendering import sha256_float32
from temporal_review.trainer import TrainConfig, make_model, make_optimizer


SEED = 2024
EFFECTIVE_BATCH = 8
MAX_CALIBRATION_UPDATES = 50
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
HORIZON = 10
DEFAULT_TRAIN_GROUP_LIMIT = 8
MECHANISMS = ("SYN-01", "SYN-03")
CONTEXT_LENGTHS = (2, 10)
MODES = ("dry-run", "cpu-smoke", "gpu-calibrate")
DEVICES = ("cpu", "cuda")
SEGMENT_UPDATES = 1500
SEGMENT_VALIDATIONS = 10
SEGMENT_SAVES = 10
EXTENDED_UPDATES = 3000
START_CONDITIONS = ("SYN-01_T2", "SYN-01_T10", "SYN-03_T2", "SYN-03_T10")
ADDITION_CONDITIONS = ("SYN-02_T2", "SYN-02_T10")
ALL_BUDGET_CONDITIONS = START_CONDITIONS + ADDITION_CONDITIONS
EXTENSION_PAIRS = {
    "SYN-01": ("SYN-01_T2", "SYN-01_T10"),
    "SYN-03": ("SYN-03_T2", "SYN-03_T10"),
    "SYN-02": ("SYN-02_T2", "SYN-02_T10"),
}


class CalibrationError(RuntimeError):
    """Field-localized calibration planning, contract or run failure."""

    def __init__(self, field: str, problem: str, *, stage: str = "") -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem
        self.stage = stage


@dataclass(frozen=True)
class CalibrationSample:
    mechanism: str
    dataset: str
    split: str
    group_id: str
    sample_id: str
    source_id: str
    member_index: int
    origin: int
    target_ids: tuple[int, ...]
    source_sha256: str
    target_sha256: str
    frames: np.ndarray

    def metadata(self) -> dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "dataset": self.dataset,
            "split": self.split,
            "group_id": self.group_id,
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "member_index": self.member_index,
            "origin": self.origin,
            "target_ids": list(self.target_ids),
            "source_sha256": self.source_sha256,
            "target_sha256": self.target_sha256,
        }


@dataclass(frozen=True)
class BatchPlan:
    batch_id: str
    update: int
    sample_ids: tuple[str, ...]
    target_digest: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "update": self.update,
            "sample_ids": list(self.sample_ids),
            "target_digest": self.target_digest,
        }


@dataclass(frozen=True)
class ConditionPlan:
    name: str
    mechanism: str
    context_length: int
    seed: int
    effective_batch: int
    physical_batch: int
    max_updates: int
    train_group_limit: int
    initialization_digest: str
    sample_order: tuple[str, ...]
    batches: tuple[BatchPlan, ...]
    output_dir: str
    sample_metadata: tuple[dict[str, Any], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mechanism": self.mechanism,
            "context_length": self.context_length,
            "seed": self.seed,
            "effective_batch": self.effective_batch,
            "physical_batch": self.physical_batch,
            "max_updates": self.max_updates,
            "train_group_limit": self.train_group_limit,
            "initialization_digest": self.initialization_digest,
            "sample_order": list(self.sample_order),
            "batches": [batch.as_dict() for batch in self.batches],
            "output_dir": self.output_dir,
            "sample_metadata": list(self.sample_metadata),
        }


@dataclass(frozen=True)
class CalibrationPlan:
    mode: str
    device: str
    seed: int
    effective_batch: int
    physical_batch: int
    max_updates: int
    train_group_limit: int
    initialization_digest: str
    conditions: tuple[ConditionPlan, ...]
    warmup_forward_passes: int
    budget_formula: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "c4b-calibration-plan-v1",
            "record_type": "synthetic_fixture",
            "stage": "C4b-1",
            "mode": self.mode,
            "device": self.device,
            "seed": self.seed,
            "effective_batch": self.effective_batch,
            "physical_batch": self.physical_batch,
            "max_updates": self.max_updates,
            "train_group_limit": self.train_group_limit,
            "initialization_digest": self.initialization_digest,
            "warmup_forward_passes": self.warmup_forward_passes,
            "conditions": [condition.as_dict() for condition in self.conditions],
            "budget_formula": self.budget_formula,
        }


class DeviceRuntime:
    """Explicit CPU/CUDA runtime; CPU GPU metrics remain blank."""

    def __init__(self, name: str) -> None:
        if name not in DEVICES:
            raise CalibrationError("device", "must be cpu or cuda")
        self.name = name
        self.simulated = False
        self.index: int | None = None
        if name == "cuda":
            if not torch.cuda.is_available():
                raise CalibrationError("device", "CUDA requested but no CUDA device is available; refusing CPU fallback")
            self.index = torch.cuda.current_device()
        self.torch_device = torch.device(name)

    def synchronize(self) -> None:
        if self.name == "cuda":
            torch.cuda.synchronize(self.index)

    def reset_peak_memory_stats(self) -> None:
        if self.name == "cuda":
            torch.cuda.reset_peak_memory_stats(self.index)

    def memory_stats(self) -> dict[str, Any]:
        if self.name != "cuda":
            return {
                "gpu_allocated_bytes": None,
                "gpu_reserved_bytes": None,
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "cpu_tracemalloc_peak_bytes": None,
                "gpu_metrics_measured": False,
                "simulated": self.simulated,
            }
        return {
            "gpu_allocated_bytes": int(torch.cuda.memory_allocated(self.index)),
            "gpu_reserved_bytes": int(torch.cuda.memory_reserved(self.index)),
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.index)),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(self.index)),
            "cpu_tracemalloc_peak_bytes": None,
            "gpu_metrics_measured": True,
            "simulated": self.simulated,
        }

    def describe(self) -> dict[str, Any]:
        if self.name == "cuda":
            properties = torch.cuda.get_device_properties(self.index)
            return {
                "name": "cuda",
                "index": self.index,
                "device_name": properties.name,
                "total_memory_bytes": int(properties.total_memory),
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "simulated": self.simulated,
            }
        return {
            "name": "cpu",
            "index": None,
            "device_name": "cpu",
            "total_memory_bytes": None,
            "cuda_version": torch.version.cuda,
            "cudnn_version": None,
            "simulated": self.simulated,
        }


def state_digest(model: Any) -> str:
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def initial_model_digest(seed: int = SEED) -> str:
    return state_digest(make_model(seed=seed))


def budget_segment_cost(
    condition: str,
    rates: Mapping[str, Mapping[str, float]],
    *,
    updates: int = SEGMENT_UPDATES,
    validation_events: int = SEGMENT_VALIDATIONS,
    save_events: int = SEGMENT_SAVES,
) -> float:
    """Cost of one complete 1500-step segment for one condition.

    Validation and saves are included here exactly once. They may be itemized
    by callers but must not be added again as separate overhead terms.
    """

    try:
        values = rates[condition]
        return (
            float(updates) * float(values["t_update"])
            + float(validation_events) * float(values["t_validation"])
            + float(save_events) * float(values["t_save"])
        )
    except KeyError as error:
        raise CalibrationError(
            "budget_rate",
            f"missing or unmeasured time rate for {condition}: {error}",
        ) from error


def budget_total(
    rates: Mapping[str, Mapping[str, float]],
    *,
    include_additions: bool = False,
    extension_mechanisms: Sequence[str] = (),
    calibration: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Sum actual executed segments, condition by condition.

    Training starts use four SYN-01/SYN-03 segments; optional additions use the
    two SYN-02 segments; each extended pair contributes two incremental
    1500-step segments. Calibration terms are separate and are not part of the
    hand training examples when ``calibration`` is omitted.
    """

    segments: list[dict[str, Any]] = []
    start_names = list(START_CONDITIONS)
    for condition in start_names:
        segments.append(
            {
                "condition": condition,
                "kind": "start",
                "segment": 1,
                "cost": budget_segment_cost(condition, rates),
            }
        )
    if include_additions:
        for condition in ADDITION_CONDITIONS:
            segments.append(
                {
                    "condition": condition,
                    "kind": "addition",
                    "segment": 1,
                    "cost": budget_segment_cost(condition, rates),
                }
            )
    if len(set(extension_mechanisms)) != len(extension_mechanisms):
        raise CalibrationError("budget_extension", "each pair may extend only once")
    for mechanism in extension_mechanisms:
        if mechanism not in EXTENSION_PAIRS:
            raise CalibrationError("budget_extension", f"unknown mechanism {mechanism!r}")
        if mechanism == "SYN-02" and not include_additions:
            raise CalibrationError(
                "budget_extension",
                "SYN-02 extension cannot be included before its additions occur",
            )
        for condition in EXTENSION_PAIRS[mechanism]:
            segments.append(
                {
                    "condition": condition,
                    "kind": "extension",
                    "segment": 2,
                    "cost": budget_segment_cost(condition, rates),
                }
            )
    training_total = float(sum(item["cost"] for item in segments))
    calibration_terms: list[dict[str, Any]] = []
    calibration_total: float | None = None
    if calibration is not None:
        for condition in START_CONDITIONS:
            values = calibration[condition]
            cost = (
                50.0 * float(values["t_update"])
                + float(values["t_warmup"])
                + float(values["t_validation_proxy"])
                + float(values["t_calibration_save"])
            )
            calibration_terms.append({"condition": condition, "cost": cost})
        calibration_total = float(sum(item["cost"] for item in calibration_terms))
    return {
        "segments": segments,
        "segment_count": len(segments),
        "training_total": training_total,
        "calibration_terms": calibration_terms,
        "calibration_total": calibration_total,
        "total": training_total + (calibration_total or 0.0),
    }


def budget_formula() -> dict[str, Any]:
    """V2 training/calibration budget with no double-counted validation/save."""

    unit_rates = {
        condition: {"t_update": 1.0, "t_validation": 1.0, "t_save": 1.0}
        for condition in ALL_BUDGET_CONDITIONS
    }
    four_starts = budget_total(unit_rates)
    six_with_additions = budget_total(unit_rates, include_additions=True)
    six_plus_one_pair = budget_total(
        unit_rates,
        include_additions=True,
        extension_mechanisms=("SYN-01",),
    )
    calibration_rates = {
        condition: {
            "t_update": 1.0,
            "t_warmup": 1.0,
            "t_validation_proxy": 1.0,
            "t_calibration_save": 1.0,
        }
        for condition in START_CONDITIONS
    }
    calibration_hand = budget_total(
        unit_rates,
        include_additions=True,
        calibration=calibration_rates,
    )
    return {
        "schema": "c4b-budget-formula-v2",
        "protocol": {
            "segment_updates": SEGMENT_UPDATES,
            "segment_validations": SEGMENT_VALIDATIONS,
            "segment_saves": SEGMENT_SAVES,
            "extended_updates": EXTENDED_UPDATES,
            "extension_rule": (
                "If either paired window's last-300-step dev MSE relative decrease "
                "exceeds 5% (denominator floor 1e-12), extend both windows from "
                "1500 to 3000 updates. This is a frozen rule only; no pilot decision "
                "is implemented here."
            ),
        },
        "segment_formula": (
            "segment_cost(condition) = 1500*t_update + 10*t_validation + 10*t_save; "
            "the validation and save terms are itemized in the segment and are never "
            "added a second time."
        ),
        "itemized_segment_example": {
            "condition": "SYN-01_T2",
            "updates": 1500,
            "validations": 10,
            "saves": 10,
            "virtual_unit_rates": {"t_update": 1, "t_validation": 1, "t_save": 1},
            "virtual_unit_terms": {"updates": 1500, "validations": 10, "saves": 10},
            "virtual_unit_total": 1520,
            "note": (
                "The three itemized terms are the entire segment; validation and save "
                "must not be added a second time."
            ),
        },
        "condition_rates": {
            condition: {
                "t_update_seconds": None,
                "t_validation_seconds": None,
                "t_save_seconds": None,
            }
            for condition in ALL_BUDGET_CONDITIONS
        },
        "calibration": {
            "conditions": list(START_CONDITIONS),
            "updates_per_condition": 50,
            "warmup": "one-time per condition, no optimizer update; counted once",
            "validation_proxy": (
                "one train batch per condition, physical-batch chunked; this is a "
                "calibration proxy, not a full dev validation"
            ),
            "save": "one calibration state per condition; counted once",
            "total_formula": (
                "sum_calibration(50*t_update + t_warmup + t_validation_proxy + "
                "t_calibration_save)"
            ),
            "note": "SYN-02 is not part of this 50-step calibration and remains unmeasured.",
        },
        "scenarios": {
            "four_start_segments": {
                "conditions": list(START_CONDITIONS),
                "segments": 4,
                "formula": "sum(segment_cost(c) for four start conditions)",
                "virtual_unit_total": four_starts["training_total"],
            },
            "six_start_and_addition_segments": {
                "conditions": list(START_CONDITIONS + ADDITION_CONDITIONS),
                "segments": 6,
                "formula": "four_start_segments + two SYN-02 additions",
                "virtual_unit_total": six_with_additions["training_total"],
            },
            "six_plus_one_extension_pair": {
                "conditions": list(START_CONDITIONS + ADDITION_CONDITIONS),
                "segments": 8,
                "formula": (
                    "six_start_and_addition_segments + 2 incremental segments for one "
                    "SYN-01/SYN-03/SYN-02 extended mechanism pair"
                ),
                "virtual_unit_total": six_plus_one_pair["training_total"],
            },
        },
        "hand_worked_examples": {
            "unit_rates": {"t_update": 1, "t_validation": 1, "t_save": 1},
            "four_start_segments": four_starts["training_total"],
            "six_segments": six_with_additions["training_total"],
            "six_segments_plus_one_extension_pair": six_plus_one_pair["training_total"],
            "calibration_included_once_example": calibration_hand["total"],
            "note": (
                "These are virtual units, not GPU prices or measured GPU times. "
                "Calibration terms are omitted from the 6080/9120/12160 training examples."
            ),
        },
        "measured": {
            "gpu_t_update_seconds": None,
            "gpu_t_validation_seconds": None,
            "gpu_t_save_seconds": None,
            "gpu_memory": None,
            "per_condition": {
                condition: None for condition in ALL_BUDGET_CONDITIONS
            },
        },
        "notes": [
            "The frozen extension rule uses a 5% relative decrease in either window's "
            "last-300-step dev MSE with a 1e-12 denominator floor.",
            "Validation and save costs are included once inside each 1500-step segment.",
            "The 50-step calibration, warmup and calibration proxy/save are listed "
            "separately and are not repeated in the 1500-step segment totals.",
            "SYN-02 condition times are unmeasured and remain null.",
            "A single-train-batch validation proxy is not a full dev validation.",
            "No rental price, hardware price or CPU time is substituted for GPU time.",
            "No GPU measurement, 50-step calibration or 1500/3000-step pilot was run by C4b-1 v2.",
        ],
    }


def _stable_seed(*parts: Any) -> int:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _sample_from(sample: Any) -> CalibrationSample:
    frames = np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64).copy()
    hashes = sample.pixel_hashes()
    return CalibrationSample(
        mechanism=sample.mechanism,
        dataset=sample.dataset,
        split=sample.split,
        group_id=sample.group_id,
        sample_id=sample.sample_id,
        source_id=sample.source_id,
        member_index=int(getattr(sample, "member_index", 0)),
        origin=int(sample.origin),
        target_ids=tuple(sample.target_ids),
        source_sha256=hashes.source_sha256,
        target_sha256=hashes.target_sha256,
        frames=frames,
    )


def calibration_samples(train_group_limit: int = DEFAULT_TRAIN_GROUP_LIMIT) -> dict[str, CalibrationSample]:
    if type(train_group_limit) is not int or train_group_limit < 1:
        raise CalibrationError("train_group_limit", "must be a positive integer")
    result: dict[str, CalibrationSample] = {}
    for group in synthetic.iter_groups("SYN-01", "train", limit=train_group_limit):
        for member in group.members:
            sample = _sample_from(member)
            result[sample.sample_id] = sample
    for group in occlusion.iter_groups("train", limit=train_group_limit):
        for member in group.members:
            sample = _sample_from(member)
            result[sample.sample_id] = sample
    if any(mechanism not in {sample.mechanism for sample in result.values()} for mechanism in MECHANISMS):
        raise CalibrationError("samples", "both SYN-01 and SYN-03 train samples are required")
    return result


def _source_sha256(frames: np.ndarray) -> str:
    return sha256_float32(np.ascontiguousarray(frames, dtype=np.float32).reshape(-1))


def _target_sha256(frames: np.ndarray) -> str:
    return sha256_float32(
        np.ascontiguousarray(frames[10:20], dtype=np.float32).reshape(-1)
    )


def _target_digest(sample_ids: Sequence[str], samples: Mapping[str, CalibrationSample]) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        sample = samples.get(sample_id)
        if sample is None:
            raise CalibrationError("sample_id", f"unknown sample {sample_id!r}")
        digest.update(sample_id.encode("utf-8"))
        digest.update(_target_sha256(sample.frames).encode("ascii"))
    return digest.hexdigest()


def _batch_schedule(
    mechanism: str,
    samples: Sequence[CalibrationSample],
    *,
    effective_batch: int,
    max_updates: int,
    seed: int,
) -> tuple[tuple[BatchPlan, ...], tuple[str, ...]]:
    if not samples:
        raise CalibrationError("samples", f"no train samples for {mechanism}")
    rng = random.Random(_stable_seed(seed, mechanism, "batch_schedule"))
    stream: list[str] = []
    batches: list[BatchPlan] = []
    by_id = {sample.sample_id: sample for sample in samples}
    for update in range(1, max_updates + 1):
        while len(stream) < effective_batch:
            epoch = [sample.sample_id for sample in samples]
            rng.shuffle(epoch)
            stream.extend(epoch)
        ids = tuple(stream[:effective_batch])
        del stream[:effective_batch]
        batches.append(
            BatchPlan(
                batch_id=f"{mechanism}-u{update:03d}",
                update=update,
                sample_ids=ids,
                target_digest=_target_digest(ids, by_id),
            )
        )
    order = tuple(sample_id for batch in batches for sample_id in batch.sample_ids)
    return tuple(batches), order


def _validate_mode_device(mode: str, device: str, max_updates: int) -> None:
    if mode not in MODES:
        raise CalibrationError("mode", f"must be one of {', '.join(MODES)}")
    if device not in DEVICES:
        raise CalibrationError("device", "must be cpu or cuda")
    if type(max_updates) is not int or max_updates < 1 or max_updates > MAX_CALIBRATION_UPDATES:
        raise CalibrationError("max_updates", f"must be between 1 and {MAX_CALIBRATION_UPDATES}")
    if mode == "cpu-smoke":
        if device != "cpu":
            raise CalibrationError("device", "cpu-smoke requires explicit --device cpu")
        if max_updates != 1:
            raise CalibrationError("max_updates", "cpu-smoke is limited to exactly one update per condition")
    if mode == "gpu-calibrate":
        if device != "cuda":
            raise CalibrationError("device", "gpu-calibrate requires explicit --device cuda")
    if mode == "dry-run" and max_updates > MAX_CALIBRATION_UPDATES:
        raise CalibrationError("max_updates", "dry-run plan exceeds the 50-update calibration cap")


def build_plan(
    *,
    mode: str = "dry-run",
    device: str = "cpu",
    seed: int = SEED,
    max_updates: int = MAX_CALIBRATION_UPDATES,
    effective_batch: int = EFFECTIVE_BATCH,
    physical_batch: int = EFFECTIVE_BATCH,
    train_group_limit: int = DEFAULT_TRAIN_GROUP_LIMIT,
    output_root: str | Path,
    warmup_forward_passes: int = 0,
) -> tuple[CalibrationPlan, dict[str, CalibrationSample]]:
    _validate_mode_device(mode, device, max_updates)
    if type(seed) is not int:
        raise CalibrationError("seed", "must be an integer")
    if effective_batch != EFFECTIVE_BATCH:
        raise CalibrationError("effective_batch", "C4b calibration fixes effective batch at 8")
    if type(physical_batch) is not int or not 1 <= physical_batch <= effective_batch:
        raise CalibrationError("physical_batch", "must be between 1 and the effective batch")
    if type(warmup_forward_passes) is not int or warmup_forward_passes < 0:
        raise CalibrationError("warmup_forward_passes", "must be a non-negative integer")
    if type(train_group_limit) is not int or train_group_limit < effective_batch:
        raise CalibrationError(
            "train_group_limit",
            "must provide at least one epoch worth of SYN-01 groups (effective batch 8); "
            "the small calibration fixture therefore uses at least eight train groups",
        )
    samples = calibration_samples(train_group_limit)
    digest = initial_model_digest(seed)
    root = Path(output_root)
    grouped: dict[str, list[CalibrationSample]] = {mechanism: [] for mechanism in MECHANISMS}
    for sample in samples.values():
        grouped[sample.mechanism].append(sample)
    for mechanism in grouped:
        grouped[mechanism].sort(key=lambda sample: sample.sample_id)
    schedules: dict[str, tuple[tuple[BatchPlan, ...], tuple[str, ...]]] = {}
    for mechanism in MECHANISMS:
        schedules[mechanism] = _batch_schedule(
            mechanism,
            grouped[mechanism],
            effective_batch=effective_batch,
            max_updates=max_updates,
            seed=seed,
        )
    conditions: list[ConditionPlan] = []
    for mechanism in MECHANISMS:
        batches, order = schedules[mechanism]
        for context in CONTEXT_LENGTHS:
            name = f"{mechanism}_T{context}"
            conditions.append(
                ConditionPlan(
                    name=name,
                    mechanism=mechanism,
                    context_length=context,
                    seed=seed,
                    effective_batch=effective_batch,
                    physical_batch=physical_batch,
                    max_updates=max_updates,
                    train_group_limit=train_group_limit,
                    initialization_digest=digest,
                    sample_order=order,
                    batches=batches,
                    output_dir=str(root / name),
                    sample_metadata=tuple(sample.metadata() for sample in grouped[mechanism]),
                )
            )
    plan = CalibrationPlan(
        mode=mode,
        device=device,
        seed=seed,
        effective_batch=effective_batch,
        physical_batch=physical_batch,
        max_updates=max_updates,
        train_group_limit=train_group_limit,
        initialization_digest=digest,
        conditions=tuple(conditions),
        warmup_forward_passes=warmup_forward_passes,
        budget_formula=budget_formula(),
    )
    validate_paired_plan(plan)
    return plan, samples


def validate_paired_plan(plan: CalibrationPlan) -> None:
    """Structural and paired-plan validation; execution also verifies sources."""

    if plan.mode not in MODES:
        raise CalibrationError("mode", "unknown calibration mode")
    if plan.device not in DEVICES:
        raise CalibrationError("device", "must be cpu or cuda")
    if type(plan.seed) is not int or plan.seed != SEED:
        raise CalibrationError("seed", f"calibration seed must be {SEED}")
    if plan.effective_batch != EFFECTIVE_BATCH:
        raise CalibrationError("effective_batch", "calibration effective batch must be 8")
    if type(plan.physical_batch) is not int or not 1 <= plan.physical_batch <= plan.effective_batch:
        raise CalibrationError("physical_batch", "must be between 1 and the effective batch")
    if type(plan.max_updates) is not int or not 1 <= plan.max_updates <= MAX_CALIBRATION_UPDATES:
        raise CalibrationError("max_updates", "must be between 1 and 50")
    if plan.mode == "cpu-smoke" and plan.max_updates != 1:
        raise CalibrationError("max_updates", "cpu-smoke is limited to exactly one update per condition")
    if plan.mode == "gpu-calibrate" and plan.device != "cuda":
        raise CalibrationError("device", "gpu-calibrate requires cuda")
    if plan.mode == "cpu-smoke" and plan.device != "cpu":
        raise CalibrationError("device", "cpu-smoke requires cpu")
    if plan.mode == "dry-run" and plan.max_updates > MAX_CALIBRATION_UPDATES:
        raise CalibrationError("max_updates", "dry-run plan exceeds the 50-update calibration cap")
    if type(plan.train_group_limit) is not int or plan.train_group_limit < plan.effective_batch:
        raise CalibrationError("train_group_limit", "must provide at least one epoch")
    if type(plan.warmup_forward_passes) is not int or plan.warmup_forward_passes < 0:
        raise CalibrationError("warmup_forward_passes", "must be a non-negative integer")
    if not isinstance(plan.initialization_digest, str) or len(plan.initialization_digest) != 64:
        raise CalibrationError("initialization_digest", "must be a 64-character digest")

    if len(plan.conditions) != 4:
        raise CalibrationError("conditions", "expected exactly four SYN-01/SYN-03 T2/T10 conditions")
    expected_names = {f"{mechanism}_T{context}" for mechanism in MECHANISMS for context in CONTEXT_LENGTHS}
    names = [condition.name for condition in plan.conditions]
    if len(names) != len(set(names)):
        raise CalibrationError("conditions", "condition names must be unique")
    if set(names) != expected_names:
        raise CalibrationError("conditions", f"condition names must be exactly {sorted(expected_names)}")
    by_key: dict[tuple[str, int], ConditionPlan] = {}
    for condition in plan.conditions:
        expected_name = f"{condition.mechanism}_T{condition.context_length}"
        if condition.name != expected_name:
            raise CalibrationError(
                "condition_name",
                f"condition {condition.name!r} does not match its mechanism/window identity {expected_name!r}",
            )
        if condition.mechanism not in MECHANISMS or condition.context_length not in CONTEXT_LENGTHS:
            raise CalibrationError("conditions", f"unsupported condition identity {condition.name!r}")
        key = (condition.mechanism, condition.context_length)
        if key in by_key:
            raise CalibrationError("conditions", f"duplicate condition identity {key}")
        by_key[key] = condition
        for field, plan_value in (
            ("seed", plan.seed),
            ("effective_batch", plan.effective_batch),
            ("physical_batch", plan.physical_batch),
            ("max_updates", plan.max_updates),
            ("train_group_limit", plan.train_group_limit),
            ("initialization_digest", plan.initialization_digest),
        ):
            if getattr(condition, field) != plan_value:
                raise CalibrationError(
                    "plan_condition",
                    f"{condition.name} {field} differs from the top-level plan",
                )
        if not condition.sample_metadata:
            raise CalibrationError("sample_metadata", f"{condition.name} has no sample metadata")
        if len(condition.batches) != condition.max_updates:
            raise CalibrationError(
                "budget",
                f"{condition.name} has {len(condition.batches)} batches for {condition.max_updates} updates",
            )
        metadata_ids = {item["sample_id"] for item in condition.sample_metadata}
        if len(metadata_ids) != len(condition.sample_metadata):
            raise CalibrationError("sample_metadata", f"{condition.name} has duplicate sample ids")
        flattened: list[str] = []
        batch_ids: set[str] = set()
        for index, batch in enumerate(condition.batches, start=1):
            if batch.update != index:
                raise CalibrationError("batch_order", f"{condition.name} batch update index is not sequential")
            if batch.batch_id in batch_ids:
                raise CalibrationError("batch_id", f"{condition.name} has duplicate batch id {batch.batch_id!r}")
            batch_ids.add(batch.batch_id)
            if not batch.sample_ids:
                raise CalibrationError("batch", f"{condition.name} batch {index} is empty")
            if len(batch.sample_ids) != condition.effective_batch:
                raise CalibrationError("accumulation", f"{condition.name} batch {index} does not contain 8 samples")
            if len(set(batch.sample_ids)) != len(batch.sample_ids):
                raise CalibrationError("batch", f"{condition.name} batch {index} repeats a sample")
            missing = set(batch.sample_ids) - metadata_ids
            if missing:
                raise CalibrationError("batch", f"{condition.name} batch {index} has unknown samples")
            flattened.extend(batch.sample_ids)
        if tuple(flattened) != condition.sample_order:
            raise CalibrationError("sample_order", f"{condition.name} sample_order does not match actual batches")
        if not isinstance(condition.batches[0].target_digest, str):
            raise CalibrationError("target_digest", "target digest must be a string")
    for mechanism in MECHANISMS:
        short = by_key.get((mechanism, 2))
        long = by_key.get((mechanism, 10))
        if short is None or long is None:
            raise CalibrationError("conditions", f"missing paired window for {mechanism}")
        for field in (
            "seed", "effective_batch", "physical_batch", "max_updates", "train_group_limit",
            "initialization_digest", "sample_order", "sample_metadata",
        ):
            if getattr(short, field) != getattr(long, field):
                raise CalibrationError(
                    "paired_plan",
                    f"{mechanism} T2/T10 differ in {field}; sample order, origin, target and budget must match",
                )
        if [batch.sample_ids for batch in short.batches] != [batch.sample_ids for batch in long.batches]:
            raise CalibrationError("paired_plan", f"{mechanism} T2/T10 batch sample order differs")
        if [batch.target_digest for batch in short.batches] != [batch.target_digest for batch in long.batches]:
            raise CalibrationError("paired_plan", f"{mechanism} T2/T10 batch target digest differs")
        if [batch.update for batch in short.batches] != [batch.update for batch in long.batches]:
            raise CalibrationError("paired_plan", f"{mechanism} T2/T10 batch index sequence differs")


def validate_calibration_plan(
    plan: CalibrationPlan,
    samples: Mapping[str, CalibrationSample],
    *,
    device_name: str,
) -> None:
    """Execution-entry preflight against the plan and frozen generators.

    This is intentionally called by run_calibration itself, not only by the
    planner. It regenerates the trustworthy B1/B2 train samples and verifies
    complete pixels, windows, identities, canonical little-endian float32
    source/target hashes and batch target digests. No optimizer step is allowed
    before this succeeds.
    """

    validate_paired_plan(plan)
    if plan.mode not in ("cpu-smoke", "gpu-calibrate"):
        raise CalibrationError("mode", "run_calibration requires cpu-smoke or gpu-calibrate")
    if plan.mode == "cpu-smoke" and device_name != "cpu":
        raise CalibrationError("device", "cpu-smoke requires the cpu device")
    if plan.mode == "gpu-calibrate" and device_name != "cuda":
        raise CalibrationError("device", "gpu-calibrate requires the cuda device")
    if plan.device != device_name:
        raise CalibrationError("device", "plan device and runtime device must match")

    expected = calibration_samples(plan.train_group_limit)
    if set(samples) != set(expected):
        missing = sorted(set(expected) - set(samples))
        extra = sorted(set(samples) - set(expected))
        raise CalibrationError(
            "samples",
            f"sample registry differs from the frozen generator; missing={missing}, extra={extra}",
        )
    by_mechanism: dict[str, list[CalibrationSample]] = {mechanism: [] for mechanism in MECHANISMS}
    for sample_id in sorted(expected):
        expected_sample = expected[sample_id]
        sample = samples.get(sample_id)
        if sample is None:
            raise CalibrationError("samples", f"missing generated sample {sample_id!r}")
        for field in (
            "mechanism", "dataset", "split", "group_id", "sample_id", "source_id",
            "member_index", "origin", "target_ids",
        ):
            if getattr(sample, field) != getattr(expected_sample, field):
                raise CalibrationError(
                    "sample_identity",
                    f"{sample_id} {field} does not match the frozen generator",
                )
        if sample.split != "train" or sample.mechanism not in MECHANISMS:
            raise CalibrationError("sample_identity", f"{sample_id} is not a supported train sample")
        if sample.origin != 9 or sample.target_ids != tuple(range(10, 20)):
            raise CalibrationError("target_ids", f"{sample_id} origin/target window is not 9/10..19")
        if not isinstance(sample.frames, np.ndarray):
            raise CalibrationError("pixels", f"{sample_id} frames must be a NumPy array")
        if sample.frames.dtype != np.float32:
            raise CalibrationError("pixels", f"{sample_id} frames must be float32")
        if sample.frames.shape != (20, 1, 64, 64):
            raise CalibrationError("pixels", f"{sample_id} frames must have shape (20,1,64,64)")
        if not bool(np.isfinite(sample.frames).all()):
            raise CalibrationError("pixels", f"{sample_id} frames contain non-finite values")
        if float(sample.frames.min()) < 0.0 or float(sample.frames.max()) > 1.0:
            raise CalibrationError("pixels", f"{sample_id} frames are outside [0,1]")
        if not np.array_equal(sample.frames, expected_sample.frames):
            raise CalibrationError(
                "pixels",
                f"{sample_id} actual pixels differ from the frozen generator (including history/target)",
            )
        source_sha = _source_sha256(sample.frames)
        target_sha = _target_sha256(sample.frames)
        if source_sha != expected_sample.source_sha256 or source_sha != sample.source_sha256:
            raise CalibrationError("source_sha256", f"{sample_id} source pixels do not match source_sha256")
        if target_sha != expected_sample.target_sha256 or target_sha != sample.target_sha256:
            raise CalibrationError("target_sha256", f"{sample_id} target pixels do not match target_sha256")
        by_mechanism[sample.mechanism].append(sample)

    # Pairwise agreement alone cannot detect the same edit in both windows.
    frozen_batches = {
        mechanism: _batch_schedule(
            mechanism,
            sorted(members, key=lambda item: item.sample_id),
            effective_batch=EFFECTIVE_BATCH,
            max_updates=plan.max_updates,
            seed=SEED,
        )[0]
        for mechanism, members in by_mechanism.items()
    }
    for condition in plan.conditions:
        expected_ids = sorted(sample.sample_id for sample in by_mechanism[condition.mechanism])
        expected_metadata = tuple(expected[sample_id].metadata() for sample_id in expected_ids)
        if condition.sample_metadata != expected_metadata:
            raise CalibrationError(
                "sample_metadata",
                f"{condition.name} sample metadata does not match the frozen generator",
            )
        if condition.sample_order != tuple(
            sample_id for batch in condition.batches for sample_id in batch.sample_ids
        ):
            raise CalibrationError("sample_order", f"{condition.name} sample_order mismatches batches")
        for batch, frozen in zip(condition.batches, frozen_batches[condition.mechanism], strict=True):
            if batch.batch_id != frozen.batch_id or batch.sample_ids != frozen.sample_ids:
                raise CalibrationError(
                    "batch_schedule", f"{condition.name} update {batch.update} differs from the seeded schedule"
                )
        for batch in condition.batches:
            actual_digest = _target_digest(batch.sample_ids, samples)
            if batch.target_digest != actual_digest:
                raise CalibrationError(
                    "target_digest",
                    f"{condition.name} batch {batch.batch_id} target digest does not match actual target pixels",
                )


def _chunks(ids: Sequence[str], physical_batch: int) -> list[tuple[str, ...]]:
    return [tuple(ids[index:index + physical_batch]) for index in range(0, len(ids), physical_batch)]


def _batch_arrays(
    sample_ids: Sequence[str],
    samples: Mapping[str, CalibrationSample],
    context_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sample_ids:
        raise CalibrationError("batch", "empty batch is not allowed")
    histories = []
    targets = []
    for sample_id in sample_ids:
        sample = samples.get(sample_id)
        if sample is None:
            raise CalibrationError("sample_id", f"unknown sample {sample_id!r}")
        if len(sample.target_ids) != HORIZON or sample.target_ids != tuple(range(sample.origin + 1, sample.origin + 11)):
            raise CalibrationError("target_ids", f"target window mismatch for {sample_id!r}")
        frames = sample.frames
        if context_length == 2:
            history = frames[8:10]
        elif context_length == 10:
            history = frames[:10]
        else:
            raise CalibrationError("context_length", "must be 2 or 10")
        target = frames[10:20]
        histories.append(history)
        targets.append(target)
    x = torch.from_numpy(np.stack(histories).astype(np.float32, copy=False))
    y = torch.from_numpy(np.stack(targets).astype(np.float32, copy=False))
    if x.shape[0] != len(sample_ids) or x.shape[1] != context_length or x.shape[2:] != (1, 64, 64):
        raise CalibrationError("history", "window/history shape mismatch")
    if y.shape != (len(sample_ids), HORIZON, 1, 64, 64):
        raise CalibrationError("target", "target shape mismatch")
    return x, y


def _check_model_optimizer_finite(model: Any, optimizer: Any, *, stage: str = "post_step") -> None:
    for name, parameter in model.named_parameters():
        if not bool(torch.isfinite(parameter).all()):
            raise CalibrationError(
                "post_step_model",
                f"model parameter {name!r} is not finite after optimizer step",
                stage=stage,
            )
    for parameter_index, state in optimizer.state.items():
        for key, value in state.items():
            if torch.is_tensor(value):
                if value.is_floating_point() or value.is_complex():
                    if not bool(torch.isfinite(value).all()):
                        raise CalibrationError(
                            "post_step_optimizer",
                            f"optimizer state [{parameter_index}][{key!r}] is not finite",
                            stage=stage,
                        )
            elif isinstance(value, float) and not math.isfinite(value):
                raise CalibrationError(
                    "post_step_optimizer",
                    f"optimizer state [{parameter_index}][{key!r}] is not finite",
                    stage=stage,
                )


def accumulate_update(
    model: Any,
    optimizer: Any,
    chunks: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    effective_batch: int = EFFECTIVE_BATCH,
    step: bool = True,
) -> tuple[float, float]:
    """One optimizer update over sampled-count-weighted chunks."""

    if not chunks:
        raise CalibrationError("chunks", "empty accumulation is not allowed")
    total = sum(int(x.shape[0]) for x, _ in chunks)
    if total != effective_batch:
        raise CalibrationError(
            "accumulation",
            f"accumulated sample count {total} does not equal effective batch {effective_batch}",
        )
    for index, (x, y) in enumerate(chunks):
        if int(x.shape[0]) < 1:
            raise CalibrationError("chunks", f"chunk {index} is empty")
        if x.shape[0] != y.shape[0]:
            raise CalibrationError("accumulation", f"chunk {index} history/target sample counts differ")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for x, y in chunks:
        prediction = model(x)
        if not bool(torch.isfinite(prediction).all()):
            raise CalibrationError("nonfinite", "prediction contains non-finite values")
        if prediction.shape != y.shape:
            raise CalibrationError("target", "prediction shape does not match target")
        loss = F.mse_loss(prediction, y, reduction="mean")
        if not bool(torch.isfinite(loss)):
            raise CalibrationError("nonfinite", "loss is not finite")
        weighted = loss * (float(x.shape[0]) / float(effective_batch))
        weighted.backward()
        total_loss += float(weighted.detach().cpu())
    squared = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            raise CalibrationError("nonfinite", "a parameter gradient is not finite")
        squared += float(torch.sum(parameter.grad.detach().to(torch.float64) ** 2))
    gradient_norm = math.sqrt(squared)
    if not math.isfinite(total_loss) or not math.isfinite(gradient_norm):
        raise CalibrationError("nonfinite", "aggregate loss or gradient norm is not finite")
    if step:
        optimizer.step()
        _check_model_optimizer_finite(model, optimizer, stage="post_step")
    return total_loss, gradient_norm


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _optimizer_for(model: Any, plan: CalibrationPlan) -> Any:
    config = TrainConfig(
        seed=plan.seed,
        max_updates=MAX_CALIBRATION_UPDATES,
        eval_every=MAX_CALIBRATION_UPDATES,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        batch_size=plan.effective_batch,
        horizon=HORIZON,
        device="cpu",
        num_threads=1,
    )
    return make_optimizer(model, config)


def _save_state(
    path: Path,
    *,
    condition: ConditionPlan,
    plan: CalibrationPlan,
    device: DeviceRuntime,
    model: Any,
    optimizer: Any,
    updates_done: int,
    batch_id: str | None,
) -> None:
    _check_model_optimizer_finite(model, optimizer, stage="save")
    payload = {
        "schema": "c4b-calibration-state-v2",
        "calibration_only": True,
        "not_for_pilot": True,
        "mechanism": condition.mechanism,
        "context_length": condition.context_length,
        "seed": plan.seed,
        "updates_done": updates_done,
        "max_updates": condition.max_updates,
        "batch_id": batch_id,
        "device": device.name,
        "device_index": device.index,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "sample_order": list(condition.sample_order),
        "python_random_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state().clone(),
        "torch_cuda_rng_state": (
            [state.clone() for state in torch.cuda.get_rng_state_all()]
            if device.name == "cuda" else None
        ),
    }
    torch.save(payload, path)


def _cpu_peak_bytes() -> int | None:
    if tracemalloc.is_tracing():
        _, peak = tracemalloc.get_traced_memory()
        return int(peak)
    return None


def _warmup_proxy(
    plan: CalibrationPlan,
    condition: ConditionPlan,
    samples: Mapping[str, CalibrationSample],
    model: Any,
    device: DeviceRuntime,
    progress: dict[str, Any],
) -> dict[str, Any]:
    passes = plan.warmup_forward_passes
    definition = (
        "one warmup pass = one complete effective batch of 8 samples, processed "
        "in physical-batch chunks with no optimizer update"
    )
    if passes == 0:
        return {
            "definition": definition,
            "effective_batch_passes": 0,
            "forward_calls": 0,
            "samples": 0,
            "chunk_sizes": [],
            "seconds": 0.0,
            "optimizer_updates": 0,
        }
    first = condition.batches[0]
    chunks = _chunks(first.sample_ids, condition.physical_batch)
    was_training = model.training
    model.eval()
    progress["stage"] = "warmup"
    device.synchronize()
    start = time.perf_counter()
    forward_calls = 0
    samples_seen = 0
    try:
        for _ in range(passes):
            for ids in chunks:
                x, _ = _batch_arrays(ids, samples, condition.context_length)
                x = x.to(device.torch_device)
                with torch.no_grad():
                    prediction = model(x)
                if not bool(torch.isfinite(prediction).all()):
                    raise CalibrationError(
                        "warmup_nonfinite",
                        "warmup prediction is not finite",
                        stage="warmup",
                    )
                forward_calls += 1
                samples_seen += len(ids)
        device.synchronize()
        seconds = time.perf_counter() - start
    finally:
        model.train(was_training)
    if not math.isfinite(seconds):
        raise CalibrationError("nonfinite", "warmup timing is not finite", stage="warmup")
    return {
        "definition": definition,
        "effective_batch_passes": passes,
        "forward_calls": forward_calls,
        "samples": samples_seen,
        "chunk_sizes": [len(ids) for ids in chunks],
        "seconds": seconds,
        "optimizer_updates": 0,
    }


def _validation_proxy(
    condition: ConditionPlan,
    samples: Mapping[str, CalibrationSample],
    model: Any,
    device: DeviceRuntime,
    progress: dict[str, Any],
) -> dict[str, Any]:
    first = condition.batches[0]
    chunks = _chunks(first.sample_ids, condition.physical_batch)
    was_training = model.training
    model.eval()
    progress["stage"] = "validation"
    device.synchronize()
    start = time.perf_counter()
    weighted_loss = 0.0
    total_samples = 0
    forward_calls = 0
    forward_sizes: list[int] = []
    try:
        for ids in chunks:
            x, y = _batch_arrays(ids, samples, condition.context_length)
            x = x.to(device.torch_device)
            y = y.to(device.torch_device)
            with torch.no_grad():
                prediction = model(x)
            if not bool(torch.isfinite(prediction).all()):
                raise CalibrationError(
                    "validation",
                    "validation prediction is not finite",
                    stage="validation",
                )
            loss = F.mse_loss(prediction, y, reduction="mean")
            if not bool(torch.isfinite(loss)):
                raise CalibrationError(
                    "validation",
                    "validation loss is not finite",
                    stage="validation",
                )
            weighted_loss += float(loss.detach().cpu()) * len(ids)
            total_samples += len(ids)
            forward_calls += 1
            forward_sizes.append(len(ids))
        if total_samples != condition.effective_batch:
            raise CalibrationError(
                "validation",
                f"validation covered {total_samples} samples, expected {condition.effective_batch}",
                stage="validation",
            )
        validation_loss = weighted_loss / float(total_samples)
        if not math.isfinite(validation_loss):
            raise CalibrationError(
                "validation",
                "weighted validation loss is not finite",
                stage="validation",
            )
        device.synchronize()
        seconds = time.perf_counter() - start
    finally:
        model.train(was_training)
    if not math.isfinite(seconds):
        raise CalibrationError("nonfinite", "validation timing is not finite", stage="validation")
    return {
        "batch_id": first.batch_id,
        "loss": validation_loss,
        "samples": total_samples,
        "forward_calls": forward_calls,
        "forward_sizes": forward_sizes,
        "chunk_sizes": [len(ids) for ids in chunks],
        "seconds": seconds,
        "sampling": "one train batch, physical-chunked, sample-count weighted",
        "note": "fixed calibration-fixture validation proxy, not a dev validation or selection",
    }


def _run_condition(
    condition: ConditionPlan,
    plan: CalibrationPlan,
    samples: Mapping[str, CalibrationSample],
    device: DeviceRuntime,
    output_root: Path,
    *,
    progress: dict[str, Any] | None = None,
    model_factory: Callable[[int], Any] = make_model,
    optimizer_factory: Callable[[Any, CalibrationPlan], Any] = _optimizer_for,
    measure_validation: bool = True,
    measure_save: bool = True,
) -> dict[str, Any]:
    progress = {} if progress is None else progress
    progress.setdefault("attempted_updates", 0)
    progress["completed_updates"] = 0
    progress["stage"] = "setup"
    output_dir = output_root / condition.name
    tracemalloc_started = False
    if device.name == "cpu" and not tracemalloc.is_tracing():
        tracemalloc.start()
        tracemalloc_started = True
    try:
        if output_dir.exists():
            raise CalibrationError("output_dir", f"refusing to overwrite {output_dir}")
        output_dir.mkdir(parents=True)
        if len(condition.batches) != condition.max_updates:
            raise CalibrationError(
                "budget",
                f"condition has {len(condition.batches)} batches for {condition.max_updates} updates",
            )
        device.synchronize()
        device.reset_peak_memory_stats()
        total_start = time.perf_counter()
        model = model_factory(seed=condition.seed)
        if state_digest(model) != condition.initialization_digest:
            raise CalibrationError("initialization_digest", "fresh model digest differs from the paired plan")
        device.synchronize()
        move_start = time.perf_counter()
        model.to(device.torch_device)
        device.synchronize()
        model_to_device_seconds = time.perf_counter() - move_start
        optimizer = optimizer_factory(model, plan)
        initial_digest = state_digest(model)
        initial_id = id(model)
        optimizer_id = id(optimizer)
        warmup = _warmup_proxy(plan, condition, samples, model, device, progress)
        per_step: list[dict[str, Any]] = []
        updates_done = 0
        last_batch_id: str | None = None
        for expected_update, batch in enumerate(condition.batches, start=1):
            if batch.update != expected_update:
                raise CalibrationError("batch", "batch update index does not match planned order")
            if not batch.sample_ids:
                raise CalibrationError("batch", "empty batch")
            if len(batch.sample_ids) != condition.effective_batch:
                raise CalibrationError("accumulation", "batch sample count does not equal effective batch")
            chunk_ids = _chunks(batch.sample_ids, condition.physical_batch)
            progress["attempted_updates"] = expected_update
            progress["stage"] = "training"
            synchronize_seconds = 0.0

            def sync_point() -> None:
                nonlocal synchronize_seconds
                sync_start = time.perf_counter()
                device.synchronize()
                synchronize_seconds += time.perf_counter() - sync_start

            sync_point()
            prep_start = time.perf_counter()
            cpu_chunks = []
            for ids in chunk_ids:
                x, y = _batch_arrays(ids, samples, condition.context_length)
                cpu_chunks.append((x, y))
            sync_point()
            prep_end = time.perf_counter()
            sync_point()
            transfer_start = time.perf_counter()
            device_chunks = [
                (x.to(device.torch_device), y.to(device.torch_device))
                for x, y in cpu_chunks
            ]
            sync_point()
            transfer_end = time.perf_counter()
            update_start = time.perf_counter()
            loss, gradient_norm = accumulate_update(
                model,
                optimizer,
                device_chunks,
                effective_batch=condition.effective_batch,
            )
            sync_point()
            update_end = time.perf_counter()
            updates_done += 1
            progress["completed_updates"] = updates_done
            last_batch_id = batch.batch_id
            per_step.append(
                {
                    "update": updates_done,
                    "batch_id": batch.batch_id,
                    "sample_ids": list(batch.sample_ids),
                    "target_digest": batch.target_digest,
                    "chunks": [list(ids) for ids in chunk_ids],
                    "chunk_sizes": [len(ids) for ids in chunk_ids],
                    "loss": loss,
                    "gradient_norm": gradient_norm,
                    "data_prep_seconds": prep_end - prep_start,
                    "transfer_seconds": transfer_end - transfer_start,
                    "update_seconds": update_end - update_start,
                    "synchronize_seconds": synchronize_seconds,
                    "total_seconds": (prep_end - prep_start) + (transfer_end - transfer_start) + (update_end - update_start),
                    "cpu_tracemalloc_peak_bytes": _cpu_peak_bytes(),
                }
            )
        if updates_done != condition.max_updates:
            raise CalibrationError(
                "budget",
                f"completed {updates_done} updates, expected {condition.max_updates}",
            )
        device.synchronize()
        training_end = time.perf_counter()
        training_memory = device.memory_stats()
        if device.name == "cpu":
            training_memory["cpu_tracemalloc_peak_bytes"] = _cpu_peak_bytes()
        validation = None
        if measure_validation:
            validation = _validation_proxy(condition, samples, model, device, progress)
        save_result = None
        state_path = output_dir / "calibration_state.pt"
        if measure_save:
            progress["stage"] = "save"
            save_start = time.perf_counter()
            _save_state(
                state_path,
                condition=condition,
                plan=plan,
                device=device,
                model=model,
                optimizer=optimizer,
                updates_done=updates_done,
                batch_id=last_batch_id,
            )
            save_result = {
                "path": str(state_path),
                "seconds": time.perf_counter() - save_start,
                "calibration_only": True,
            }
        device.synchronize()
        whole_end = time.perf_counter()
        whole_memory = device.memory_stats()
        if device.name == "cpu":
            whole_memory["cpu_tracemalloc_peak_bytes"] = _cpu_peak_bytes()
        final_digest = state_digest(model)
        parameter_changed = initial_digest != final_digest
        result = {
            "name": condition.name,
            "mode": plan.mode,
            "mechanism": condition.mechanism,
            "context_length": condition.context_length,
            "seed": condition.seed,
            "effective_batch": condition.effective_batch,
            "physical_batch": condition.physical_batch,
            "max_updates": condition.max_updates,
            "updates_done": updates_done,
            "attempted_updates": updates_done,
            "expected_updates": condition.max_updates,
            "budget_reached": updates_done == condition.max_updates,
            "device": device.describe(),
            "simulated_device": device.simulated,
            "initialization_digest": condition.initialization_digest,
            "initial_digest": initial_digest,
            "final_digest": final_digest,
            "parameter_changed": parameter_changed,
            "model_object_id": initial_id,
            "optimizer_object_id": optimizer_id,
            "sample_order": list(condition.sample_order),
            "target_digests": [batch.target_digest for batch in condition.batches],
            "per_step": per_step,
            "warmup": warmup,
            "timing": {
                "training_seconds": training_end - total_start,
                "total_seconds": training_end - total_start,
                "whole_process_seconds": whole_end - total_start,
                "total_with_validation_save_seconds": whole_end - total_start,
                "warmup_seconds": warmup["seconds"],
                "first_step_seconds": per_step[0]["total_seconds"] if per_step else None,
                "stable_step_seconds": (
                    float(np.median([row["total_seconds"] for row in per_step[1:]]))
                    if len(per_step) > 1 else None
                ),
                "model_to_device_seconds": model_to_device_seconds,
                "synchronization": "explicit synchronize before/after prep, transfer, update and enabled validation/save peak reads",
            },
            "training_memory": training_memory,
            "memory": whole_memory,
            "validation_proxy": validation,
            "save": save_result,
            "calibration_only": True,
            "not_for_pilot": True,
        }
        progress["stage"] = "finished"
        _write_json(output_dir / "condition_result.json", result)
        return result
    finally:
        if tracemalloc_started and tracemalloc.is_tracing():
            tracemalloc.stop()


def run_calibration(
    plan: CalibrationPlan,
    samples: Mapping[str, CalibrationSample],
    *,
    device: DeviceRuntime,
    output_root: str | Path,
    model_factory: Callable[[int], Any] = make_model,
    optimizer_factory: Callable[[Any, CalibrationPlan], Any] = _optimizer_for,
    measure_validation: bool = True,
    measure_save: bool = True,
) -> dict[str, Any]:
    root = Path(output_root)
    if root.exists():
        raise CalibrationError("output_root", f"refusing to overwrite {root}")
    root.mkdir(parents=True)
    planned_updates = int(
        sum(getattr(condition, "max_updates", 0) for condition in plan.conditions)
    )
    base_config = {
        "mode": plan.mode,
        "device": plan.device,
        "seed": plan.seed,
        "effective_batch": plan.effective_batch,
        "physical_batch": plan.physical_batch,
        "max_updates": plan.max_updates,
        "warmup_forward_passes": plan.warmup_forward_passes,
        "train_group_limit": plan.train_group_limit,
    }
    try:
        validate_calibration_plan(plan, samples, device_name=device.name)
    except Exception as error:  # noqa: BLE001 - mandatory preflight record
        failure = {
            "schema": "c4b-calibration-preflight-failure-v2",
            "record_type": "synthetic_fixture",
            "stage": "preflight",
            "condition": None,
            "mechanism": None,
            "context_length": None,
            "config": base_config,
            "attempted_updates": 0,
            "completed_updates": 0,
            "expected_updates": planned_updates,
            "planned_updates": planned_updates,
            "error_type": type(error).__name__,
            "field": getattr(error, "field", ""),
            "problem": getattr(error, "problem", ""),
            "reason": str(error)[:1000],
            "recommendation": (
                "No optimizer update was performed. Fix the plan/source identity before "
                "rerunning; preserve this preflight failure and do not overwrite output."
            ),
            "calibration_only": True,
            "not_for_pilot": True,
        }
        _write_json(root / "preflight_failure.json", failure)
        summary = {
            "schema": "c4b-calibration-run-v2",
            "record_type": "synthetic_fixture",
            "stage": "C4b-1-v2",
            "mode": plan.mode,
            "device": device.describe(),
            "failed": True,
            "preflight_failed": True,
            "failure": failure,
            "completed_conditions": [],
            "calibration_only": True,
            "not_for_pilot": True,
        }
        _write_json(root / "calibration_run.json", summary)
        return summary

    results: list[dict[str, Any]] = []
    for condition in plan.conditions:
        progress: dict[str, Any] = {
            "attempted_updates": 0,
            "completed_updates": 0,
            "stage": "setup",
        }
        try:
            results.append(
                _run_condition(
                    condition,
                    plan,
                    samples,
                    device,
                    root,
                    progress=progress,
                    model_factory=model_factory,
                    optimizer_factory=optimizer_factory,
                    measure_validation=measure_validation,
                    measure_save=measure_save,
                )
            )
        except Exception as error:  # noqa: BLE001 - explicit failure record
            failure = {
                "schema": "c4b-calibration-failure-v2",
                "record_type": "synthetic_fixture",
                "stage": str(progress.get("stage") or getattr(error, "stage", "")),
                "condition": condition.name,
                "mechanism": condition.mechanism,
                "context_length": condition.context_length,
                "config": {
                    "mode": plan.mode,
                    "device": device.name,
                    "seed": plan.seed,
                    "effective_batch": plan.effective_batch,
                    "physical_batch": plan.physical_batch,
                    "max_updates": condition.max_updates,
                    "warmup_forward_passes": plan.warmup_forward_passes,
                },
                "attempted_updates": int(progress.get("attempted_updates", 0)),
                "completed_updates": int(progress.get("completed_updates", 0)),
                "expected_updates": condition.max_updates,
                "error_type": type(error).__name__,
                "field": getattr(error, "field", ""),
                "problem": getattr(error, "problem", ""),
                "reason": str(error)[:1000],
                "recommendation": (
                    "Do not mark the failed condition as complete and do not continue to "
                    "the next condition. For OOM/nonfinite failure, preserve this record, "
                    "lower the physical batch for both paired T2/T10 windows after protocol "
                    "review, and rerun from clean initialization."
                ),
                "calibration_only": True,
                "not_for_pilot": True,
            }
            (root / condition.name).mkdir(parents=True, exist_ok=True)
            _write_json(root / condition.name / "failure.json", failure)
            summary = {
                "schema": "c4b-calibration-run-v2",
                "record_type": "synthetic_fixture",
                "stage": "C4b-1-v2",
                "mode": plan.mode,
                "device": device.describe(),
                "failed": True,
                "preflight_failed": False,
                "failure": failure,
                "completed_conditions": results,
                "attempted_updates": failure["attempted_updates"],
                "completed_updates": failure["completed_updates"],
                "calibration_only": True,
                "not_for_pilot": True,
            }
            _write_json(root / "calibration_run.json", summary)
            return summary
    summary = {
        "schema": "c4b-calibration-run-v2",
        "record_type": "synthetic_fixture",
        "stage": "C4b-1-v2",
        "mode": plan.mode,
        "device": device.describe(),
        "failed": False,
        "preflight_failed": False,
        "completed_conditions": results,
        "calibration_only": True,
        "not_for_pilot": True,
        "warmup_forward_passes": plan.warmup_forward_passes,
        "warmup_seconds": float(
            sum(
                float(row["warmup"]["seconds"] or 0.0)
                for row in results
            )
        ),
    }
    _write_json(root / "calibration_run.json", summary)
    return summary


def write_plan(plan: CalibrationPlan, output_root: str | Path) -> dict[str, Any]:
    root = Path(output_root)
    if root.exists():
        raise CalibrationError("output_root", f"refusing to overwrite {root}")
    root.mkdir(parents=True)
    payload = plan.as_dict()
    payload["dry_run_no_training"] = True
    _write_json(root / "calibration_plan.json", payload)
    return payload


__all__ = [
    "CONTEXT_LENGTHS",
    "DEVICES",
    "EFFECTIVE_BATCH",
    "HORIZON",
    "LEARNING_RATE",
    "MAX_CALIBRATION_UPDATES",
    "MECHANISMS",
    "MODES",
    "SEED",
    "WEIGHT_DECAY",
    "BatchPlan",
    "CalibrationError",
    "CalibrationPlan",
    "CalibrationSample",
    "ConditionPlan",
    "DeviceRuntime",
    "ALL_BUDGET_CONDITIONS",
    "ADDITION_CONDITIONS",
    "EXTENDED_UPDATES",
    "EXTENSION_PAIRS",
    "SEGMENT_SAVES",
    "SEGMENT_UPDATES",
    "SEGMENT_VALIDATIONS",
    "START_CONDITIONS",
    "accumulate_update",
    "budget_formula",
    "budget_segment_cost",
    "budget_total",
    "build_plan",
    "calibration_samples",
    "initial_model_digest",
    "run_calibration",
    "state_digest",
    "validate_calibration_plan",
    "validate_paired_plan",
    "write_plan",
]
