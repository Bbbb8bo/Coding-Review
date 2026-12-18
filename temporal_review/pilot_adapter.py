"""C4a CPU adapter: reviewed C2-v2 checkpoints -> C3 histories and metric rows.

This is an inference-only engineering adapter. It never trains, updates,
saves checkpoints, or loads a target into a predictor. The two models are
independent, the actual history tensor passed to each model is retained, and
that same history is passed to the C3 metric-row generation path.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from temporal_review import evaluation, perturbations, records
from temporal_review.synthetic import GENERATOR_VERSION, iter_groups
from temporal_review.trainer import TrainConfig, Trainer, make_model, make_optimizer


C4A_BASELINE_COMMIT = "81420ceeabac5539e3c60befb0d8cf069a515f6e"
C2_SOURCE_UPSTREAM_COMMIT = "292c0472d2d3f503aa933e7b07dd0773dcde9423"
EXPECTED_SEED = 2024
EXPECTED_UPDATES = 80
EXPECTED_EVAL_EVERY = 10
EXPECTED_SAMPLES_SEEN = 160
EXPECTED_BATCHES_CONSUMED = 80
EXPECTED_BATCH_SIZE = 2
EXPECTED_HORIZON = 10
EXPECTED_LATEST = {
    2: "checkpoints/overfit_T2/latest.pt",
    10: "checkpoints/overfit_T10/latest.pt",
}

SourceProvider = (
    Callable[[Mapping[str, Any]], np.ndarray]
    | Mapping[tuple[Any, ...], np.ndarray]
)


class PilotAdapterError(RuntimeError):
    """Field-localized checkpoint/adapter/input error."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


@dataclass(frozen=True)
class CheckpointRecord:
    """Verified reviewed-checkpoint provenance and configuration."""

    context: int
    manifest_path: Path
    manifest_sha256: str
    relative_path: str
    path: Path
    size_bytes: int
    sha256: str
    checkpoint_type: str
    updates_done: int
    best_update: int
    samples_seen: int
    best_metric: float | None
    seed: int
    source_info: dict[str, Any]
    data_identity_fingerprint: str
    config: dict[str, Any]
    model_architecture: dict[str, Any]
    environment: dict[str, Any]
    created_utc: str


@dataclass(frozen=True)
class PredictionBatch:
    """Exact input histories and model predictions for one batch."""

    context: int
    history: np.ndarray
    prediction: np.ndarray
    input_unchanged: bool


@dataclass(frozen=True)
class C3RowBuild:
    """C3 rows generated from the actual model-input histories."""

    main_rows: tuple[dict[str, Any], ...]
    extended_rows: tuple[dict[str, Any], ...]
    batch_checks: tuple[dict[str, Any], ...]
    source_checks: tuple[dict[str, Any], ...]
    plans: tuple[dict[str, Any], ...]


@dataclass
class PilotModels:
    """Two independently loaded reviewed models plus provenance."""

    short: Any
    long: Any
    checkpoints: tuple[CheckpointRecord, CheckpointRecord]

    def __post_init__(self) -> None:
        self.verify_binding()

    def verify_binding(self) -> None:
        if self.short is self.long:
            raise PilotAdapterError("models", "short and long models must be independent instances")
        if len(self.checkpoints) != 2:
            raise PilotAdapterError("checkpoints", "must contain exactly two checkpoint records")
        for model, context, record in (
            (self.short, 2, self.checkpoints[0]),
            (self.long, 10, self.checkpoints[1]),
        ):
            if record.context != context:
                raise PilotAdapterError(
                    "checkpoint_swap",
                    f"checkpoint record context {record.context} does not match model context {context}",
                )
            if getattr(model, "_c4a_context", None) != context:
                raise PilotAdapterError(
                    "checkpoint_swap",
                    f"model bound to context {getattr(model, '_c4a_context', None)} was placed at context {context}",
                )
            if getattr(model, "_c4a_checkpoint_sha256", None) != record.sha256:
                raise PilotAdapterError(
                    "checkpoint_swap",
                    "model bound checkpoint digest does not match its context record",
                )

    def model_for_context(self, context: int) -> Any:
        if context == 2:
            return self.short
        if context == 10:
            return self.long
        raise PilotAdapterError("context", "must be 2 or 10")

    def predict(self, context: int, history: Any) -> PredictionBatch:
        """Run one context's model with a history-only interface."""

        self.verify_binding()
        model = self.model_for_context(context)
        if not torch.is_tensor(history):
            raise PilotAdapterError("history", "predictor accepts only a torch.Tensor history")
        if history.dtype != torch.float32:
            raise PilotAdapterError("history", "must be float32")
        if history.ndim != 5:
            raise PilotAdapterError("history", "must have shape [B,T,1,64,64]")
        batch, steps, channels, height, width = history.shape
        if batch < 1:
            raise PilotAdapterError("history", "batch dimension must be positive")
        if steps != context:
            raise PilotAdapterError(
                "history",
                f"history length {steps} does not match requested context {context}",
            )
        if (channels, height, width) != (1, 64, 64):
            raise PilotAdapterError("history", "must have one 64x64 channel")
        if history.device.type != "cpu":
            raise PilotAdapterError("history", "C4a inference is CPU-only")
        if not bool(torch.isfinite(history).all()):
            raise PilotAdapterError("history", "must contain only finite values")
        if bool((history < 0).any()) or bool((history > 1).any()):
            raise PilotAdapterError("history", "must be in [0,1]")
        model.eval()
        snapshot = history.detach().clone()
        with torch.no_grad():
            prediction = model(history)
        if not bool(torch.equal(history, snapshot)):
            raise PilotAdapterError("history", "model inference modified its input tensor")
        if not torch.is_tensor(prediction):
            raise PilotAdapterError("prediction", "model did not return a tensor")
        if prediction.dtype != torch.float32 or prediction.shape != (batch, 10, 1, 64, 64):
            raise PilotAdapterError("prediction", "model output must be float32 [B,10,1,64,64]")
        if not bool(torch.isfinite(prediction).all()):
            raise PilotAdapterError("prediction", "model output contains non-finite values")
        if bool((prediction < 0).any()) or bool((prediction > 1).any()):
            raise PilotAdapterError("prediction", "model output must be in [0,1]")
        return PredictionBatch(
            context=context,
            history=history.detach().cpu().numpy().copy(),
            prediction=prediction.detach().cpu().numpy().copy(),
            input_unchanged=True,
        )

    def parameter_digests(self) -> dict[str, str]:
        return {
            "overfit_T2": _model_parameter_digest(self.short),
            "overfit_T10": _model_parameter_digest(self.long),
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    expected = (
        array.shape[0] if array.ndim else 0,
        array.shape[1] if array.ndim > 1 else 0,
        array.shape[2] if array.ndim > 2 else 0,
        array.shape[3] if array.ndim > 3 else 0,
        array.shape[4] if array.ndim > 4 else 0,
    )
    digest = hashlib.sha256()
    digest.update(json.dumps(expected, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _model_parameter_digest(model: Any) -> str:
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def expected_training_samples() -> list[Any]:
    """The first two B1 SYN-01 general train groups used by C2."""

    groups = list(iter_groups("SYN-01", "train", limit=2))
    samples = [member for group in groups for member in group.members]
    if len(samples) != 2:
        raise PilotAdapterError("data_identity", "expected two SYN-01 train samples")
    return samples


def expected_data_identity(context: int) -> dict[str, Any]:
    if context not in (2, 10):
        raise PilotAdapterError("context", "must be 2 or 10")
    samples = expected_training_samples()
    ids = [sample.sample_id for sample in samples]
    return {
        "stage": "C2-v2",
        "dataset": "B1-SYN-01",
        "mechanism": "SYN-01",
        "split": "train",
        "sample_ids": ids,
        "sample_order": ids,
        "batch_schedule": [ids],
        "window": context,
        "expected_effective_batch": 2,
        "generator_version": GENERATOR_VERSION,
        "source_hashes": [sample.pixel_hashes().source_sha256 for sample in samples],
        "target_hashes": [sample.pixel_hashes().target_sha256 for sample in samples],
        "experiment": "short_budget_overfit",
        "scope": "c2_engineering_validation_not_a4",
    }


def expected_config() -> TrainConfig:
    return TrainConfig(
        seed=EXPECTED_SEED,
        max_updates=EXPECTED_UPDATES,
        eval_every=EXPECTED_EVAL_EVERY,
        learning_rate=0.001,
        weight_decay=0.01,
        batch_size=EXPECTED_BATCH_SIZE,
        horizon=EXPECTED_HORIZON,
        device="cpu",
        num_threads=1,
    )


def expected_source_info() -> dict[str, Any]:
    return {
        "upstream_commit": C2_SOURCE_UPSTREAM_COMMIT,
        "git_used": False,
    }


def _normalise_manifest_path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PilotAdapterError("manifest.path", "checkpoint path must be a non-empty string")
    normalised = value.replace("\\", "/").lstrip("./")
    if ".." in Path(normalised).parts:
        raise PilotAdapterError("manifest.path", "checkpoint path must not escape the root")
    return normalised


def _read_manifest(manifest_path: Path) -> tuple[dict[str, Any], str]:
    if not manifest_path.is_file():
        raise PilotAdapterError("manifest_path", f"manifest not found: {manifest_path}")
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PilotAdapterError("manifest", f"cannot read JSON manifest: {error}") from None
    if not isinstance(document, dict) or not isinstance(document.get("checkpoints"), list):
        raise PilotAdapterError("manifest", "must contain a checkpoints list")
    return document, _sha256_file(manifest_path)


def _manifest_entry(manifest: Mapping[str, Any], context: int) -> Mapping[str, Any]:
    expected_path = EXPECTED_LATEST[context]
    matches = [
        entry for entry in manifest["checkpoints"]
        if isinstance(entry, Mapping)
        and isinstance(entry.get("path"), str)
        and _normalise_manifest_path(entry["path"]) == expected_path
    ]
    if len(matches) != 1:
        raise PilotAdapterError(
            "manifest.entry",
            f"expected exactly one manifest entry for {expected_path}, got {len(matches)}",
        )
    entry = matches[0]
    if type(entry.get("size_bytes")) is not int or entry["size_bytes"] < 0:
        raise PilotAdapterError("manifest.size_bytes", "manifest size must be a non-negative integer")
    if not isinstance(entry.get("sha256"), str) or len(entry["sha256"]) != 64:
        raise PilotAdapterError("manifest.sha256", "manifest SHA-256 must be a 64-hex digest")
    return entry


def _checkpoint_path(
    manifest_path: Path,
    manifest: Mapping[str, Any],
    checkpoint_root: Path,
    context: int,
) -> tuple[Mapping[str, Any], str, Path]:
    entry = _manifest_entry(manifest, context)
    relative = _normalise_manifest_path(entry["path"])
    path = checkpoint_root / relative
    if not path.is_file():
        raise PilotAdapterError("checkpoint_path", f"checkpoint not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != entry["size_bytes"]:
        raise PilotAdapterError(
            "checkpoint.size_bytes",
            f"file size {actual_size} does not match manifest {entry['size_bytes']}",
        )
    actual_sha = _sha256_file(path)
    if actual_sha != entry["sha256"]:
        raise PilotAdapterError(
            "checkpoint.sha256",
            f"file SHA-256 {actual_sha} does not match manifest {entry['sha256']}",
        )
    return entry, relative, path


def _validate_payload(
    payload: Any,
    *,
    context: int,
    manifest_sha: str,
    relative_path: str,
    checkpoint_path: Path,
    size_bytes: int,
    sha256: str,
) -> CheckpointRecord:
    from temporal_review.trainer import CHECKPOINT_KIND, CHECKPOINT_SCHEMA

    if not isinstance(payload, Mapping):
        raise PilotAdapterError("checkpoint", "payload must be a mapping")
    config = expected_config()
    expected_data = expected_data_identity(context)
    expected_arch = make_model(seed=None).architecture()
    source_info = expected_source_info()
    if payload.get("schema") != CHECKPOINT_SCHEMA:
        raise PilotAdapterError("checkpoint.schema", "unsupported or untrusted checkpoint schema")
    if payload.get("kind") != CHECKPOINT_KIND:
        raise PilotAdapterError("checkpoint.kind", "unsupported or untrusted checkpoint kind")
    if payload.get("checkpoint_type") != "current":
        raise PilotAdapterError("checkpoint_type", "only the current latest checkpoint is allowed")
    if payload.get("model_class") != "ConvLSTM":
        raise PilotAdapterError("model_class", "expected ConvLSTM")
    if payload.get("optimizer_class") != "AdamW":
        raise PilotAdapterError("optimizer_class", "expected AdamW")
    if payload.get("context_length") != context:
        raise PilotAdapterError(
            "context_length",
            f"checkpoint window {payload.get('context_length')} does not match requested {context}",
        )
    if payload.get("horizon") != EXPECTED_HORIZON:
        raise PilotAdapterError("horizon", "horizon must be 10")
    if payload.get("updates_done") != EXPECTED_UPDATES:
        raise PilotAdapterError(
            "updates_done",
            f"checkpoint updates {payload.get('updates_done')} are not {EXPECTED_UPDATES}",
        )
    if payload.get("best_update") != EXPECTED_UPDATES:
        raise PilotAdapterError(
            "best_update",
            f"checkpoint best update {payload.get('best_update')} is not {EXPECTED_UPDATES}",
        )
    if payload.get("samples_seen") != EXPECTED_SAMPLES_SEEN:
        raise PilotAdapterError("samples_seen", "unexpected sample count for 80 two-sample updates")
    if payload.get("batches_consumed") != EXPECTED_BATCHES_CONSUMED:
        raise PilotAdapterError("batches_consumed", "unexpected completed batch count")
    if payload.get("config") != config.as_dict():
        raise PilotAdapterError("config", "checkpoint configuration differs from the expected C2-v2 config")
    if payload.get("config_compatibility") != config.compatibility_dict():
        raise PilotAdapterError("config_compatibility", "checkpoint compatibility fields differ")
    if payload.get("eval_every") != EXPECTED_EVAL_EVERY:
        raise PilotAdapterError("eval_every", "checkpoint evaluation interval must be 10")
    if payload.get("data_identity") != expected_data:
        raise PilotAdapterError("data_identity", "checkpoint sample/source identity differs")
    expected_fingerprint = _fingerprint(expected_data)
    if payload.get("data_identity_fingerprint") != expected_fingerprint:
        raise PilotAdapterError("data_identity_fingerprint", "checkpoint data fingerprint differs")
    if payload.get("source_info") != source_info:
        raise PilotAdapterError("source_info", "checkpoint source provenance differs")
    if payload.get("model_architecture") != expected_arch:
        raise PilotAdapterError("model_architecture", "checkpoint model architecture differs")
    expected_order = [sample.sample_id for sample in expected_training_samples()] * EXPECTED_UPDATES
    if payload.get("sample_order") != expected_order:
        raise PilotAdapterError("sample_order", "checkpoint sample order differs from the fixed train pair")
    if payload.get("batch_sizes") != [EXPECTED_BATCH_SIZE] * EXPECTED_UPDATES:
        raise PilotAdapterError("batch_sizes", "checkpoint physical batch schedule differs")
    return CheckpointRecord(
        context=context,
        manifest_path=Path(""),
        manifest_sha256=manifest_sha,
        relative_path=relative_path,
        path=checkpoint_path,
        size_bytes=size_bytes,
        sha256=sha256,
        checkpoint_type=str(payload["checkpoint_type"]),
        updates_done=int(payload["updates_done"]),
        best_update=int(payload["best_update"]),
        samples_seen=int(payload["samples_seen"]),
        best_metric=None if payload.get("best_metric") is None else float(payload["best_metric"]),
        seed=int(payload["config"]["seed"]),
        source_info=dict(payload["source_info"]),
        data_identity_fingerprint=str(payload["data_identity_fingerprint"]),
        config=dict(payload["config"]),
        model_architecture=dict(payload["model_architecture"]),
        environment=dict(payload.get("environment") or {}),
        created_utc=str(payload.get("created_utc")),
    )


def _load_one(
    *,
    manifest_path: Path,
    manifest: Mapping[str, Any],
    manifest_sha: str,
    checkpoint_root: Path,
    context: int,
) -> tuple[Any, CheckpointRecord]:
    from temporal_review.trainer import require_torch

    require_torch()
    entry, relative, path = _checkpoint_path(
        manifest_path,
        manifest,
        checkpoint_root,
        context,
    )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    record = _validate_payload(
        payload,
        context=context,
        manifest_sha=manifest_sha,
        relative_path=relative,
        checkpoint_path=path,
        size_bytes=int(entry["size_bytes"]),
        sha256=str(entry["sha256"]),
    )
    record = CheckpointRecord(
        **{
            **record.__dict__,
            "manifest_path": manifest_path,
        }
    )
    config = expected_config()
    data_identity = expected_data_identity(context)
    source_info = expected_source_info()
    model = make_model(seed=EXPECTED_SEED)
    optimizer = make_optimizer(model, config)
    trainer = Trainer.load_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        config=config,
        data_identity=data_identity,
        context_length=context,
        source_info=source_info,
        device="cpu",
    )
    trainer.model.eval()
    trainer.model._c4a_context = context
    trainer.model._c4a_checkpoint_sha256 = record.sha256
    return trainer.model, record


def load_reviewed_models(
    manifest_path: str | Path,
    checkpoint_root: str | Path,
) -> PilotModels:
    """Load only the T2/T10 latest checkpoints from a reviewed manifest."""

    manifest_file = Path(manifest_path)
    root = Path(checkpoint_root)
    manifest, manifest_sha = _read_manifest(manifest_file)
    short, short_record = _load_one(
        manifest_path=manifest_file,
        manifest=manifest,
        manifest_sha=manifest_sha,
        checkpoint_root=root,
        context=2,
    )
    long, long_record = _load_one(
        manifest_path=manifest_file,
        manifest=manifest,
        manifest_sha=manifest_sha,
        checkpoint_root=root,
        context=10,
    )
    if short is long:
        raise PilotAdapterError("models", "short and long models must be independent instances")
    return PilotModels(
        short=short,
        long=long,
        checkpoints=(short_record, long_record),
    )


def _lookup_source(
    split_row: Mapping[str, Any],
    source_provider: SourceProvider,
) -> np.ndarray:
    key = evaluation.sample_identity_key(split_row)
    if isinstance(source_provider, Mapping):
        if key not in source_provider:
            raise PilotAdapterError(
                "source_provider",
                f"missing source frames for sample {split_row['sample_id']!r}",
            )
        frames = source_provider[key]
    elif callable(source_provider):
        frames = source_provider(split_row)
    else:
        raise PilotAdapterError("source_provider", "must be a callable or mapping by full identity")
    if not isinstance(frames, np.ndarray):
        raise PilotAdapterError("source_provider", "must return a NumPy array")
    if frames.dtype != np.float32 or frames.shape != (20, 1, 64, 64):
        raise PilotAdapterError("source_provider", "source must be float32 [20,1,64,64]")
    if not bool(np.isfinite(frames).all()):
        raise PilotAdapterError("source_provider", "source must be finite")
    if bool((frames < 0).any()) or bool((frames > 1).any()):
        raise PilotAdapterError("source_provider", "source must be in [0,1]")
    return frames


def _history_tensor(histories: Sequence[np.ndarray]) -> torch.Tensor:
    if not histories:
        raise PilotAdapterError("batch", "must not be empty")
    return torch.from_numpy(np.ascontiguousarray(np.concatenate(histories, axis=0))).to(
        dtype=torch.float32
    )


def _build_treatment_groups(
    split_rows: Sequence[Mapping[str, Any]],
    source_provider: SourceProvider,
    *,
    base_seed: int,
    short_run_id: str,
    long_run_id: str,
    model_name: str,
    seed: int,
) -> tuple[dict[tuple[int, str, int], list[dict[str, Any]]], tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    source_checks = evaluation.verify_split_sources(split_rows, source_provider)
    checks_by_key = {
        evaluation.sample_identity_key(row): check
        for row, check in zip(split_rows, source_checks)
    }
    treatments: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    plan_records: list[dict[str, Any]] = []
    for split in split_rows:
        key = evaluation.sample_identity_key(split)
        mechanism = split["parameters"]["mechanism"]
        frames = _lookup_source(split, source_provider)
        target = frames[10:20][None].copy()
        short_history = frames[8:10][None].copy()
        long_history = frames[0:10][None].copy()
        identity = perturbations.SampleIdentity(
            dataset=split["dataset"],
            split=split["split"],
            mechanism=mechanism,
            group_id=split["group_id"],
            sample_id=split["sample_id"],
            origin=split["origin"],
        )
        plans = perturbations.shuffle_plans_for_sample(identity, base_seed=base_seed)
        plan_records.append(
            {
                "sample_id": split["sample_id"],
                "source_id": split["source_id"],
                "group_id": split["group_id"],
                "mechanism": mechanism,
                "origin": split["origin"],
                "plans": [
                    {
                        "repeat": plan.repeat,
                        "seed": plan.seed,
                        "permutation": list(plan.permutation),
                        "attempts": plan.attempts,
                    }
                    for plan in plans
                ],
            }
        )
        base = {
            "split": split,
            "mechanism": mechanism,
            "target": target,
            "source_check": checks_by_key[key],
        }
        treatments.setdefault((2, "clean", 0), []).append(
            {
                **base,
                "history": short_history,
                "run_id": short_run_id,
                "perturbation": "clean",
                "repeat": 0,
                "perturbation_seed": None,
                "permutation": None,
                "pixels_changed": 0,
            }
        )
        treatments.setdefault((10, "clean", 0), []).append(
            {
                **base,
                "history": long_history,
                "run_id": long_run_id,
                "perturbation": "clean",
                "repeat": 0,
                "perturbation_seed": None,
                "permutation": None,
                "pixels_changed": 0,
            }
        )
        for plan in plans:
            transformed = perturbations.apply_permutation(
                long_history,
                plan.permutation,
            )
            changed = perturbations.changed_pixel_count(long_history, transformed)
            treatments.setdefault((10, "shuffle", plan.repeat), []).append(
                {
                    **base,
                    "history": transformed,
                    "run_id": long_run_id,
                    "perturbation": "shuffle",
                    "repeat": plan.repeat,
                    "perturbation_seed": plan.seed,
                    "permutation": list(plan.permutation),
                    "pixels_changed": changed,
                }
            )
        for name, function in (
            ("reverse", perturbations.reverse_prefix),
            ("fill", perturbations.fill_prefix),
        ):
            transformed = function(long_history)
            changed = perturbations.changed_pixel_count(long_history, transformed)
            treatments.setdefault((10, name, 0), []).append(
                {
                    **base,
                    "history": transformed,
                    "run_id": long_run_id,
                    "perturbation": name,
                    "repeat": 0,
                    "perturbation_seed": None,
                    "permutation": None,
                    "pixels_changed": changed,
                }
            )
    return treatments, tuple(source_checks), tuple(plan_records)


def build_c3_metric_rows(
    models: PilotModels,
    split_rows: Sequence[Mapping[str, Any]],
    source_provider: SourceProvider,
    *,
    short_run_id: str,
    long_run_id: str,
    model_name: str,
    seed: int = EXPECTED_SEED,
    base_seed: int = 2024,
    batch_size: int = 2,
) -> C3RowBuild:
    """Run the real models on C3 histories and build checked metric rows.

    Inputs are the complete split rows (with their independent source pixels).
    Only history tensors are passed to the models. The exact batch input
    histories are retained and the same history is passed to C3 scoring.
    """

    if type(batch_size) is not int or batch_size < 1:
        raise PilotAdapterError("batch_size", "must be a positive integer")
    models.verify_binding()
    if type(seed) is not int or any(c.seed != seed for c in models.checkpoints):
        raise PilotAdapterError("seed", "metric seed must match both checkpoint training seeds")
    if short_run_id == long_run_id:
        raise PilotAdapterError("run_id", "short and long window run ids must be distinct")
    if not split_rows:
        raise PilotAdapterError("split_rows", "must not be empty")
    records.validate_split_manifest([dict(row) for row in split_rows])
    treatments, source_checks, plans = _build_treatment_groups(
        split_rows,
        source_provider,
        base_seed=base_seed,
        short_run_id=short_run_id,
        long_run_id=long_run_id,
        model_name=model_name,
        seed=seed,
    )
    batch_checks: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for (context, perturbation, repeat), items in treatments.items():
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            histories = [item["history"] for item in chunk]
            batch_tensor = _history_tensor(histories)
            batch = models.predict(context, batch_tensor)
            batch_checks.append(
                {
                    "context": context,
                    "perturbation": perturbation,
                    "repeat": repeat,
                    "batch_size": len(chunk),
                    "sample_ids": [item["split"]["sample_id"] for item in chunk],
                    "input_sha256": _array_sha256(batch.history),
                    "prediction_sha256": _array_sha256(batch.prediction),
                    "input_unchanged": batch.input_unchanged,
                }
            )
            for index, item in enumerate(chunk):
                history = batch.history[index:index + 1]
                prediction = batch.prediction[index:index + 1]
                rows.extend(
                    evaluation.metric_rows_for_prediction(
                        item["split"],
                        prediction,
                        item["target"],
                        run_id=item["run_id"],
                        model=model_name,
                        seed=seed,
                        context=context,
                        perturbation=item["perturbation"],
                        repeat=repeat,
                        perturbation_seed=item["perturbation_seed"],
                        permutation=item["permutation"],
                        pixels_changed=item["pixels_changed"],
                        mechanism=item["mechanism"],
                        history=history,
                    )
                )
    extended = tuple(rows)
    main = tuple(
        row for row in rows
        if row["perturbation"] in ("clean", "shuffle")
    )
    return C3RowBuild(
        main_rows=main,
        extended_rows=extended,
        batch_checks=tuple(batch_checks),
        source_checks=source_checks,
        plans=plans,
    )


def assert_parameters_unchanged(
    models: PilotModels,
    before: Mapping[str, str],
) -> None:
    after = models.parameter_digests()
    if dict(before) != after:
        raise PilotAdapterError("parameters", "inference changed one or more model parameters")


__all__ = [
    "C2_SOURCE_UPSTREAM_COMMIT",
    "C3RowBuild",
    "C4A_BASELINE_COMMIT",
    "CheckpointRecord",
    "EXPECTED_BATCHES_CONSUMED",
    "EXPECTED_BATCH_SIZE",
    "EXPECTED_EVAL_EVERY",
    "EXPECTED_HORIZON",
    "EXPECTED_SAMPLES_SEEN",
    "EXPECTED_SEED",
    "EXPECTED_UPDATES",
    "PilotAdapterError",
    "PilotModels",
    "PredictionBatch",
    "assert_parameters_unchanged",
    "build_c3_metric_rows",
    "expected_config",
    "expected_data_identity",
    "expected_source_info",
    "expected_training_samples",
    "load_reviewed_models",
]
