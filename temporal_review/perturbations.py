"""Deterministic early-history perturbations for C3 synthetic fixtures.

Only indices 0..7 of the ten-frame history are ever rearranged. The final two
history frames, the ten target frames, and the caller's original array are
never changed. Seeds are derived from a fixed base seed and stable sample
identity with SHA-256, not Python's process-randomized ``hash``. NumPy is the
only optional dependency; PyTorch is not imported.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np


HISTORY_FRAMES = 10
PREFIX_FRAMES = 8
PERMUTATION_SIZE = 8
SHUFFLE_REPEATS = 5
DEFAULT_BASE_SEED = 2024

SEED_RULE = (
    "sha256(canonical_json({rule:'c3-perturbation-seed-v1',base_seed,dataset,"
    "split,mechanism,group_id,sample_id,origin,repeat})) first 8 bytes big-endian"
)
DEDUP_RULE = (
    "per-sample per-repeat derived random.Random(seed).sample(range(8),8); "
    "redraw identity permutation and permutations already used by earlier "
    "repeats of the same sample; pixels are never used to reject a permutation"
)
PERMUTATION_RULE = "h'[:, j, ...] = h[:, permutation[j], ...] for j=0..7; h'[:,8:] = h[:,8:]"
REVERSE_RULE = "h'[:, j, ...] = h[:, 7-j, ...] for j=0..7; h'[:,8:] = h[:,8:]"
FILL_RULE = "h'[:, j, ...] = h[:, 8, ...] for j=0..7; h'[:,8:] = h[:,8:]"


class PerturbationError(ValueError):
    """Field-localized perturbation/input error."""

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


@dataclass(frozen=True)
class SampleIdentity:
    """Stable identity used for perturbation seed derivation."""

    dataset: str
    split: str
    mechanism: str
    group_id: str
    sample_id: str
    origin: int


@dataclass(frozen=True)
class ShufflePlan:
    """One derived permutation for a sample, repeat and seed."""

    identity: SampleIdentity
    repeat: int
    seed: int
    permutation: tuple[int, ...]
    attempts: int


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PerturbationError(field, "must be a non-empty string")
    return value


def _require_int(value: Any, field: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise PerturbationError(field, "must be a strict integer")
    if minimum is not None and value < minimum:
        raise PerturbationError(field, f"must be at least {minimum}")
    return value


def validate_identity(identity: SampleIdentity) -> None:
    if not isinstance(identity, SampleIdentity):
        raise PerturbationError("identity", "must be SampleIdentity")
    for field in ("dataset", "split", "mechanism", "group_id", "sample_id"):
        _require_text(getattr(identity, field), f"identity.{field}")
    _require_int(identity.origin, "identity.origin", minimum=0)


def validate_history(history: np.ndarray, *, field: str = "history") -> None:
    """Require a non-empty float32 [B,10,1,64,64] history in [0,1]."""

    if not isinstance(history, np.ndarray):
        raise PerturbationError(field, "must be a NumPy array")
    if history.dtype != np.float32:
        raise PerturbationError(field, "must be float32")
    if history.ndim != 5:
        raise PerturbationError(field, "must have shape [B,10,1,64,64]")
    if history.shape[0] < 1:
        raise PerturbationError(field, "batch must not be empty")
    if history.shape != (history.shape[0], HISTORY_FRAMES, 1, 64, 64):
        raise PerturbationError(field, "must have shape [B,10,1,64,64]")
    if not bool(np.isfinite(history).all()):
        raise PerturbationError(field, "must contain only finite values")
    if bool((history < 0).any()) or bool((history > 1).any()):
        raise PerturbationError(field, "must be in [0,1]")


def derive_perturbation_seed(
    identity: SampleIdentity,
    repeat: int,
    *,
    base_seed: int = DEFAULT_BASE_SEED,
) -> int:
    """Derive a stable 64-bit seed from base seed and stable sample identity."""

    validate_identity(identity)
    _require_int(repeat, "repeat", minimum=1)
    _require_int(base_seed, "base_seed")
    payload = {
        "rule": "c3-perturbation-seed-v1",
        "base_seed": base_seed,
        "dataset": identity.dataset,
        "split": identity.split,
        "mechanism": identity.mechanism,
        "group_id": identity.group_id,
        "sample_id": identity.sample_id,
        "origin": identity.origin,
        "repeat": repeat,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


def _validate_permutation(permutation: Sequence[int], *, field: str = "permutation") -> tuple[int, ...]:
    if isinstance(permutation, (str, bytes)) or not isinstance(permutation, Sequence):
        raise PerturbationError(field, "must be a sequence of eight integers")
    values = tuple(permutation)
    if len(values) != PERMUTATION_SIZE or any(type(value) is not int for value in values):
        raise PerturbationError(field, "must contain exactly eight strict integers")
    if sorted(values) != list(range(PERMUTATION_SIZE)):
        raise PerturbationError(field, "must be a permutation of 0 through 7")
    return values


def shuffle_plans_for_sample(
    identity: SampleIdentity,
    *,
    base_seed: int = DEFAULT_BASE_SEED,
    repeats: int = SHUFFLE_REPEATS,
    max_attempts: int = 10_000,
) -> tuple[ShufflePlan, ...]:
    """Generate distinct non-identity permutations for one sample."""

    validate_identity(identity)
    _require_int(base_seed, "base_seed")
    _require_int(repeats, "repeats", minimum=1)
    if repeats > 5:
        raise PerturbationError("repeats", "must be at most 5")
    _require_int(max_attempts, "max_attempts", minimum=1)
    identity_permutation = tuple(range(PERMUTATION_SIZE))
    used: set[tuple[int, ...]] = set()
    plans: list[ShufflePlan] = []
    for repeat in range(1, repeats + 1):
        seed = derive_perturbation_seed(identity, repeat, base_seed=base_seed)
        rng = random.Random(seed)
        attempts = 0
        while True:
            attempts += 1
            if attempts > max_attempts:
                raise PerturbationError(
                    "permutation",
                    "could not draw a distinct non-identity permutation within the attempt limit",
                )
            permutation = tuple(rng.sample(range(PERMUTATION_SIZE), PERMUTATION_SIZE))
            if permutation != identity_permutation and permutation not in used:
                break
        used.add(permutation)
        plans.append(
            ShufflePlan(
                identity=identity,
                repeat=repeat,
                seed=seed,
                permutation=permutation,
                attempts=attempts,
            )
        )
    return tuple(plans)


def apply_permutation(history: np.ndarray, permutation: Sequence[int]) -> np.ndarray:
    """Return a copy with only the first eight history frames permuted."""

    validate_history(history)
    values = _validate_permutation(permutation)
    result = history.copy()
    result[:, :PREFIX_FRAMES] = history[:, list(values)]
    return result


def reverse_prefix(history: np.ndarray) -> np.ndarray:
    """Return a copy with history frames 0..7 reversed."""

    validate_history(history)
    result = history.copy()
    result[:, :PREFIX_FRAMES] = history[:, PREFIX_FRAMES - 1 :: -1]
    return result


def fill_prefix(history: np.ndarray) -> np.ndarray:
    """Return a copy with frames 0..7 filled by original frame index 8."""

    validate_history(history)
    result = history.copy()
    result[:, :PREFIX_FRAMES] = history[:, PREFIX_FRAMES : PREFIX_FRAMES + 1]
    return result


def changed_pixel_count(original: np.ndarray, perturbed: np.ndarray) -> int:
    """Count changed scalar history pixels in [B,10,1,64,64]."""

    validate_history(original, field="original")
    validate_history(perturbed, field="perturbed")
    if original.shape != perturbed.shape:
        raise PerturbationError("shape", "original and perturbed history shapes must match")
    return int(np.count_nonzero(original != perturbed))


def changed_pixels_per_sample(original: np.ndarray, perturbed: np.ndarray) -> np.ndarray:
    """Count changed history pixels independently for each batch sample."""

    validate_history(original, field="original")
    validate_history(perturbed, field="perturbed")
    if original.shape != perturbed.shape:
        raise PerturbationError("shape", "original and perturbed history shapes must match")
    return np.count_nonzero(original != perturbed, axis=(1, 2, 3, 4))


__all__ = [
    "DEDUP_RULE",
    "DEFAULT_BASE_SEED",
    "FILL_RULE",
    "HISTORY_FRAMES",
    "PERMUTATION_RULE",
    "PERMUTATION_SIZE",
    "PREFIX_FRAMES",
    "PerturbationError",
    "REVERSE_RULE",
    "SEED_RULE",
    "SHUFFLE_REPEATS",
    "SampleIdentity",
    "ShufflePlan",
    "apply_permutation",
    "changed_pixel_count",
    "changed_pixels_per_sample",
    "derive_perturbation_seed",
    "fill_prefix",
    "reverse_prefix",
    "shuffle_plans_for_sample",
    "validate_history",
    "validate_identity",
]
