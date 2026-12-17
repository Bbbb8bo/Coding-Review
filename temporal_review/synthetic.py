"""Deterministic SYN-01/SYN-02 synthetic videos and A4 split adaptation.

B1 generates noise-free grayscale 64x64 videos with 20 frames per trajectory.
The physical time origin is the last history frame, ``t = 0`` (frame index 9).
Frames 0..9 cover ``t = -9..0`` and frames 10..19 cover ``t = 1..10``.  The
short window is frames 8..9, the long window is frames 0..9, and the target is
frames 10..19.  Coordinates, velocities, accelerations, and appearance values
are metadata used for generation and audit only; they are never written into
the pixel frames.

B1-v2 adds deterministic split ownership of normalized member trajectories.
The base seed, mechanism, stable group index, and a retry candidate ordinal
determine each candidate; SHA-256 of the complete geometric group key selects
one fixed bucket, and only the split owning that bucket accepts the candidate.
No mutable global set of previously seen samples is used.

The public entry points include ``generate_group``, ``iter_groups``,
``generate_fixed_group``, ``build_split_rows``, ``build_full_split_rows``,
trajectory-key helpers, cross-split trajectory validation, and the full-scale
pixel-centroid audit.  A4 split rows use the complete 20-frame sequence, the
final two history frames, and the ten target frames, in that order, for the
three required hashes.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import tempfile
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from .rendering import (
    APPEARANCE_SHAPES,
    FRAME_PIXELS,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    IMAGE_SIZE,
    TOTAL_FRAMES,
    Appearance,
    centroid_x,
    centroid_y,
    frame_shape,
    render_sequence,
    sha256_float32,
)

DATASET = "synthetic_fixture"
MECHANISMS = ("SYN-01", "SYN-02")
SPLITS = ("train", "dev", "pilot_check")
SPLIT_SIZES = {"train": 1024, "dev": 128, "pilot_check": 256}
BASE_SEEDS = {"train": 1101, "dev": 1102, "pilot_check": 1103}
TRAINING_SEED = 2024

GENERATOR_VERSION = "B1-v2"
PREPROCESSING_VERSION = "B1-v1-direct-float32"
FPS = 1.0
ORIGIN = 9
FRAME_IDS = tuple(range(HISTORY_FRAMES))
TARGET_IDS = tuple(range(HISTORY_FRAMES, TOTAL_FRAMES))
HISTORY_TIMES = tuple(range(-9, 1))
FUTURE_TIMES = tuple(range(1, FUTURE_FRAMES + 1))
ALL_TIMES = HISTORY_TIMES + FUTURE_TIMES

ACCELERATION_MAGNITUDE = 0.25
SYN02_VELOCITY_UNITS = tuple(range(-6, 7))
SYN01_VELOCITIES = (-2, -1, 1, 2)

APPEARANCE_RADII = (1, 2, 3, 4, 5, 6, 7)
# Exact binary fractions in (0, 1]; preserving exactness keeps centroids and
# float32 renders bit-reproducible.
APPEARANCE_INTENSITIES = tuple(index / 64.0 for index in range(16, 65))

FIXED_SPLIT = "dev"
FIXED_SYN01_X0 = 24
FIXED_SYN01_VELOCITY = 1
FIXED_SYN02_X0 = 31
FIXED_SYN02_FINAL_STEP_VELOCITY = 1
FIXED_Y = 32
FIXED_APPEARANCE = Appearance(shape="disk", radius=3, intensity=1.0)

CENTROID_TOLERANCE = 1e-4
INTEGER_Y_TOLERANCE = 1e-4

ASSIGNMENT_BUCKET_COUNT = sum(SPLIT_SIZES.values())
MAX_ASSIGNMENT_ATTEMPTS = 4096


def _split_bucket_ranges() -> dict[str, tuple[int, int]]:
    ranges: dict[str, tuple[int, int]] = {}
    start = 0
    for split in SPLITS:
        stop = start + SPLIT_SIZES[split]
        ranges[split] = (start, stop)
        start = stop
    if start != ASSIGNMENT_BUCKET_COUNT:
        raise AssertionError("split bucket ranges do not cover all buckets")
    return ranges


ASSIGNMENT_BUCKET_RANGES = _split_bucket_ranges()

MECHANISM_SAMPLE_COUNTS = {"SYN-01": 1, "SYN-02": 2}
MECHANISM_WEIGHTS = {"SYN-01": (1.0,), "SYN-02": (0.5, 0.5)}


class SyntheticError(ValueError):
    """A B1 generation or content error tied to a field."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


@dataclass(frozen=True)
class PixelHashes:
    """Canonical pixel hashes for the full sequence and A4 windows."""

    source_sha256: str
    protected_tail_sha256: str
    target_sha256: str

    def as_dict(self) -> dict[str, str]:
        return {
            "source_sha256": self.source_sha256,
            "protected_tail_sha256": self.protected_tail_sha256,
            "target_sha256": self.target_sha256,
        }


@dataclass(frozen=True)
class SyntheticSample:
    """One generated trajectory with its full flat frame sequence."""

    mechanism: str
    dataset: str
    split: str
    group_index: int | None
    group_id: str
    pair_id: str | None
    sample_id: str
    source_id: str
    subject_id: str | None
    member_index: int
    member_weight: float
    generator_seed: int
    origin: int
    frame_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    fps: float
    positions: tuple[float, ...]
    y: int
    appearance: Appearance
    parameters: Mapping[str, Any]
    frames: array = field(repr=False, compare=False)
    fixed_example: bool = False

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return frame_shape()

    @property
    def dtype(self) -> str:
        return "float32"

    @property
    def frame_count(self) -> int:
        return TOTAL_FRAMES

    @property
    def history_positions(self) -> tuple[float, ...]:
        return self.positions[:HISTORY_FRAMES]

    @property
    def future_positions(self) -> tuple[float, ...]:
        return self.positions[HISTORY_FRAMES:]

    @property
    def long_history(self) -> array:
        return self.frames[: HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def short_history(self) -> array:
        return self.frames[(HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def target(self) -> array:
        return self.frames[HISTORY_FRAMES * FRAME_PIXELS :]

    def frame(self, index: int) -> array:
        if type(index) is not int:
            raise SyntheticError("frame_index", "must be a strict integer")
        if index < 0 or index >= TOTAL_FRAMES:
            raise SyntheticError(
                "frame_index",
                f"must be in 0..{TOTAL_FRAMES - 1}",
            )
        start = index * FRAME_PIXELS
        return self.frames[start : start + FRAME_PIXELS]

    def pixel_hashes(self) -> PixelHashes:
        return pixel_hashes(self.frames)

    @property
    def trajectory_key(self) -> tuple[tuple[int, int], ...]:
        return trajectory_key_from_positions(self.positions, self.y)


@dataclass(frozen=True)
class SyntheticGroup:
    """A SYN-01 single trajectory or SYN-02 equal-weight pair."""

    mechanism: str
    split: str
    group_index: int | None
    group_id: str
    pair_id: str | None
    generator_seed: int
    fixed_example: bool
    members: tuple[SyntheticSample, ...]
    member_weights: tuple[float, ...]
    parameters: Mapping[str, Any]

    @property
    def sample_count(self) -> int:
        return len(self.members)

    @property
    def member_count(self) -> int:
        return len(self.members)

    @property
    def trajectory_key(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        return group_trajectory_key(
            sample.trajectory_key for sample in self.members
        )


@dataclass(frozen=True)
class KinematicRecovery:
    """Pixels-only recovered kinematics and rendered future frames."""

    anchor_positions: tuple[float, ...]
    positions: tuple[float, ...]
    velocity: float
    acceleration: float | None
    y: int
    y_centroid: float
    rendered_frames: array = field(repr=False, compare=False)


@dataclass(frozen=True)
class _GroupPlan:
    mechanism: str
    split: str
    group_index: int | None
    group_id: str
    pair_id: str | None
    generator_seed: int
    candidate_index: int | None
    candidate_seed: int
    fixed_example: bool
    x0: float | int
    y: int
    appearance: Appearance
    member_weights: tuple[float, ...]
    member_positions: tuple[tuple[float, ...], ...]
    member_accelerations: tuple[float, ...]
    velocity: float | int | None
    final_step_velocity: float | None
    acceleration_magnitude: float | None


def _mechanism_or_error(mechanism: object) -> str:
    if not isinstance(mechanism, str) or mechanism not in MECHANISMS:
        raise SyntheticError(
            "mechanism",
            f"must be one of {', '.join(MECHANISMS)}",
        )
    return mechanism


def _split_or_error(split: object) -> str:
    if not isinstance(split, str) or split not in SPLIT_SIZES:
        raise SyntheticError(
            "split",
            f"must be one of {', '.join(SPLITS)}; test and formal are forbidden",
        )
    return split


def _group_index_or_error(value: object, split: str) -> int:
    if type(value) is not int:
        raise SyntheticError("group_index", "must be a strict integer")
    size = SPLIT_SIZES[split]
    if value < 0 or value >= size:
        raise SyntheticError(
            "group_index",
            f"must be in 0..{size - 1} for split {split!r}",
        )
    return value


def _limit_count(split: str, limit: object) -> int:
    size = SPLIT_SIZES[split]
    if limit is None:
        return size
    if type(limit) is not int or limit < 0:
        raise SyntheticError("limit", "must be a non-negative integer or None")
    return min(limit, size)


def _mechanism_code(mechanism: str) -> str:
    return mechanism.lower().replace("-", "")


def _seed_material(material: str) -> int:
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def derive_group_seed(mechanism: str, split: str, group_index: int) -> int:
    """Derive the stable 64-bit group seed for B1-v2."""

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    return _seed_material(
        f"{GENERATOR_VERSION}|group|{mechanism}|{split}|"
        f"{BASE_SEEDS[split]}|{group_index}"
    )


def derive_candidate_seed(
    mechanism: str,
    split: str,
    group_index: int,
    candidate_index: int,
) -> int:
    """Derive a candidate retry seed from the original group identity."""

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    if type(candidate_index) is not int or candidate_index < 0:
        raise SyntheticError(
            "candidate_index",
            "must be a non-negative strict integer",
        )
    return _seed_material(
        f"{GENERATOR_VERSION}|candidate|{mechanism}|{split}|"
        f"{BASE_SEEDS[split]}|{group_index}|{candidate_index}"
    )


def _derive_fixed_seed(mechanism: str, split: str) -> int:
    return _seed_material(
        f"{GENERATOR_VERSION}|fixed|{mechanism}|{split}|{BASE_SEEDS[split]}"
    )


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SyntheticError(field, "must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise SyntheticError(field, "must be a finite number")
    return number


def _quarter_units(value: object, *, field: str = "trajectory") -> int:
    number = _finite_number(value, field)
    scaled = number * 4.0
    nearest = int(round(scaled))
    if abs(scaled - nearest) > 4.0 * CENTROID_TOLERANCE:
        raise SyntheticError(field, "must lie on the quarter-pixel grid")
    return nearest


def trajectory_key_from_positions(
    positions: Sequence[float],
    y: int,
) -> tuple[tuple[int, int], ...]:
    """Return the 20-step quarter-pixel trajectory key for one member."""

    if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence):
        raise SyntheticError("trajectory", "positions must be a sequence")
    if len(positions) != TOTAL_FRAMES:
        raise SyntheticError(
            "trajectory",
            f"positions must contain {TOTAL_FRAMES} values",
        )
    if type(y) is not int:
        raise SyntheticError("trajectory", "y must be a strict integer")
    y_units = y * 4
    if not 0 <= y_units <= 4 * (IMAGE_SIZE - 1):
        raise SyntheticError("trajectory", "y is outside the image")
    return tuple(
        (_quarter_units(value, field="trajectory"), y_units)
        for value in positions
    )


def _parse_explicit_trajectory(
    value: object,
) -> tuple[tuple[int, int], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SyntheticError(
            "trajectory_quarter_units",
            "must be a sequence of 20 integer pairs",
        )
    if len(value) != TOTAL_FRAMES:
        raise SyntheticError(
            "trajectory_quarter_units",
            f"must contain {TOTAL_FRAMES} coordinate pairs",
        )
    pairs: list[tuple[int, int]] = []
    for pair in value:
        if (
            isinstance(pair, (str, bytes))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not int
        ):
            raise SyntheticError(
                "trajectory_quarter_units",
                "must be a sequence of 20 integer pairs",
            )
        x_units, y_units = pair
        if not 0 <= x_units <= 4 * (IMAGE_SIZE - 1):
            raise SyntheticError(
                "trajectory_quarter_units",
                "x is outside the image",
            )
        if not 0 <= y_units <= 4 * (IMAGE_SIZE - 1):
            raise SyntheticError(
                "trajectory_quarter_units",
                "y is outside the image",
            )
        pairs.append((x_units, y_units))
    return tuple(pairs)


def _kinematic_trajectory_key_from_parameters(
    parameters: Mapping[str, Any],
) -> tuple[tuple[int, int], ...]:
    mechanism = parameters.get("mechanism")
    if mechanism not in MECHANISMS:
        raise SyntheticError(
            "parameters",
            "mechanism field is missing or unsupported",
        )
    if "x0" not in parameters or "y" not in parameters:
        raise SyntheticError("parameters", "x0 and y are required")
    x0 = _finite_number(parameters["x0"], "parameters.x0")
    if type(parameters["y"]) is not int:
        raise SyntheticError("parameters", "y must be a strict integer")
    if mechanism == "SYN-01":
        if "velocity" not in parameters:
            raise SyntheticError("parameters", "SYN-01 velocity is required")
        velocity = _finite_number(parameters["velocity"], "parameters.velocity")
        acceleration = 0.0
    else:
        if (
            "final_step_velocity" not in parameters
            or "acceleration" not in parameters
        ):
            raise SyntheticError(
                "parameters",
                "SYN-02 final_step_velocity and acceleration are required",
            )
        velocity = _finite_number(
            parameters["final_step_velocity"],
            "parameters.final_step_velocity",
        )
        acceleration = _finite_number(
            parameters["acceleration"],
            "parameters.acceleration",
        )
    positions = tuple(
        x0 + velocity * t + acceleration * t * (t + 1) / 2.0
        for t in ALL_TIMES
    )
    return trajectory_key_from_positions(positions, parameters["y"])


def trajectory_key_from_parameters(
    parameters: Mapping[str, Any],
) -> tuple[tuple[int, int], ...]:
    """Reconstruct and verify a member trajectory key from manifest parameters."""

    if not isinstance(parameters, Mapping):
        raise SyntheticError("parameters", "must be a mapping")
    computed = _kinematic_trajectory_key_from_parameters(parameters)
    explicit = parameters.get("trajectory_quarter_units")
    if explicit is not None:
        parsed = _parse_explicit_trajectory(explicit)
        if parsed != computed:
            raise SyntheticError(
                "trajectory_quarter_units",
                "does not match the kinematic parameters",
            )
    return computed


def trajectory_key_from_frames(
    frames: array,
) -> tuple[tuple[int, int], ...]:
    """Recompute a member trajectory key from actual rendered frame centroids."""

    values = _require_full_frames(frames)
    key: list[tuple[int, int]] = []
    for index in range(TOTAL_FRAMES):
        frame = _frame_at(values, index)
        key.append(
            (
                _quarter_units(centroid_x(frame), field="trajectory"),
                _quarter_units(centroid_y(frame), field="trajectory"),
            )
        )
    return tuple(key)


def group_trajectory_key(
    member_keys: Iterable[Sequence[Sequence[int]]],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Sort member trajectory keys into the normalized group key."""

    keys = tuple(
        _parse_explicit_trajectory(key)
        for key in member_keys
    )
    return tuple(sorted(keys))


def canonical_group_trajectory_bytes(
    group_key: Sequence[Sequence[Sequence[int]]],
) -> bytes:
    """Serialize the normalized group key for fixed-bucket ownership."""

    return json.dumps(
        group_key,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def assignment_bucket_for_group_key(
    group_key: Sequence[Sequence[Sequence[int]]],
) -> int:
    digest = hashlib.sha256(
        canonical_group_trajectory_bytes(group_key)
    ).digest()
    return int.from_bytes(digest[:8], "big") % ASSIGNMENT_BUCKET_COUNT


def owner_split_for_group_key(
    group_key: Sequence[Sequence[Sequence[int]]],
) -> str:
    """Return the unique split owning a normalized group trajectory key."""

    bucket = assignment_bucket_for_group_key(group_key)
    for split in SPLITS:
        start, stop = ASSIGNMENT_BUCKET_RANGES[split]
        if start <= bucket < stop:
            return split
    raise AssertionError("assignment bucket has no owning split")


def _integer_x0_bounds(radius: int, velocity: int) -> tuple[int, int]:
    lower = max(radius - velocity * t for t in ALL_TIMES)
    upper = min(IMAGE_SIZE - 1 - radius - velocity * t for t in ALL_TIMES)
    if lower > upper:
        raise SyntheticError(
            "velocity",
            f"velocity {velocity} has no boundary-safe integer x0 for radius {radius}",
        )
    return int(lower), int(upper)


def _quarter_x0_bounds(radius: int, velocity_units: int) -> tuple[int, int] | None:
    lower = -10**9
    upper = 10**9
    lower_bound = 4 * radius
    upper_bound = 4 * (IMAGE_SIZE - 1 - radius)
    for t in ALL_TIMES:
        half = t * (t + 1) // 2
        lower = max(lower, lower_bound - velocity_units * t + half)
        upper = min(upper, upper_bound - velocity_units * t - half)
    if lower > upper:
        return None
    return lower, upper


def _shape_choices(radius: int) -> tuple[str, ...]:
    """Return shapes whose masks are distinct at ``radius``.

    At radius 1, disk/diamond/cross collapse to the same five-pixel mask; at
    radius 2, disk and diamond coincide.  Excluding those cases keeps every
    sampled appearance pixel-distinct.
    """

    if radius == 1:
        return ("square", "ring")
    if radius == 2:
        return ("square", "ring", "cross")
    return APPEARANCE_SHAPES


def _sample_appearance(rng: random.Random) -> Appearance:
    radius = rng.choice(APPEARANCE_RADII)
    shape = rng.choice(_shape_choices(radius))
    intensity = rng.choice(APPEARANCE_INTENSITIES)
    return Appearance(shape=shape, radius=radius, intensity=intensity)


def _signed_acceleration_positions(
    x0_units: int,
    velocity_units: int,
    sign: int,
) -> tuple[float, ...]:
    return tuple(
        (
            x0_units
            + velocity_units * t
            + sign * (t * (t + 1) // 2)
        )
        / 4.0
        for t in ALL_TIMES
    )


def _plan_for_general_candidate(
    mechanism: str,
    split: str,
    group_index: int,
    group_seed: int,
    candidate_index: int,
    candidate_seed: int,
) -> _GroupPlan:
    rng = random.Random(candidate_seed)
    appearance = _sample_appearance(rng)
    y = rng.randint(appearance.radius, IMAGE_SIZE - 1 - appearance.radius)
    group_id = f"{_mechanism_code(mechanism)}-{split}-g{group_index:06d}"
    pair_id = f"{group_id}-pair" if mechanism == "SYN-02" else None

    if mechanism == "SYN-01":
        velocity = rng.choice(SYN01_VELOCITIES)
        lower, upper = _integer_x0_bounds(appearance.radius, velocity)
        x0 = rng.randint(lower, upper)
        positions = tuple(float(x0 + velocity * t) for t in ALL_TIMES)
        return _GroupPlan(
            mechanism=mechanism,
            split=split,
            group_index=group_index,
            group_id=group_id,
            pair_id=pair_id,
            generator_seed=group_seed,
            candidate_index=candidate_index,
            candidate_seed=candidate_seed,
            fixed_example=False,
            x0=x0,
            y=y,
            appearance=appearance,
            member_weights=MECHANISM_WEIGHTS[mechanism],
            member_positions=(positions,),
            member_accelerations=(0.0,),
            velocity=velocity,
            final_step_velocity=None,
            acceleration_magnitude=None,
        )

    valid_velocity_units = [
        units
        for units in SYN02_VELOCITY_UNITS
        if _quarter_x0_bounds(appearance.radius, units) is not None
    ]
    if not valid_velocity_units:
        raise SyntheticError(
            "velocity",
            f"no boundary-safe final-step velocity exists for radius {appearance.radius}",
        )
    velocity_units = rng.choice(valid_velocity_units)
    lower, upper = _quarter_x0_bounds(appearance.radius, velocity_units)  # type: ignore[misc]
    x0_units = rng.randint(lower, upper)
    positions_plus = _signed_acceleration_positions(x0_units, velocity_units, 1)
    positions_minus = _signed_acceleration_positions(x0_units, velocity_units, -1)
    return _GroupPlan(
        mechanism=mechanism,
        split=split,
        group_index=group_index,
        group_id=group_id,
        pair_id=pair_id,
        generator_seed=group_seed,
        candidate_index=candidate_index,
        candidate_seed=candidate_seed,
        fixed_example=False,
        x0=x0_units / 4.0,
        y=y,
        appearance=appearance,
        member_weights=MECHANISM_WEIGHTS[mechanism],
        member_positions=(positions_plus, positions_minus),
        member_accelerations=(ACCELERATION_MAGNITUDE, -ACCELERATION_MAGNITUDE),
        velocity=None,
        final_step_velocity=velocity_units / 4.0,
        acceleration_magnitude=ACCELERATION_MAGNITUDE,
    )


def _plan_for_general(mechanism: str, split: str, group_index: int) -> _GroupPlan:
    group_seed = derive_group_seed(mechanism, split, group_index)
    for candidate_index in range(MAX_ASSIGNMENT_ATTEMPTS):
        candidate_seed = derive_candidate_seed(
            mechanism,
            split,
            group_index,
            candidate_index,
        )
        plan = _plan_for_general_candidate(
            mechanism,
            split,
            group_index,
            group_seed,
            candidate_index,
            candidate_seed,
        )
        group_key = group_trajectory_key(
            trajectory_key_from_positions(positions, plan.y)
            for positions in plan.member_positions
        )
        if owner_split_for_group_key(group_key) == split:
            return plan
    raise SyntheticError(
        "allocation",
        f"no owned trajectory for {mechanism} {split} group {group_index} "
        f"after {MAX_ASSIGNMENT_ATTEMPTS} deterministic candidates",
    )


def _plan_for_fixed(mechanism: str, split: str) -> _GroupPlan:
    seed = _derive_fixed_seed(mechanism, split)
    group_id = f"{_mechanism_code(mechanism)}-{split}-fixed"
    pair_id = f"{group_id}-pair" if mechanism == "SYN-02" else None
    if mechanism == "SYN-01":
        positions = tuple(float(FIXED_SYN01_X0 + FIXED_SYN01_VELOCITY * t) for t in ALL_TIMES)
        return _GroupPlan(
            mechanism=mechanism,
            split=split,
            group_index=None,
            group_id=group_id,
            pair_id=pair_id,
            generator_seed=seed,
            candidate_index=None,
            candidate_seed=seed,
            fixed_example=True,
            x0=FIXED_SYN01_X0,
            y=FIXED_Y,
            appearance=FIXED_APPEARANCE,
            member_weights=MECHANISM_WEIGHTS[mechanism],
            member_positions=(positions,),
            member_accelerations=(0.0,),
            velocity=FIXED_SYN01_VELOCITY,
            final_step_velocity=None,
            acceleration_magnitude=None,
        )

    positions_plus = tuple(
        FIXED_SYN02_X0
        + FIXED_SYN02_FINAL_STEP_VELOCITY * t
        + ACCELERATION_MAGNITUDE * t * (t + 1) / 2.0
        for t in ALL_TIMES
    )
    positions_minus = tuple(
        FIXED_SYN02_X0
        + FIXED_SYN02_FINAL_STEP_VELOCITY * t
        - ACCELERATION_MAGNITUDE * t * (t + 1) / 2.0
        for t in ALL_TIMES
    )
    return _GroupPlan(
        mechanism=mechanism,
        split=split,
        group_index=None,
        group_id=group_id,
        pair_id=pair_id,
        generator_seed=seed,
        candidate_index=None,
        candidate_seed=seed,
        fixed_example=True,
        x0=float(FIXED_SYN02_X0),
        y=FIXED_Y,
        appearance=FIXED_APPEARANCE,
        member_weights=MECHANISM_WEIGHTS[mechanism],
        member_positions=(positions_plus, positions_minus),
        member_accelerations=(ACCELERATION_MAGNITUDE, -ACCELERATION_MAGNITUDE),
        velocity=None,
        final_step_velocity=float(FIXED_SYN02_FINAL_STEP_VELOCITY),
        acceleration_magnitude=ACCELERATION_MAGNITUDE,
    )


def _group_parameters(plan: _GroupPlan) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "mechanism": plan.mechanism,
        "group_index": plan.group_index,
        "fixed_example": plan.fixed_example,
        "fps": FPS,
        "x0": plan.x0,
        "y": plan.y,
        "appearance": plan.appearance.as_dict(),
        "member_weights": list(plan.member_weights),
        "member_count": len(plan.member_weights),
        "history_time_range": [HISTORY_TIMES[0], HISTORY_TIMES[-1]],
        "future_time_range": [FUTURE_TIMES[0], FUTURE_TIMES[-1]],
        "base_seed": BASE_SEEDS[plan.split],
        "group_seed": plan.generator_seed,
        "candidate_index": plan.candidate_index,
        "candidate_seed": plan.candidate_seed,
    }
    if plan.velocity is not None:
        parameters["velocity"] = plan.velocity
    if plan.final_step_velocity is not None:
        parameters["final_step_velocity"] = float(plan.final_step_velocity)
    if plan.acceleration_magnitude is not None:
        parameters["acceleration_magnitude"] = float(plan.acceleration_magnitude)
        parameters["member_accelerations"] = list(plan.member_accelerations)
    else:
        parameters["acceleration"] = 0.0
    return parameters


def _member_parameters(
    plan: _GroupPlan,
    member_index: int,
    member_weight: float,
    acceleration: float,
) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "mechanism": plan.mechanism,
        "group_index": plan.group_index,
        "fixed_example": plan.fixed_example,
        "fps": FPS,
        "x0": plan.x0,
        "y": plan.y,
        "appearance": plan.appearance.as_dict(),
        "member_index": member_index,
        "member_weight": member_weight,
        "origin": ORIGIN,
        "history_time_range": [HISTORY_TIMES[0], HISTORY_TIMES[-1]],
        "future_time_range": [FUTURE_TIMES[0], FUTURE_TIMES[-1]],
        "base_seed": BASE_SEEDS[plan.split],
        "group_seed": plan.generator_seed,
        "candidate_index": plan.candidate_index,
        "candidate_seed": plan.candidate_seed,
        "trajectory_quarter_units": [
            list(pair)
            for pair in trajectory_key_from_positions(
                plan.member_positions[member_index],
                plan.y,
            )
        ],
        "trajectory_units": "quarter_pixel",
    }
    if plan.mechanism == "SYN-01":
        parameters["velocity"] = plan.velocity  # type: ignore[assignment]
        parameters["acceleration"] = 0.0
    else:
        parameters["final_step_velocity"] = float(plan.final_step_velocity)  # type: ignore[arg-type]
        parameters["acceleration"] = float(acceleration)
        parameters["acceleration_magnitude"] = float(plan.acceleration_magnitude)  # type: ignore[arg-type]
    return parameters


def _build_group(plan: _GroupPlan) -> SyntheticGroup:
    members: list[SyntheticSample] = []
    for member_index, (positions, acceleration, weight) in enumerate(
        zip(plan.member_positions, plan.member_accelerations, plan.member_weights)
    ):
        sample_id = f"{plan.group_id}-s{member_index + 1}"
        source_id = f"{sample_id}-src"
        frames = render_sequence(positions, plan.y, plan.appearance)
        members.append(
            SyntheticSample(
                mechanism=plan.mechanism,
                dataset=DATASET,
                split=plan.split,
                group_index=plan.group_index,
                group_id=plan.group_id,
                pair_id=plan.pair_id,
                sample_id=sample_id,
                source_id=source_id,
                subject_id=None,
                member_index=member_index,
                member_weight=weight,
                generator_seed=plan.generator_seed,
                origin=ORIGIN,
                frame_ids=FRAME_IDS,
                target_ids=TARGET_IDS,
                fps=FPS,
                positions=positions,
                y=plan.y,
                appearance=plan.appearance,
                parameters=_member_parameters(plan, member_index, weight, acceleration),
                frames=frames,
                fixed_example=plan.fixed_example,
            )
        )
    return SyntheticGroup(
        mechanism=plan.mechanism,
        split=plan.split,
        group_index=plan.group_index,
        group_id=plan.group_id,
        pair_id=plan.pair_id,
        generator_seed=plan.generator_seed,
        fixed_example=plan.fixed_example,
        members=tuple(members),
        member_weights=plan.member_weights,
        parameters=_group_parameters(plan),
    )


def generate_group(mechanism: str, split: str, group_index: int) -> SyntheticGroup:
    """Generate one deterministic group by stable group index."""

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    return _build_group(_plan_for_general(mechanism, split, group_index))


def generate_fixed_group(mechanism: str, *, split: str = FIXED_SPLIT) -> SyntheticGroup:
    """Generate the fixed engineering verification group for a mechanism.

    Fixed groups are reference fixtures and are not part of the default split
    iterators.  They use a valid split name so that their A4 rows can be built
    explicitly when needed.
    """

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    return _build_group(_plan_for_fixed(mechanism, split))


def iter_groups(
    mechanism: str,
    split: str,
    *,
    limit: int | None = None,
) -> Iterator[SyntheticGroup]:
    """Yield groups in ascending stable group-index order.

    ``limit`` is a prefix length over the same indices; it never changes the
    content of an existing group.
    """

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    count = _limit_count(split, limit)
    for group_index in range(count):
        yield generate_group(mechanism, split, group_index)


def pixel_hashes(frames: array) -> PixelHashes:
    """Compute canonical hashes from the actual 20-frame pixel sequence."""

    if not isinstance(frames, array) or frames.typecode != "f":
        raise SyntheticError("frames", "must be a float32 array")
    if len(frames) != TOTAL_FRAMES * FRAME_PIXELS:
        raise SyntheticError(
            "frames",
            f"must contain {TOTAL_FRAMES * FRAME_PIXELS} float32 values",
        )
    return PixelHashes(
        source_sha256=sha256_float32(frames),
        protected_tail_sha256=sha256_float32(
            frames[(HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS]
        ),
        target_sha256=sha256_float32(
            frames[HISTORY_FRAMES * FRAME_PIXELS :]
        ),
    )


def split_row_for_sample(sample: SyntheticSample) -> dict[str, Any]:
    """Build one A4 split-manifest row from a generated sample."""

    hashes = sample.pixel_hashes()
    return {
        "dataset": sample.dataset,
        "split": sample.split,
        "source_id": sample.source_id,
        "subject_id": sample.subject_id,
        "group_id": sample.group_id,
        "sample_id": sample.sample_id,
        "origin": sample.origin,
        "frame_ids": list(sample.frame_ids),
        "target_ids": list(sample.target_ids),
        "source_sha256": hashes.source_sha256,
        "fps": sample.fps,
        "preprocessing_version": PREPROCESSING_VERSION,
        "pair_id": sample.pair_id,
        "generator_seed": sample.generator_seed,
        "generator_version": GENERATOR_VERSION,
        "parameters": copy.deepcopy(dict(sample.parameters)),
        "protected_tail_sha256": hashes.protected_tail_sha256,
        "target_sha256": hashes.target_sha256,
    }


def validate_unique_content(rows: Iterable[Mapping[str, Any]]) -> None:
    """Reject duplicate complete-sequence pixel hashes within the supplied rows."""

    seen: dict[tuple[Any, Any], str] = {}
    for row in rows:
        key = (row.get("dataset"), row.get("source_sha256"))
        sample_id = str(row.get("sample_id"))
        if key in seen:
            raise SyntheticError(
                "source_sha256",
                "duplicate complete-sequence pixels for samples "
                f"{seen[key]!r} and {sample_id!r}; IDs alone are not used to "
                "establish uniqueness",
            )
        seen[key] = sample_id


def _empty_trajectory_sets() -> dict[str, dict[str, set]]:
    return {
        mechanism: {split: set() for split in SPLITS}
        for mechanism in MECHANISMS
    }


def _trajectory_intersection_counts(
    keys_by_split: Mapping[str, Mapping[str, set]],
) -> dict[str, dict[str, int]]:
    pairs = (
        ("train", "dev", "train/dev"),
        ("train", "pilot_check", "train/pilot_check"),
        ("dev", "pilot_check", "dev/pilot_check"),
    )
    counts: dict[str, dict[str, int]] = {}
    for mechanism in MECHANISMS:
        split_sets = keys_by_split.get(mechanism, {})
        counts[mechanism] = {}
        for left, right, label in pairs:
            counts[mechanism][label] = len(
                split_sets.get(left, set()) & split_sets.get(right, set())
            )
    return counts


def trajectory_intersections_from_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Count member-trajectory intersections across splits using parameters."""

    keys_by_split = _empty_trajectory_sets()
    for row in rows:
        if not isinstance(row, Mapping):
            raise SyntheticError("row", "must be a mapping")
        parameters = row.get("parameters")
        if not isinstance(parameters, Mapping):
            raise SyntheticError(
                "parameters",
                "B1 split row has no parameters mapping",
            )
        mechanism = parameters.get("mechanism")
        if mechanism not in MECHANISMS:
            raise SyntheticError(
                "parameters",
                "B1 split row has no supported mechanism field",
            )
        split = row.get("split")
        if split not in SPLITS:
            raise SyntheticError("split", "must be a supported split")
        key = trajectory_key_from_parameters(parameters)
        keys_by_split[mechanism][split].add(key)
    return _trajectory_intersection_counts(keys_by_split)


def validate_cross_split_trajectories(
    rows: Iterable[Mapping[str, Any]],
) -> None:
    """Reject member trajectories that occur in more than one split."""

    intersections = trajectory_intersections_from_rows(rows)
    for mechanism, pairs in intersections.items():
        for pair, count in pairs.items():
            if count:
                raise SyntheticError(
                    "trajectory",
                    f"cross-split member trajectory overlap for {mechanism} "
                    f"{pair}: {count} key(s)",
                )


def verify_split_row_pixels(sample: SyntheticSample, row: Mapping[str, Any]) -> PixelHashes:
    """Verify an A4 row's three hashes against the current sample pixels."""

    hashes = sample.pixel_hashes()
    for field_name in (
        "source_sha256",
        "protected_tail_sha256",
        "target_sha256",
    ):
        if row.get(field_name) != getattr(hashes, field_name):
            raise SyntheticError(
                field_name,
                f"does not match the current pixels for sample {sample.sample_id!r}",
            )
    return hashes


def build_split_rows(
    mechanism: str,
    split: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Generate valid A4 split rows for one mechanism and split."""

    mechanism = _mechanism_or_error(mechanism)
    split = _split_or_error(split)
    rows: list[dict[str, Any]] = []
    for group in iter_groups(mechanism, split, limit=limit):
        for sample in group.members:
            rows.append(split_row_for_sample(sample))
    validate_unique_content(rows)
    validate_split_manifest(rows)
    return rows


def _normalized_selection(
    values: Iterable[str] | str,
    allowed: Sequence[str],
    field: str,
) -> tuple[str, ...]:
    if isinstance(values, str):
        sequence = (values,)
    else:
        sequence = tuple(values)
    if not sequence:
        raise SyntheticError(field, "must not be empty")
    if len(set(sequence)) != len(sequence):
        raise SyntheticError(field, "must not contain duplicates")
    for value in sequence:
        if value not in allowed:
            raise SyntheticError(field, f"contains unsupported value {value!r}")
    return sequence


def build_full_split_rows(
    *,
    mechanisms: Iterable[str] | str = MECHANISMS,
    splits: Iterable[str] | str = SPLITS,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build combined A4 rows for selected mechanisms and splits.

    The returned rows contain no pixel payload.  ``limit`` is applied
    independently to each mechanism/split pair as a prefix of group indices.
    """

    mechanism_values = _normalized_selection(mechanisms, MECHANISMS, "mechanisms")
    split_values = _normalized_selection(splits, SPLITS, "splits")
    rows: list[dict[str, Any]] = []
    for mechanism in mechanism_values:
        for split in split_values:
            rows.extend(build_split_rows(mechanism, split, limit=limit))
    validate_unique_content(rows)
    validate_split_manifest(rows)
    validate_cross_split_trajectories(rows)
    return rows


def _require_full_frames(frames: object) -> array:
    if not isinstance(frames, array) or frames.typecode != "f":
        raise SyntheticError("frames", "must be a float32 array")
    if len(frames) != TOTAL_FRAMES * FRAME_PIXELS:
        raise SyntheticError(
            "frames",
            f"must contain {TOTAL_FRAMES * FRAME_PIXELS} float32 values",
        )
    return frames


def _frame_at(frames: array, index: int) -> array:
    start = index * FRAME_PIXELS
    return frames[start : start + FRAME_PIXELS]


def _require_appearance(appearance: object) -> Appearance:
    if not isinstance(appearance, Appearance):
        raise SyntheticError("appearance", "must be an Appearance instance")
    return appearance


def _integer_y_from_centroid(centroid: float) -> int:
    rounded = int(round(centroid))
    if abs(centroid - rounded) > INTEGER_Y_TOLERANCE:
        raise SyntheticError(
            "y",
            "rendered y centroid is not on the integer center convention",
        )
    return rounded


def recover_constant_velocity(
    frames: array,
    appearance: Appearance,
) -> KinematicRecovery:
    """Recover a SYN-01 constant-velocity future using pixels only.

    The recovery uses only the final two history frames for x(-1), x(0), and
    the y centroid of the final history frame.  ``appearance`` supplies the
    object shape used to render the pixel-level future check; positions,
    velocity, and acceleration are never read from metadata.
    """

    values = _require_full_frames(frames)
    appearance = _require_appearance(appearance)
    frame_minus_one = _frame_at(values, HISTORY_FRAMES - 2)
    frame_zero = _frame_at(values, HISTORY_FRAMES - 1)
    x_minus_one = centroid_x(frame_minus_one)
    x_zero = centroid_x(frame_zero)
    y_centroid = centroid_y(frame_zero)
    y = _integer_y_from_centroid(y_centroid)
    velocity = x_zero - x_minus_one
    positions = tuple(x_zero + velocity * t for t in FUTURE_TIMES)
    rendered = render_sequence(positions, y, appearance)
    return KinematicRecovery(
        anchor_positions=(x_minus_one, x_zero),
        positions=positions,
        velocity=velocity,
        acceleration=None,
        y=y,
        y_centroid=y_centroid,
        rendered_frames=rendered,
    )


def recover_constant_acceleration(
    frames: array,
    appearance: Appearance,
) -> KinematicRecovery:
    """Recover a SYN-02 constant-acceleration future using pixels only.

    The recovery uses history frames at t=-2, -1, 0.  It estimates
    ``a = x(0) - 2*x(-1) + x(-2)`` and ``v = x(0) - x(-1)`` and renders the
    future with ``x(t) = x(0) + v*t + a*t*(t+1)/2``.
    """

    values = _require_full_frames(frames)
    appearance = _require_appearance(appearance)
    frame_minus_two = _frame_at(values, HISTORY_FRAMES - 3)
    frame_minus_one = _frame_at(values, HISTORY_FRAMES - 2)
    frame_zero = _frame_at(values, HISTORY_FRAMES - 1)
    x_minus_two = centroid_x(frame_minus_two)
    x_minus_one = centroid_x(frame_minus_one)
    x_zero = centroid_x(frame_zero)
    y_centroid = centroid_y(frame_zero)
    y = _integer_y_from_centroid(y_centroid)
    acceleration = x_zero - 2.0 * x_minus_one + x_minus_two
    velocity = x_zero - x_minus_one
    positions = tuple(
        x_zero + velocity * t + acceleration * t * (t + 1) / 2.0
        for t in FUTURE_TIMES
    )
    rendered = render_sequence(positions, y, appearance)
    return KinematicRecovery(
        anchor_positions=(x_minus_two, x_minus_one, x_zero),
        positions=positions,
        velocity=velocity,
        acceleration=acceleration,
        y=y,
        y_centroid=y_centroid,
        rendered_frames=rendered,
    )


def full_scale_audit() -> dict[str, Any]:
    """Independently audit every default B1 group from actual pixel centroids.

    The audit first builds all default A4 rows (which also runs the parameter
    based A4 and trajectory validators), then regenerates every group and
    recomputes each member trajectory exclusively from image luminance
    centroids.  The six cross-split member-trajectory intersection counts, the
    default group/sample counts, and the number of unique complete-sequence
    hashes are returned.
    """

    rows = build_full_split_rows(limit=None)
    row_group_ids = {row["group_id"] for row in rows}
    source_hashes = [row["source_sha256"] for row in rows]
    if len(source_hashes) != len(set(source_hashes)):
        raise SyntheticError(
            "source_sha256",
            "full audit found duplicate complete-sequence hashes",
        )

    pixel_keys = _empty_trajectory_sets()
    pixel_group_ids: set[str] = set()
    group_count = 0
    sample_count = 0
    for mechanism in MECHANISMS:
        for split in SPLITS:
            for group in iter_groups(mechanism, split, limit=None):
                group_count += 1
                pixel_group_ids.add(group.group_id)
                member_keys: list[tuple[tuple[int, int], ...]] = []
                for sample in group.members:
                    sample_count += 1
                    key = trajectory_key_from_frames(sample.frames)
                    member_keys.append(key)
                    pixel_keys[mechanism][split].add(key)
                    if key != sample.trajectory_key:
                        raise SyntheticError(
                            "trajectory",
                            "pixel-centroid trajectory differs from the "
                            f"generator trajectory for sample {sample.sample_id!r}",
                        )
                group_key = group_trajectory_key(member_keys)
                actual_owner = owner_split_for_group_key(group_key)
                if actual_owner != split:
                    raise SyntheticError(
                        "assignment",
                        "pixel-centroid group key belongs to "
                        f"{actual_owner!r}, not {split!r}, for group "
                        f"{group.group_id!r}",
                    )

    expected_groups = sum(SPLIT_SIZES.values()) * len(MECHANISMS)
    if group_count != expected_groups:
        raise SyntheticError(
            "groups",
            f"full audit expected {expected_groups} groups, got {group_count}",
        )
    if sample_count != len(rows):
        raise SyntheticError(
            "samples",
            f"full audit sample count {sample_count} does not match "
            f"row count {len(rows)}",
        )
    if pixel_group_ids != row_group_ids:
        raise SyntheticError(
            "group_id",
            "pixel-audited group identifiers differ from the A4 rows",
        )

    intersections = _trajectory_intersection_counts(pixel_keys)
    overlaps = [
        (mechanism, pair, count)
        for mechanism, pairs in intersections.items()
        for pair, count in pairs.items()
        if count
    ]
    if overlaps:
        raise SyntheticError(
            "trajectory",
            "full audit found cross-split member trajectory overlaps: "
            + ", ".join(
                f"{mechanism} {pair}={count}"
                for mechanism, pair, count in overlaps
            ),
        )

    return {
        "generator_version": GENERATOR_VERSION,
        "groups": group_count,
        "samples": sample_count,
        "unique_source_sha256": len(set(source_hashes)),
        "trajectory_intersections": intersections,
    }


def group_fingerprint(group: SyntheticGroup) -> dict[str, Any]:
    """Return a JSON-serializable reproducibility fingerprint for one group."""

    members: list[dict[str, Any]] = []
    for sample in group.members:
        hashes = sample.pixel_hashes()
        members.append(
            {
                "sample_id": sample.sample_id,
                "source_id": sample.source_id,
                "member_index": sample.member_index,
                "source_sha256": hashes.source_sha256,
                "protected_tail_sha256": hashes.protected_tail_sha256,
                "target_sha256": hashes.target_sha256,
                "parameters": copy.deepcopy(dict(sample.parameters)),
            }
        )
    return {
        "mechanism": group.mechanism,
        "split": group.split,
        "group_index": group.group_index,
        "fixed_example": group.fixed_example,
        "group_id": group.group_id,
        "pair_id": group.pair_id,
        "generator_seed": group.generator_seed,
        "member_weights": list(group.member_weights),
        "members": members,
    }


def _full_audit_command() -> int:
    result = full_scale_audit()
    print(
        f"full_audit_ok generator_version={result['generator_version']} "
        f"groups={result['groups']} samples={result['samples']} "
        f"unique_source_sha256={result['unique_source_sha256']}"
    )
    for mechanism in MECHANISMS:
        pairs = result["trajectory_intersections"][mechanism]
        print(
            f"{mechanism} train/dev={pairs['train/dev']} "
            f"train/pilot_check={pairs['train/pilot_check']} "
            f"dev/pilot_check={pairs['dev/pilot_check']}"
        )
    return 0


def _sample_command(args: argparse.Namespace) -> int:
    mechanisms = _normalized_selection(args.mechanisms, MECHANISMS, "mechanisms")
    split = _split_or_error(args.split)
    for mechanism in mechanisms:
        fixed = generate_fixed_group(mechanism, split=split)
        fixed_hashes = [sample.pixel_hashes().source_sha256 for sample in fixed.members]
        groups = list(iter_groups(mechanism, split, limit=args.limit))
        rows: list[dict[str, Any]] = []
        for group in groups:
            for sample in group.members:
                rows.append(split_row_for_sample(sample))
        validate_unique_content(rows)
        validate_split_manifest(rows)
        print(
            f"{mechanism} fixed split={split} samples={fixed.sample_count} "
            f"source_sha256={fixed_hashes}"
        )
        print(
            f"{mechanism} generated split={split} groups={len(groups)} "
            f"samples={len(rows)} first_source_sha256="
            f"{rows[0]['source_sha256'] if rows else None}"
        )
    return 0


def _roundtrip_command(args: argparse.Namespace) -> int:
    rows = build_full_split_rows(
        mechanisms=_normalized_selection(args.mechanisms, MECHANISMS, "mechanisms"),
        splits=SPLITS,
        limit=args.limit,
    )
    group_ids = {row["group_id"] for row in rows}
    with tempfile.TemporaryDirectory(prefix="b1-synthetic-") as temporary:
        root = Path(temporary)
        path = write_split_manifest(rows, args.config, root)
        read_back = read_split_manifest(args.config, root)
        if read_back != rows:
            raise SyntheticError("split", "split.jsonl read-back differs from generated rows")
        if not path.is_file():
            raise SyntheticError("split", "split.jsonl was not created")
    print(
        f"roundtrip_ok rows={len(rows)} groups={len(group_ids)} "
        f"samples={len(rows)} splits={len(SPLITS)} mechanisms={len(args.mechanisms)}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m temporal_review.synthetic",
        description=(
            "Generate deterministic SYN-01/SYN-02 small samples without "
            "writing frames or logs."
        ),
    )
    parser.add_argument(
        "--mechanisms",
        nargs="+",
        choices=MECHANISMS,
        default=list(MECHANISMS),
        help="mechanisms to generate",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="dev",
        help="split used by the non-roundtrip sample command",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="groups per mechanism/split prefix (capped by the default size)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--roundtrip",
        action="store_true",
        help=(
            "merge both mechanisms and all three splits, write split.jsonl "
            "once into a temporary root, read it back, then remove the temp root"
        ),
    )
    mode.add_argument(
        "--full-audit",
        action="store_true",
        help=(
            "regenerate the full default scale and independently audit all "
            "member trajectories from image centroids; no files are written"
        ),
    )
    parser.add_argument(
        "--config",
        default="configs/pilot.toml",
        help="A3 config path used by --roundtrip",
    )
    args = parser.parse_args(argv)
    try:
        if args.full_audit:
            return _full_audit_command()
        if args.roundtrip:
            return _roundtrip_command(args)
        return _sample_command(args)
    except (RecordError, SyntheticError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
