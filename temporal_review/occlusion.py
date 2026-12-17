"""Deterministic SYN-03 occlusion-pair videos and B2 verification helpers.

SYN-03 has two equal-weight members per group.  Both members move
horizontally and symmetrically about a shared center, enter one static
occlusion band, and are hidden at the last two history frames.  Frames use
the B1 conventions: 20 frames, 64x64, float32, time ``t=-9..10``, history
frames 0..9, target frames 10..19, and ``origin=9``.

Every sample stores two sequences:

* ``frames`` is the observed sequence.  The object is rendered first and the
  static occluder is then painted over it.  All A4 hashes and all model-visible
  history/target slices come from this observed sequence.
* ``unoccluded_frames`` is an audit-only reference sequence.  It is never part
  of model input and is never used for A4 hashes.  Geometric trajectory keys
  are reconstructed from unoccluded positions or unoccluded pixels because no
  object centroid exists while the object is fully occluded.

The module reuses B1-v2's quarter-pixel trajectory key, normalized group key,
fixed 1,408-bucket ownership mapping, A4 row interface, renderer, and pixel
hashing.  General SYN-03 speeds are non-integer quarter-pixel values, so their
linear member trajectories cannot equal B1's integer-slope SYN-01 trajectories
or quadratic SYN-02 trajectories.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import random
import re
import sys
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .records import (
    validate_split_manifest,
    write_split_manifest,
)
from .rendering import (
    FRAME_PIXELS,
    HISTORY_FRAMES,
    IMAGE_SIZE,
    TOTAL_FRAMES,
    Appearance,
    frame_shape,
    render_sequence,
)
from .synthetic import (
    ALL_TIMES,
    BASE_SEEDS,
    CENTROID_TOLERANCE,
    DATASET,
    FRAME_IDS,
    FPS,
    FUTURE_TIMES,
    HISTORY_TIMES,
    MAX_ASSIGNMENT_ATTEMPTS,
    ORIGIN,
    SPLIT_SIZES,
    SPLITS,
    TARGET_IDS,
    build_full_split_rows as b1_build_full_split_rows,
    group_trajectory_key,
    owner_split_for_group_key,
    pixel_hashes as b1_pixel_hashes,
    trajectory_key_from_frames as b1_trajectory_key_from_frames,
    trajectory_key_from_parameters as b1_trajectory_key_from_parameters,
    trajectory_key_from_positions,
    validate_unique_content,
)

MECHANISM = "SYN-03"
B1_MECHANISMS = ("SYN-01", "SYN-02")
ALL_MECHANISMS = ("SYN-01", "SYN-02", "SYN-03")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

GENERATOR_VERSION = "B2-v1"
PREPROCESSING_VERSION = "B2-v1-occlusion-direct-float32"
SEED_DOMAIN = "B2-v1"

BACKGROUND = 0.0
OCCLUSION_VALUE = 0.5
OBJECT_RADIUS = 2
OBJECT_WIDTH = 2 * OBJECT_RADIUS + 1
MEMBER_WEIGHTS = (0.5, 0.5)

FIXED_SPLIT = "dev"
FIXED_X_CENTER = 32
FIXED_SPEED = 2.0
FIXED_Y = 32
FIXED_MASK_LEFT = 28
FIXED_MASK_RIGHT = 36
FIXED_APPEARANCE = Appearance(shape="square", radius=OBJECT_RADIUS, intensity=1.0)

# General SYN-03 speeds are intentionally non-integer: B1 SYN-01 uses integer
# slopes {-2, -1, 1, 2}.  Quarter-pixel steps preserve the B1 trajectory key.
SYN03_SPEEDS = (
    0.25,
    0.5,
    0.75,
    1.25,
    1.5,
    1.75,
    2.25,
    2.5,
    2.75,
)
STYLE_SHAPES = ("square", "disk", "ring", "cross")
# Fine exact-binary intensity levels keep distinct sampled object styles
# pixel-distinct without relying on a mutable seen set or an ID watermark.
STYLE_INTENSITIES = tuple(index / 1024.0 for index in range(513, 1025))


class OcclusionError(ValueError):
    """A B2 generation, mask, pair, or trajectory error tied to a field."""

    def __init__(self, field_name: str, message: str) -> None:
        self.field = field_name
        self.message = message
        super().__init__(f"field {field_name}: {message}")


@dataclass(frozen=True)
class OcclusionMask:
    """A static opaque rectangular band in pixel coordinates."""

    left: int
    right: int
    top: int = 0
    bottom: int = IMAGE_SIZE - 1
    value: float = OCCLUSION_VALUE

    def __post_init__(self) -> None:
        for name in ("left", "right", "top", "bottom"):
            value = getattr(self, name)
            if type(value) is not int:
                raise OcclusionError("mask", f"{name} must be a strict integer")
            if not 0 <= value < IMAGE_SIZE:
                raise OcclusionError(
                    "mask",
                    f"{name} must be in 0..{IMAGE_SIZE - 1}",
                )
        if self.left > self.right:
            raise OcclusionError("mask", "left must not exceed right")
        if self.top > self.bottom:
            raise OcclusionError("mask", "top must not exceed bottom")
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(float(self.value))
            or not 0.0 <= float(self.value) <= 1.0
        ):
            raise OcclusionError("mask", "value must be finite in [0, 1]")

    @property
    def width(self) -> int:
        return self.right - self.left + 1

    @property
    def height(self) -> int:
        return self.bottom - self.top + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "left": self.left,
            "right": self.right,
            "top": self.top,
            "bottom": self.bottom,
            "value": float(self.value),
            "columns_inclusive": True,
            "rows_inclusive": True,
        }

    def apply(self, frames: array) -> array:
        """Return a copy of 20 frames with the opaque band painted last."""

        require_full_frames(frames, field="frames")
        result = array("f", frames)
        paint = array("f", [float(self.value)]) * self.width
        for frame_index in range(TOTAL_FRAMES):
            frame_base = frame_index * FRAME_PIXELS
            for row in range(self.top, self.bottom + 1):
                start = frame_base + row * IMAGE_SIZE + self.left
                result[start : start + self.width] = paint
        return result


def apply_occlusion(frames: array, mask: OcclusionMask) -> array:
    """Apply an explicit static mask to an unoccluded frame sequence."""

    if not isinstance(mask, OcclusionMask):
        raise OcclusionError("mask", "must be an OcclusionMask instance")
    return mask.apply(frames)


def require_full_frames(frames: object, *, field: str = "frames") -> array:
    """Require the canonical 20-frame float32 flat array layout."""

    if not isinstance(frames, array) or frames.typecode != "f":
        raise OcclusionError(field, "must be a float32 array")
    if len(frames) != TOTAL_FRAMES * FRAME_PIXELS:
        raise OcclusionError(
            field,
            f"must contain {TOTAL_FRAMES * FRAME_PIXELS} float32 values",
        )
    return frames


def _strict_int(value: object, field_name: str, *, minimum: int | None = None) -> int:
    if type(value) is not int:
        raise OcclusionError(field_name, "must be a strict integer")
    if minimum is not None and value < minimum:
        raise OcclusionError(field_name, f"must be at least {minimum}")
    return value


def _finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OcclusionError(field_name, "must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise OcclusionError(field_name, "must be a finite real number")
    return number


def _split_or_error(split: object) -> str:
    if not isinstance(split, str) or split not in SPLITS:
        raise OcclusionError("split", f"must be one of {', '.join(SPLITS)}")
    return split


def _group_index_or_error(value: object, split: str) -> int:
    group_index = _strict_int(value, "group_index", minimum=0)
    if group_index >= SPLIT_SIZES[split]:
        raise OcclusionError(
            "group_index",
            f"must be in 0..{SPLIT_SIZES[split] - 1}",
        )
    return group_index


def _candidate_index_or_error(value: object) -> int:
    return _strict_int(value, "candidate_index", minimum=0)


def _limit_count(split: str, limit: object) -> int:
    if limit is None:
        return SPLIT_SIZES[split]
    count = _strict_int(limit, "limit", minimum=0)
    return min(count, SPLIT_SIZES[split])


def _seed_material(material: str) -> int:
    digest = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def derive_group_seed(split: str, group_index: int) -> int:
    """Return the deterministic B2 group seed."""

    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    return _seed_material(
        f"{SEED_DOMAIN}|group|{MECHANISM}|{split}|{BASE_SEEDS[split]}|{group_index}"
    )


def derive_candidate_seed(
    split: str,
    group_index: int,
    candidate_index: int,
) -> int:
    """Return the deterministic candidate seed for an ownership retry."""

    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    candidate_index = _candidate_index_or_error(candidate_index)
    return _seed_material(
        f"{SEED_DOMAIN}|candidate|{MECHANISM}|{split}|{BASE_SEEDS[split]}|"
        f"{group_index}|{candidate_index}"
    )


def _derive_fixed_seed(split: str) -> int:
    return _seed_material(
        f"{SEED_DOMAIN}|fixed|{MECHANISM}|{split}|{BASE_SEEDS[split]}"
    )


def _parse_explicit_trajectory(value: object) -> tuple[tuple[int, int], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise OcclusionError(
            "trajectory_quarter_units",
            "must be a sequence of 20 integer pairs",
        )
    if len(value) != TOTAL_FRAMES:
        raise OcclusionError(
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
            raise OcclusionError(
                "trajectory_quarter_units",
                "must be a sequence of 20 integer pairs",
            )
        x_units, y_units = pair
        if not 0 <= x_units <= 4 * (IMAGE_SIZE - 1):
            raise OcclusionError(
                "trajectory_quarter_units",
                "x is outside the image",
            )
        if not 0 <= y_units <= 4 * (IMAGE_SIZE - 1):
            raise OcclusionError(
                "trajectory_quarter_units",
                "y is outside the image",
            )
        pairs.append((x_units, y_units))
    return tuple(pairs)


def _syn03_trajectory_key_from_parameters(
    parameters: Mapping[str, Any],
) -> tuple[tuple[int, int], ...]:
    for name in ("x_center", "speed", "direction", "y"):
        if name not in parameters:
            raise OcclusionError(
                "parameters",
                f"SYN-03 parameter {name!r} is required",
            )
    x_center = _finite_number(parameters["x_center"], "parameters.x_center")
    speed = _finite_number(parameters["speed"], "parameters.speed")
    if speed <= 0.0:
        raise OcclusionError("parameters.speed", "must be positive")
    direction = parameters["direction"]
    if type(direction) is not int or direction not in (-1, 1):
        raise OcclusionError("parameters.direction", "must be -1 or 1")
    y = parameters["y"]
    if type(y) is not int:
        raise OcclusionError("parameters.y", "must be a strict integer")
    positions = tuple(
        x_center + direction * speed * t for t in ALL_TIMES
    )
    computed = trajectory_key_from_positions(positions, y)
    explicit = parameters.get("trajectory_quarter_units")
    if explicit is not None:
        if _parse_explicit_trajectory(explicit) != computed:
            raise OcclusionError(
                "trajectory_quarter_units",
                "does not match the kinematic parameters",
            )
    return computed


def trajectory_key_from_parameters(
    parameters: Mapping[str, Any],
) -> tuple[tuple[int, int], ...]:
    """Reconstruct a member trajectory key, including B1 compatibility.

    SYN-03 parameters use the unoccluded horizontal motion.  SYN-01 and
    SYN-02 rows are delegated to the frozen B1-v2 implementation.
    """

    if not isinstance(parameters, Mapping):
        raise OcclusionError("parameters", "must be a mapping")
    mechanism = parameters.get("mechanism")
    if mechanism == MECHANISM:
        return _syn03_trajectory_key_from_parameters(parameters)
    if mechanism in B1_MECHANISMS:
        return b1_trajectory_key_from_parameters(parameters)
    raise OcclusionError("parameters", "mechanism field is missing or unsupported")


def trajectory_key_from_unoccluded_frames(
    frames: array,
) -> tuple[tuple[int, int], ...]:
    """Recover a SYN-03 member key from unoccluded rendered pixels."""

    require_full_frames(frames, field="unoccluded_frames")
    return b1_trajectory_key_from_frames(frames)


@dataclass(frozen=True)
class OcclusionSample:
    """One SYN-03 trajectory with observed and audit-only frame sequences."""

    mechanism: str
    dataset: str
    split: str
    group_index: int | None
    group_id: str
    pair_id: str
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
    mask: OcclusionMask
    background: float
    parameters: Mapping[str, Any]
    frames: array = field(repr=False, compare=False)
    unoccluded_frames: array = field(repr=False, compare=False)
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
        """Model-visible ten-frame observed history."""

        return self.frames[: HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def short_history(self) -> array:
        """Model-visible two-frame observed short window (frames 8..9)."""

        return self.frames[(HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def target(self) -> array:
        """Observed ten-frame target, including the static occluder."""

        return self.frames[HISTORY_FRAMES * FRAME_PIXELS :]

    @property
    def unoccluded_long_history(self) -> array:
        """Audit-only unoccluded history; never a model feature."""

        return self.unoccluded_frames[: HISTORY_FRAMES * FRAME_PIXELS]

    @property
    def unoccluded_short_history(self) -> array:
        """Audit-only unoccluded short window."""

        return self.unoccluded_frames[
            (HISTORY_FRAMES - 2) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS
        ]

    @property
    def unoccluded_target(self) -> array:
        """Audit-only unoccluded future; never a model target."""

        return self.unoccluded_frames[HISTORY_FRAMES * FRAME_PIXELS :]

    def frame(self, index: int) -> array:
        if type(index) is not int:
            raise OcclusionError("frame_index", "must be a strict integer")
        if index < 0 or index >= TOTAL_FRAMES:
            raise OcclusionError(
                "frame_index",
                f"must be in 0..{TOTAL_FRAMES - 1}",
            )
        start = index * FRAME_PIXELS
        return self.frames[start : start + FRAME_PIXELS]

    def unoccluded_frame(self, index: int) -> array:
        if type(index) is not int:
            raise OcclusionError("frame_index", "must be a strict integer")
        if index < 0 or index >= TOTAL_FRAMES:
            raise OcclusionError(
                "frame_index",
                f"must be in 0..{TOTAL_FRAMES - 1}",
            )
        start = index * FRAME_PIXELS
        return self.unoccluded_frames[start : start + FRAME_PIXELS]

    def pixel_hashes(self):
        return b1_pixel_hashes(self.frames)

    def unoccluded_pixel_hashes(self):
        return b1_pixel_hashes(self.unoccluded_frames)

    @property
    def trajectory_key(self) -> tuple[tuple[int, int], ...]:
        return trajectory_key_from_positions(self.positions, self.y)

    @property
    def unoccluded_pixel_trajectory_key(self) -> tuple[tuple[int, int], ...]:
        return trajectory_key_from_unoccluded_frames(self.unoccluded_frames)


@dataclass(frozen=True)
class OcclusionGroup:
    """One SYN-03 equal-weight pair with a shared occlusion band."""

    mechanism: str
    split: str
    group_index: int | None
    group_id: str
    pair_id: str
    generator_seed: int
    fixed_example: bool
    members: tuple[OcclusionSample, ...]
    member_weights: tuple[float, ...]
    mask: OcclusionMask
    x_center: float
    speed: float
    y: int
    appearance: Appearance
    background: float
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
class _OcclusionPlan:
    split: str
    group_index: int | None
    group_id: str
    pair_id: str
    generator_seed: int
    candidate_index: int | None
    candidate_seed: int
    fixed_example: bool
    x_center: float
    speed: float
    y: int
    appearance: Appearance
    background: float
    mask: OcclusionMask
    member_positions: tuple[tuple[float, ...], ...]
    member_directions: tuple[int, ...]
    member_weights: tuple[float, ...]


def _center_bounds(speed: float) -> tuple[int, int]:
    displacement = abs(speed) * 10.0
    lower = math.ceil(displacement + OBJECT_RADIUS)
    upper = math.floor((IMAGE_SIZE - 1) - displacement - OBJECT_RADIUS)
    if lower > upper:
        raise OcclusionError(
            "speed",
            "no boundary-safe integer center exists for this SYN-03 speed",
        )
    return lower, upper


def _plan_for_general_candidate(
    split: str,
    group_index: int,
    group_seed: int,
    candidate_index: int,
    candidate_seed: int,
) -> _OcclusionPlan:
    rng = random.Random(candidate_seed)
    appearance = Appearance(
        shape=rng.choice(STYLE_SHAPES),
        radius=OBJECT_RADIUS,
        intensity=rng.choice(STYLE_INTENSITIES),
    )
    y = rng.randint(OBJECT_RADIUS, IMAGE_SIZE - 1 - OBJECT_RADIUS)
    speed = rng.choice(SYN03_SPEEDS)
    lower, upper = _center_bounds(speed)
    x_center = rng.randint(lower, upper)
    half_band = math.ceil(speed + OBJECT_RADIUS)
    mask = OcclusionMask(
        x_center - half_band,
        x_center + half_band,
        0,
        IMAGE_SIZE - 1,
        OCCLUSION_VALUE,
    )
    group_id = f"syn03-{split}-g{group_index:06d}"
    pair_id = f"{group_id}-pair"
    positions_plus = tuple(x_center + speed * t for t in ALL_TIMES)
    positions_minus = tuple(x_center - speed * t for t in ALL_TIMES)
    return _OcclusionPlan(
        split=split,
        group_index=group_index,
        group_id=group_id,
        pair_id=pair_id,
        generator_seed=group_seed,
        candidate_index=candidate_index,
        candidate_seed=candidate_seed,
        fixed_example=False,
        x_center=float(x_center),
        speed=float(speed),
        y=y,
        appearance=appearance,
        background=BACKGROUND,
        mask=mask,
        member_positions=(positions_plus, positions_minus),
        member_directions=(1, -1),
        member_weights=MEMBER_WEIGHTS,
    )


def _plan_for_general(split: str, group_index: int) -> _OcclusionPlan:
    group_seed = derive_group_seed(split, group_index)
    for candidate_index in range(MAX_ASSIGNMENT_ATTEMPTS):
        candidate_seed = derive_candidate_seed(
            split,
            group_index,
            candidate_index,
        )
        plan = _plan_for_general_candidate(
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
    raise OcclusionError(
        "allocation",
        f"no owned SYN-03 trajectory for {split} group {group_index} "
        f"after {MAX_ASSIGNMENT_ATTEMPTS} deterministic candidates",
    )


def _plan_for_fixed(split: str) -> _OcclusionPlan:
    seed = _derive_fixed_seed(split)
    group_id = f"syn03-{split}-fixed"
    positions_plus = tuple(FIXED_X_CENTER + FIXED_SPEED * t for t in ALL_TIMES)
    positions_minus = tuple(FIXED_X_CENTER - FIXED_SPEED * t for t in ALL_TIMES)
    return _OcclusionPlan(
        split=split,
        group_index=None,
        group_id=group_id,
        pair_id=f"{group_id}-pair",
        generator_seed=seed,
        candidate_index=None,
        candidate_seed=seed,
        fixed_example=True,
        x_center=float(FIXED_X_CENTER),
        speed=float(FIXED_SPEED),
        y=FIXED_Y,
        appearance=FIXED_APPEARANCE,
        background=BACKGROUND,
        mask=OcclusionMask(
            FIXED_MASK_LEFT,
            FIXED_MASK_RIGHT,
            0,
            IMAGE_SIZE - 1,
            OCCLUSION_VALUE,
        ),
        member_positions=(positions_plus, positions_minus),
        member_directions=(1, -1),
        member_weights=MEMBER_WEIGHTS,
    )


def _group_parameters(plan: _OcclusionPlan) -> dict[str, Any]:
    return {
        "mechanism": MECHANISM,
        "group_index": plan.group_index,
        "fixed_example": plan.fixed_example,
        "fps": FPS,
        "x_center": plan.x_center,
        "speed": plan.speed,
        "y": plan.y,
        "appearance": plan.appearance.as_dict(),
        "background": plan.background,
        "object_radius": OBJECT_RADIUS,
        "object_width": OBJECT_WIDTH,
        "occlusion": plan.mask.as_dict(),
        "member_weights": list(plan.member_weights),
        "member_count": len(plan.member_weights),
        "member_directions": list(plan.member_directions),
        "history_time_range": [HISTORY_TIMES[0], HISTORY_TIMES[-1]],
        "future_time_range": [FUTURE_TIMES[0], FUTURE_TIMES[-1]],
        "base_seed": BASE_SEEDS[plan.split],
        "group_seed": plan.generator_seed,
        "candidate_index": plan.candidate_index,
        "candidate_seed": plan.candidate_seed,
        "model_feature_policy": "observed_pixels_only",
        "target_policy": "occluded_observation",
    }


def _member_parameters(
    plan: _OcclusionPlan,
    member_index: int,
    member_weight: float,
) -> dict[str, Any]:
    positions = plan.member_positions[member_index]
    direction = plan.member_directions[member_index]
    return {
        "mechanism": MECHANISM,
        "group_index": plan.group_index,
        "fixed_example": plan.fixed_example,
        "fps": FPS,
        "x_center": plan.x_center,
        "speed": plan.speed,
        "direction": direction,
        "y": plan.y,
        "appearance": plan.appearance.as_dict(),
        "background": plan.background,
        "object_radius": OBJECT_RADIUS,
        "object_width": OBJECT_WIDTH,
        "occlusion": plan.mask.as_dict(),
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
            for pair in trajectory_key_from_positions(positions, plan.y)
        ],
        "trajectory_units": "quarter_pixel",
        "model_feature_policy": "observed_pixels_only",
        "target_policy": "occluded_observation",
        "unoccluded_reference": "audit_only_not_model_input",
    }


def _build_group(plan: _OcclusionPlan) -> OcclusionGroup:
    members: list[OcclusionSample] = []
    for member_index, (positions, weight) in enumerate(
        zip(plan.member_positions, plan.member_weights)
    ):
        sample_id = f"{plan.group_id}-s{member_index + 1}"
        source_id = f"{sample_id}-src"
        unoccluded_frames = render_sequence(positions, plan.y, plan.appearance)
        observed_frames = plan.mask.apply(unoccluded_frames)
        members.append(
            OcclusionSample(
                mechanism=MECHANISM,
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
                mask=plan.mask,
                background=plan.background,
                parameters=_member_parameters(plan, member_index, weight),
                frames=observed_frames,
                unoccluded_frames=unoccluded_frames,
                fixed_example=plan.fixed_example,
            )
        )
    return OcclusionGroup(
        mechanism=MECHANISM,
        split=plan.split,
        group_index=plan.group_index,
        group_id=plan.group_id,
        pair_id=plan.pair_id,
        generator_seed=plan.generator_seed,
        fixed_example=plan.fixed_example,
        members=tuple(members),
        member_weights=plan.member_weights,
        mask=plan.mask,
        x_center=plan.x_center,
        speed=plan.speed,
        y=plan.y,
        appearance=plan.appearance,
        background=plan.background,
        parameters=_group_parameters(plan),
    )


def generate_group(split: str, group_index: int) -> OcclusionGroup:
    """Generate one deterministic SYN-03 group by stable group index."""

    split = _split_or_error(split)
    group_index = _group_index_or_error(group_index, split)
    return _build_group(_plan_for_general(split, group_index))


def generate_fixed_group(*, split: str = FIXED_SPLIT) -> OcclusionGroup:
    """Generate the fixed SYN-03 engineering verification pair."""

    split = _split_or_error(split)
    return _build_group(_plan_for_fixed(split))


def iter_groups(
    split: str,
    *,
    limit: int | None = None,
) -> Iterator[OcclusionGroup]:
    """Yield SYN-03 groups in ascending stable group-index order."""

    split = _split_or_error(split)
    count = _limit_count(split, limit)
    for group_index in range(count):
        yield generate_group(split, group_index)


def split_row_for_sample(sample: OcclusionSample) -> dict[str, Any]:
    """Build one A4 split-manifest row from observed SYN-03 pixels."""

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


def verify_split_row_pixels(
    sample: OcclusionSample,
    row: Mapping[str, Any],
) -> Any:
    """Verify an A4 row's three hashes against observed SYN-03 pixels."""

    hashes = sample.pixel_hashes()
    for field_name in (
        "source_sha256",
        "protected_tail_sha256",
        "target_sha256",
    ):
        if row.get(field_name) != getattr(hashes, field_name):
            raise OcclusionError(
                field_name,
                f"does not match observed pixels for sample {sample.sample_id!r}",
            )
    return hashes


def _member_trajectory_key_from_row(row: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    parameters = row.get("parameters")
    if not isinstance(parameters, Mapping):
        raise OcclusionError("parameters", "split row has no parameters mapping")
    return trajectory_key_from_parameters(parameters)


def _intersection_counts_for_mechanism(
    split_sets: Mapping[str, set],
) -> dict[str, int]:
    pairs = (
        ("train", "dev", "train/dev"),
        ("train", "pilot_check", "train/pilot_check"),
        ("dev", "pilot_check", "dev/pilot_check"),
    )
    return {
        label: len(split_sets.get(left, set()) & split_sets.get(right, set()))
        for left, right, label in pairs
    }


def trajectory_intersections_from_rows(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    """Count per-mechanism member-trajectory intersections across splits."""

    by_mechanism: dict[str, dict[str, set]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise OcclusionError("row", "must be a mapping")
        parameters = row.get("parameters")
        if not isinstance(parameters, Mapping):
            raise OcclusionError("parameters", "split row has no parameters mapping")
        mechanism = parameters.get("mechanism")
        if mechanism not in ALL_MECHANISMS:
            raise OcclusionError(
                "parameters",
                "split row has no supported mechanism field",
            )
        split = row.get("split")
        if split not in SPLITS:
            raise OcclusionError("split", "must be a supported split")
        key = trajectory_key_from_parameters(parameters)
        by_mechanism.setdefault(
            mechanism,
            {split_name: set() for split_name in SPLITS},
        )[split].add(key)
    return {
        mechanism: _intersection_counts_for_mechanism(split_sets)
        for mechanism, split_sets in by_mechanism.items()
    }


def validate_cross_split_trajectories(
    rows: Iterable[Mapping[str, Any]],
) -> None:
    """Reject per-member trajectories that occur in more than one split."""

    intersections = trajectory_intersections_from_rows(rows)
    for mechanism, pairs in intersections.items():
        for pair, count in pairs.items():
            if count:
                raise OcclusionError(
                    "trajectory",
                    f"cross-split member trajectory overlap for {mechanism} "
                    f"{pair}: {count} key(s)",
                )


def validate_occlusion_pairs(rows: Iterable[Mapping[str, Any]]) -> None:
    """Require complete SYN-03 pairs with consistent observed digests.

    This is a pure manifest check.  Verify each member's true observed pixels
    and hashes first with ``verify_split_row_pixels``; this function then checks
    the cross-member relation.  Both members must have a present, valid
    ``protected_tail_sha256`` and equal tail digests, and both must have a
    present, valid, different ``target_sha256``.  The target comparison is over
    the whole ten-frame digest, so individual matching future frames remain
    allowed.  B1 rows are ignored here and keep their original validation.
    """

    by_pair: dict[str, list[Mapping[str, Any]]] = {}
    by_group: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise OcclusionError("row", "must be a mapping")
        parameters = row.get("parameters")
        if not isinstance(parameters, Mapping):
            raise OcclusionError("parameters", "split row has no parameters mapping")
        if parameters.get("mechanism") != MECHANISM:
            continue
        pair_id = row.get("pair_id")
        group_id = row.get("group_id")
        if not isinstance(pair_id, str) or not pair_id:
            raise OcclusionError("pair_id", "SYN-03 rows require a pair_id")
        if not isinstance(group_id, str) or not group_id:
            raise OcclusionError("group_id", "SYN-03 rows require a group_id")
        by_pair.setdefault(pair_id, []).append(row)
        by_group.setdefault(group_id, []).append(row)

    for pair_id, pair_rows in by_pair.items():
        if len(pair_rows) != 2:
            raise OcclusionError(
                "pair_id",
                f"pair {pair_id!r} must contain exactly two members, got {len(pair_rows)}",
            )
        splits = {row.get("split") for row in pair_rows}
        if len(splits) != 1:
            raise OcclusionError(
                "pair_id",
                f"pair {pair_id!r} is split across splits {sorted(splits)}",
            )
        group_ids = {row.get("group_id") for row in pair_rows}
        if len(group_ids) != 1:
            raise OcclusionError(
                "group_id",
                f"pair {pair_id!r} does not share one group_id",
            )
        _validate_pair_rows(pair_rows, pair_id=pair_id)

    for group_id, group_rows in by_group.items():
        if len(group_rows) != 2:
            raise OcclusionError(
                "group_id",
                f"SYN-03 group {group_id!r} must contain exactly two members, "
                f"got {len(group_rows)}",
            )
        pair_ids = {row.get("pair_id") for row in group_rows}
        if len(pair_ids) != 1:
            raise OcclusionError(
                "pair_id",
                f"SYN-03 group {group_id!r} does not share one pair_id",
            )


def _pair_parameter_value(row: Mapping[str, Any], name: str) -> Any:
    parameters = row.get("parameters")
    if not isinstance(parameters, Mapping) or name not in parameters:
        raise OcclusionError("parameters", f"SYN-03 parameter {name!r} is required")
    return parameters[name]


def _require_pair_digest(
    row: Mapping[str, Any],
    field_name: str,
    *,
    pair_id: str,
) -> str:
    value = row.get(field_name)
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise OcclusionError(
            field_name,
            f"pair {pair_id!r} {field_name} must be 64 lowercase hexadecimal characters",
        )
    return value


def _validate_pair_rows(
    pair_rows: Sequence[Mapping[str, Any]],
    *,
    pair_id: str,
) -> None:
    member_indices = {
        _pair_parameter_value(row, "member_index") for row in pair_rows
    }
    if member_indices != {0, 1}:
        raise OcclusionError(
            "member_index",
            f"pair {pair_id!r} must contain member indices 0 and 1",
        )
    for row in pair_rows:
        member_index = _pair_parameter_value(row, "member_index")
        weight = _pair_parameter_value(row, "member_weight")
        if weight != 0.5:
            raise OcclusionError(
                "member_weight",
                f"pair {pair_id!r} member {member_index} weight must be 0.5",
            )
        direction = _pair_parameter_value(row, "direction")
        if type(direction) is not int or direction not in (-1, 1):
            raise OcclusionError(
                "direction",
                f"pair {pair_id!r} member {member_index} direction must be -1 or 1",
            )
    directions = {
        _pair_parameter_value(row, "direction") for row in pair_rows
    }
    if directions != {-1, 1}:
        raise OcclusionError(
            "direction",
            f"pair {pair_id!r} must contain one member in each direction",
        )
    for name in (
        "x_center",
        "speed",
        "y",
        "appearance",
        "background",
        "object_radius",
        "object_width",
        "occlusion",
        "fixed_example",
        "group_index",
    ):
        values = {repr(_pair_parameter_value(row, name)) for row in pair_rows}
        if len(values) != 1:
            raise OcclusionError(
                "pair",
                f"pair {pair_id!r} members disagree on {name!r}",
            )

    tail_digests = [
        _require_pair_digest(
            row,
            "protected_tail_sha256",
            pair_id=pair_id,
        )
        for row in pair_rows
    ]
    target_digests = [
        _require_pair_digest(
            row,
            "target_sha256",
            pair_id=pair_id,
        )
        for row in pair_rows
    ]
    if tail_digests[0] != tail_digests[1]:
        raise OcclusionError(
            "protected_tail_sha256",
            f"pair {pair_id!r} members disagree on protected_tail_sha256",
        )
    if target_digests[0] == target_digests[1]:
        raise OcclusionError(
            "target_sha256",
            f"pair {pair_id!r} members have identical ten-frame "
            f"target_sha256 digests",
        )


def _member_maps_by_mechanism(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, set]]:
    maps: dict[str, dict[str, set]] = {}
    for row in rows:
        parameters = row.get("parameters")
        if not isinstance(parameters, Mapping):
            raise OcclusionError("parameters", "split row has no parameters mapping")
        mechanism = parameters.get("mechanism")
        if mechanism not in ALL_MECHANISMS:
            raise OcclusionError("parameters", "unsupported mechanism")
        split = row.get("split")
        if split not in SPLITS:
            raise OcclusionError("split", "must be a supported split")
        maps.setdefault(
            mechanism,
            {split_name: set() for split_name in SPLITS},
        )[split].add(trajectory_key_from_parameters(parameters))
    return maps


def _cross_mechanism_from_maps(
    maps: Mapping[str, Mapping[str, set]],
) -> dict[str, Any]:
    mechanisms = sorted(maps)
    result_pairs: dict[str, dict[str, int]] = {}
    total_shared = 0
    total_cross_split = 0
    for left_index, left in enumerate(mechanisms):
        for right in mechanisms[left_index + 1 :]:
            left_by_split = maps[left]
            right_by_split = maps[right]
            left_all = set().union(*left_by_split.values())
            right_all = set().union(*right_by_split.values())
            shared = left_all & right_all
            cross_split = 0
            for key in shared:
                left_splits = {
                    split for split, keys in left_by_split.items() if key in keys
                }
                right_splits = {
                    split for split, keys in right_by_split.items() if key in keys
                }
                if any(
                    left_split != right_split
                    for left_split in left_splits
                    for right_split in right_splits
                ):
                    cross_split += 1
            label = f"{left}/{right}"
            result_pairs[label] = {
                "shared_member_keys": len(shared),
                "cross_split_shared_member_keys": cross_split,
            }
            total_shared += len(shared)
            total_cross_split += cross_split
    return {
        "pairs": result_pairs,
        "total_shared_member_keys": total_shared,
        "total_cross_split_shared_member_keys": total_cross_split,
    }


def cross_mechanism_trajectory_overlap(
    rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Report member-geometry overlap between different mechanisms."""

    return _cross_mechanism_from_maps(_member_maps_by_mechanism(rows))


def build_split_rows(
    split: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Generate valid observed-pixel A4 rows for one SYN-03 split."""

    split = _split_or_error(split)
    rows: list[dict[str, Any]] = []
    for group in iter_groups(split, limit=limit):
        for sample in group.members:
            rows.append(split_row_for_sample(sample))
    validate_unique_content(rows)
    validate_split_manifest(rows)
    validate_occlusion_pairs(rows)
    validate_cross_split_trajectories(rows)
    return rows


def build_full_split_rows(*, limit: int | None = None) -> list[dict[str, Any]]:
    """Build valid A4 rows for every SYN-03 split."""

    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        rows.extend(build_split_rows(split, limit=limit))
    validate_unique_content(rows)
    validate_split_manifest(rows)
    validate_occlusion_pairs(rows)
    validate_cross_split_trajectories(rows)
    return rows


def build_combined_split_rows(
    *,
    b1_limit: int | None = 2,
    b2_limit: int | None = 2,
) -> list[dict[str, Any]]:
    """Build and validate a small B1+SYN-03 A4 manifest."""

    b1_rows = b1_build_full_split_rows(limit=b1_limit)
    b2_rows = build_full_split_rows(limit=b2_limit)
    rows = b1_rows + b2_rows
    validate_unique_content(rows)
    validate_split_manifest(rows)
    validate_occlusion_pairs(b2_rows)
    validate_cross_split_trajectories(rows)
    return rows


def group_fingerprint(group: OcclusionGroup) -> dict[str, Any]:
    """Return a JSON-serializable reproducibility fingerprint for one group."""

    members: list[dict[str, Any]] = []
    for sample in group.members:
        observed = sample.pixel_hashes()
        unoccluded = sample.unoccluded_pixel_hashes()
        members.append(
            {
                "sample_id": sample.sample_id,
                "source_id": sample.source_id,
                "member_index": sample.member_index,
                "source_sha256": observed.source_sha256,
                "protected_tail_sha256": observed.protected_tail_sha256,
                "target_sha256": observed.target_sha256,
                "unoccluded_source_sha256": unoccluded.source_sha256,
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
        "x_center": group.x_center,
        "speed": group.speed,
        "y": group.y,
        "appearance": group.appearance.as_dict(),
        "background": group.background,
        "occlusion": group.mask.as_dict(),
        "member_weights": list(group.member_weights),
        "members": members,
    }


def full_audit() -> dict[str, Any]:
    """Audit the full SYN-03 default and report B1/SYN-03 geometry overlap."""

    b2_rows = build_full_split_rows(limit=None)
    expected_groups = sum(SPLIT_SIZES.values())
    expected_samples = 2 * expected_groups
    b2_group_ids = {row["group_id"] for row in b2_rows}
    if len(b2_group_ids) != expected_groups:
        raise OcclusionError(
            "groups",
            f"expected {expected_groups} SYN-03 groups, got {len(b2_group_ids)}",
        )
    if len(b2_rows) != expected_samples:
        raise OcclusionError(
            "samples",
            f"expected {expected_samples} SYN-03 samples, got {len(b2_rows)}",
        )
    observed_hashes = {row["source_sha256"] for row in b2_rows}
    if len(observed_hashes) != len(b2_rows):
        raise OcclusionError(
            "source_sha256",
            "observed SYN-03 complete-sequence hashes are not unique",
        )

    pixel_maps: dict[str, dict[str, set]] = {MECHANISM: {split: set() for split in SPLITS}}
    pixel_group_ids: set[str] = set()
    for split in SPLITS:
        for group in iter_groups(split, limit=None):
            group_member_keys: list[tuple[tuple[int, int], ...]] = []
            for sample in group.members:
                pixel_key = trajectory_key_from_unoccluded_frames(
                    sample.unoccluded_frames
                )
                if pixel_key != sample.trajectory_key:
                    raise OcclusionError(
                        "trajectory",
                        f"unoccluded pixel key disagrees with generated key for "
                        f"{sample.sample_id!r}",
                    )
                if pixel_key != trajectory_key_from_parameters(sample.parameters):
                    raise OcclusionError(
                        "trajectory",
                        f"unoccluded pixel key disagrees with parameters for "
                        f"{sample.sample_id!r}",
                    )
                pixel_maps[MECHANISM][split].add(pixel_key)
                group_member_keys.append(pixel_key)
            group_key = group_trajectory_key(group_member_keys)
            if owner_split_for_group_key(group_key) != split:
                raise OcclusionError(
                    "allocation",
                    f"unoccluded pixel group key for {group.group_id!r} is not "
                    f"owned by {split!r}",
                )
            pixel_group_ids.add(group.group_id)
    if pixel_group_ids != b2_group_ids:
        raise OcclusionError(
            "groups",
            "full SYN-03 row group IDs do not match regenerated group IDs",
        )

    intersections = {
        MECHANISM: _intersection_counts_for_mechanism(pixel_maps[MECHANISM]),
    }
    for pair, count in intersections[MECHANISM].items():
        if count:
            raise OcclusionError(
                "trajectory",
                f"full SYN-03 unoccluded-pixel trajectory overlap for {pair}: {count}",
            )

    b1_rows = b1_build_full_split_rows(limit=None)
    b1_maps = _member_maps_by_mechanism(b1_rows)
    combined_maps: dict[str, dict[str, set]] = {
        mechanism: split_map for mechanism, split_map in b1_maps.items()
    }
    combined_maps[MECHANISM] = pixel_maps[MECHANISM]
    cross = _cross_mechanism_from_maps(combined_maps)
    return {
        "generator_version": GENERATOR_VERSION,
        "groups": len(b2_group_ids),
        "samples": len(b2_rows),
        "unique_source_sha256": len(observed_hashes),
        "intersections": intersections,
        "b1_groups": len({row["group_id"] for row in b1_rows}),
        "b1_samples": len(b1_rows),
        "cross_mechanism": cross,
    }


def _full_audit_command() -> int:
    result = full_audit()
    intersections = result["intersections"][MECHANISM]
    cross = result["cross_mechanism"]
    print(
        "full_audit_ok generator_version="
        f"{result['generator_version']} groups={result['groups']} "
        f"samples={result['samples']} "
        f"unique_source_sha256={result['unique_source_sha256']}"
    )
    print(
        f"{MECHANISM} train/dev={intersections['train/dev']} "
        f"train/pilot_check={intersections['train/pilot_check']} "
        f"dev/pilot_check={intersections['dev/pilot_check']}"
    )
    print(
        f"B1 groups={result['b1_groups']} samples={result['b1_samples']}"
    )
    pair_parts = " ".join(
        f"{label}={values['shared_member_keys']}/"
        f"{values['cross_split_shared_member_keys']}"
        for label, values in cross["pairs"].items()
    )
    print(
        "cross_mechanism_overlap="
        f"{cross['total_shared_member_keys']} "
        f"cross_mechanism_cross_split="
        f"{cross['total_cross_split_shared_member_keys']} "
        f"{pair_parts}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m temporal_review.occlusion",
        description="SYN-03 occlusion-pair generation and full audit.",
    )
    parser.add_argument(
        "--full-audit",
        action="store_true",
        help="regenerate the full SYN-03 scale and audit observed pixels plus B1 overlap",
    )
    args = parser.parse_args(argv)
    if args.full_audit:
        return _full_audit_command()
    parser.error("choose --full-audit")
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess tests
    sys.exit(main())
