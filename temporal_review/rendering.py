"""Deterministic grayscale rendering primitives for B1 synthetic videos.

Pixel coordinates use the conventional upper-left image origin.  Integer
``(x, y)`` values are pixel centers.  An object is rendered as a symmetric
mask centered on an integer position; a fractional x position is rendered by
linearly blending the mask at the two adjacent integer x translations.  This
preserves total brightness and the x/y luminance centroid without clipping.

The canonical pixel byte representation is little-endian IEEE-754 float32 in
``(time, channel, row, column)`` order.  The flat frame layout used here is
already row-major and single-channel, so time order followed by row-major
pixel order is the canonical sequence order.
"""

from __future__ import annotations

import hashlib
import math
import sys
from array import array
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Mapping, Sequence

IMAGE_SIZE = 64
CHANNELS = 1
FRAME_PIXELS = IMAGE_SIZE * IMAGE_SIZE
HISTORY_FRAMES = 10
FUTURE_FRAMES = 10
TOTAL_FRAMES = HISTORY_FRAMES + FUTURE_FRAMES

APPEARANCE_SHAPES = ("disk", "square", "diamond", "ring", "cross")


@dataclass(frozen=True)
class Appearance:
    """A symmetric object appearance used for synthetic observations."""

    shape: str = "disk"
    radius: int = 3
    intensity: float = 1.0

    def __post_init__(self) -> None:
        if self.shape not in APPEARANCE_SHAPES:
            raise ValueError(
                f"appearance shape must be one of {', '.join(APPEARANCE_SHAPES)}"
            )
        if type(self.radius) is not int or self.radius < 1:
            raise ValueError("appearance radius must be a positive integer")
        if (
            isinstance(self.intensity, bool)
            or not isinstance(self.intensity, (int, float))
            or not math.isfinite(float(self.intensity))
            or not 0.0 < float(self.intensity) <= 1.0
        ):
            raise ValueError("appearance intensity must be finite in (0, 1]")

    def as_dict(self) -> dict[str, object]:
        return {
            "shape": self.shape,
            "radius": self.radius,
            "intensity": float(self.intensity),
        }


def _require_appearance(appearance: object) -> Appearance:
    if not isinstance(appearance, Appearance):
        raise TypeError("appearance must be an Appearance instance")
    return appearance


@lru_cache(maxsize=None)
def _support(shape: str, radius: int) -> tuple[tuple[int, int], ...]:
    offsets: list[tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if shape == "square":
                inside = abs(dx) <= radius and abs(dy) <= radius
            elif shape == "diamond":
                inside = abs(dx) + abs(dy) <= radius
            elif shape == "disk":
                inside = dx * dx + dy * dy <= radius * radius
            elif shape == "ring":
                inside = (radius - 1) ** 2 < dx * dx + dy * dy <= radius * radius
            elif shape == "cross":
                inside = (dx == 0 and abs(dy) <= radius) or (
                    dy == 0 and abs(dx) <= radius
                )
            else:  # pragma: no cover - guarded by Appearance validation
                raise AssertionError(f"unknown appearance shape {shape!r}")
            if inside:
                offsets.append((dx, dy))
    return tuple(offsets)


def _require_frame(frame: object) -> Sequence[float]:
    if not isinstance(frame, (array, list, tuple)):
        raise TypeError("frame must be an array, list, or tuple of floats")
    if len(frame) != FRAME_PIXELS:
        raise ValueError(f"frame must contain exactly {FRAME_PIXELS} values")
    return frame  # type: ignore[return-value]


def render_frame(x: float, y: int, appearance: Appearance) -> array:
    """Render one 64x64 float32 frame centered at ``(x, y)``.

    ``y`` is an integer pixel-center coordinate.  ``x`` may be fractional.
    Rendering is refused if any translated mask would touch or leave the
    image boundary; there is no clipping, padding, wrap, or reflection.
    """

    appearance = _require_appearance(appearance)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError("x must be a finite real number")
    if not math.isfinite(float(x)):
        raise ValueError("x must be finite")
    if type(y) is not int:
        raise TypeError("y must be an integer pixel-center coordinate")

    radius = appearance.radius
    low = math.floor(float(x))
    high = math.ceil(float(x))
    if low - radius < 0 or high + radius >= IMAGE_SIZE:
        raise ValueError("x object extent is outside the 64x64 frame")
    if y - radius < 0 or y + radius >= IMAGE_SIZE:
        raise ValueError("y object extent is outside the 64x64 frame")

    if low == high:
        translations = ((low, 1.0),)
    else:
        translations = ((low, high - float(x)), (high, float(x) - low))

    frame = array("f", [0.0]) * FRAME_PIXELS
    offsets = _support(appearance.shape, radius)
    intensity = float(appearance.intensity)
    for center_x, weight in translations:
        contribution = weight * intensity
        for dx, dy in offsets:
            index = (y + dy) * IMAGE_SIZE + (center_x + dx)
            frame[index] = frame[index] + contribution
    return frame


def render_sequence(
    positions: Sequence[float],
    y: int,
    appearance: Appearance,
) -> array:
    """Render a sequence of frames for the supplied continuous x positions."""

    frames = array("f")
    for x in positions:
        frames.extend(render_frame(x, y, appearance))
    return frames


def centroid_x(frame: object) -> float:
    """Return the luminance x centroid of one single-channel frame."""

    values = _require_frame(frame)
    total = math.fsum(values)
    if total <= 0.0:
        raise ValueError("frame has no positive luminance")
    moment = math.fsum(
        (index % IMAGE_SIZE) * value for index, value in enumerate(values)
    )
    return moment / total


def centroid_y(frame: object) -> float:
    """Return the luminance y centroid of one single-channel frame."""

    values = _require_frame(frame)
    total = math.fsum(values)
    if total <= 0.0:
        raise ValueError("frame has no positive luminance")
    moment = math.fsum(
        (index // IMAGE_SIZE) * value for index, value in enumerate(values)
    )
    return moment / total


def centroid_xy(frame: object) -> tuple[float, float]:
    """Return the luminance ``(x, y)`` centroid of one frame."""

    return centroid_x(frame), centroid_y(frame)


def canonical_float32_bytes(values: Iterable[float] | array) -> bytes:
    """Serialize values as little-endian float32 bytes in their given order."""

    if isinstance(values, array) and values.typecode == "f":
        work = values
    else:
        work = array("f", values)
    if sys.byteorder == "little":
        return work.tobytes()
    copy = array("f", work)
    copy.byteswap()
    return copy.tobytes()


def sha256_float32(values: Iterable[float] | array) -> str:
    """Return the SHA-256 hex digest of canonical little-endian float32 bytes."""

    return hashlib.sha256(canonical_float32_bytes(values)).hexdigest()


def frame_shape() -> tuple[int, int, int, int]:
    """Return the B1 single-sample shape ``(20, 1, 64, 64)``."""

    return (TOTAL_FRAMES, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)


def frame_bytes(frame: Sequence[float]) -> bytes:
    """Return canonical bytes for one frame."""

    return canonical_float32_bytes(frame)


def appearance_dict(appearance: Appearance) -> Mapping[str, object]:
    """Return a JSON-serializable mapping for an appearance."""

    return _require_appearance(appearance).as_dict()
