"""Controlled Moving MNIST boundary-by-speed scenes.

This module is intentionally separate from :mod:`moving_mnist`.  The B3
generator rejects trajectories that leave the canvas and is therefore kept
unchanged.  These helpers provide a frozen diagnostic namespace for comparing
linear (non-bouncing) and reflected (bouncing) motion at two speeds.  They do
not access the author test file and do not contain model or evaluation code.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .moving_mnist import MAX_ANCHOR, SourceImage, _render_frames


BOUNDARIES = ("linear", "bounce")
SPEEDS = (1, 2)
TOTAL_FRAMES = 20
MAX_UNITS = MAX_ANCHOR * 4
PROTOCOL = "G5-moving-boundary-speed-v1"


@dataclass(frozen=True)
class BoundaryScene:
    scene_id: str
    boundary: str
    speed: int
    sources: tuple[SourceImage, SourceImage]
    starts: tuple[tuple[int, int], tuple[int, int]]
    velocities: tuple[tuple[int, int], tuple[int, int]]
    trajectories: tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]


def _validate_motion(boundary: str, speed: int) -> None:
    if boundary not in BOUNDARIES:
        raise ValueError("boundary")
    if type(speed) is not int or speed not in SPEEDS:
        raise ValueError("speed")


def _pixel(units: int) -> int:
    return (units + 2) // 4


def _linear_axis(start: int, velocity: int, speed: int) -> tuple[int, ...]:
    units = tuple(start + velocity * speed * t for t in range(TOTAL_FRAMES))
    if any(value < 0 or value > MAX_UNITS for value in units):
        raise ValueError("linear trajectory leaves canvas")
    return tuple(_pixel(value) for value in units)


def _bounce_axis(start: int, velocity: int, speed: int) -> tuple[int, ...]:
    if not 0 <= start <= MAX_UNITS or velocity == 0:
        raise ValueError("invalid bounce state")
    position = start
    signed_velocity = velocity * speed
    values: list[int] = []
    for _ in range(TOTAL_FRAMES):
        values.append(_pixel(position))
        next_position = position + signed_velocity
        while next_position < 0 or next_position > MAX_UNITS:
            if next_position < 0:
                next_position = -next_position
                signed_velocity = abs(signed_velocity)
            elif next_position > MAX_ANCHOR:
                next_position = 2 * MAX_UNITS - next_position
                signed_velocity = -abs(signed_velocity)
        position = next_position
    return tuple(values)


def trajectory(
    start: tuple[int, int], velocity: tuple[int, int], *, boundary: str, speed: int
) -> tuple[tuple[int, int], ...]:
    """Create a 20-frame integer-anchor trajectory under a frozen condition."""

    _validate_motion(boundary, speed)
    if len(start) != 2 or len(velocity) != 2:
        raise ValueError("motion shape")
    if any(type(x) is not int for x in (*start, *velocity)):
        raise ValueError("motion types")
    if any(x < 0 or x > MAX_UNITS for x in start):
        raise ValueError("start units")
    if any(abs(x) > 6 for x in velocity):
        raise ValueError("velocity units")
    if any(v == 0 for v in velocity):
        raise ValueError("each axis needs nonzero velocity")
    maker = _linear_axis if boundary == "linear" else _bounce_axis
    xs = maker(start[0], velocity[0], speed)
    ys = maker(start[1], velocity[1], speed)
    return tuple(zip(xs, ys, strict=True))


def _candidate_motion(rng: random.Random, boundary: str, speed: int):
    for _ in range(10000):
        start_a = (rng.randrange(MAX_UNITS + 1), rng.randrange(MAX_UNITS + 1))
        velocity_a = (rng.choice((-6, -3, -2, -1, 1, 2, 3, 6)),
                      rng.choice((-6, -3, -2, -1, 1, 2, 3, 6)))
        start_b = (rng.randrange(MAX_UNITS + 1), rng.randrange(MAX_UNITS + 1))
        velocity_b = (rng.choice((-6, -3, -2, -1, 1, 2, 3, 6)),
                      rng.choice((-6, -3, -2, -1, 1, 2, 3, 6)))
        try:
            first = trajectory(start_a, velocity_a, boundary=boundary, speed=speed)
            second = trajectory(start_b, velocity_b, boundary=boundary, speed=speed)
        except ValueError:
            continue
        if first != second:
            return (start_a, start_b), (velocity_a, velocity_b), (first, second)
    raise ValueError("could not allocate controlled trajectory")


def generate_scene(
    sources: Sequence[SourceImage], *, scene_id: str, seed: int, boundary: str, speed: int
) -> BoundaryScene:
    """Generate one deterministic scene from two caller-provided source images."""

    _validate_motion(boundary, speed)
    if len(sources) != 2 or sources[0].digest == sources[1].digest:
        raise ValueError("two distinct sources are required")
    starts, velocities, trajectories = _candidate_motion(random.Random(seed), boundary, speed)
    return BoundaryScene(
        scene_id=scene_id,
        boundary=boundary,
        speed=speed,
        sources=(sources[0], sources[1]),
        starts=starts,
        velocities=velocities,
        trajectories=trajectories,
    )


def render_scene(scene: BoundaryScene) -> np.ndarray:
    """Render a scene as ``float32[20,1,64,64]`` with source-bound pixels."""

    _validate_motion(scene.boundary, scene.speed)
    raw = _render_frames(sources=scene.sources, trajectories=scene.trajectories)
    frames = np.asarray(raw, dtype=np.float32).reshape(TOTAL_FRAMES, 1, 64, 64)
    if frames.shape != (20, 1, 64, 64) or not np.isfinite(frames).all():
        raise ValueError("rendered frames")
    if frames.min() < 0 or frames.max() > 1:
        raise ValueError("rendered range")
    return frames


def scene_digest(frames: np.ndarray) -> str:
    """Hash canonical little-endian float32 frames for collision checks."""

    if frames.dtype != np.float32 or frames.shape != (20, 1, 64, 64):
        raise ValueError("frames")
    return hashlib.sha256(np.ascontiguousarray(frames, dtype="<f4").tobytes()).hexdigest()


def matrix_scenes(
    sources: Sequence[SourceImage], *, seed: int, prefix: str = "boundary"
) -> tuple[BoundaryScene, ...]:
    """Return the four frozen boundary-by-speed conditions for one source pair."""

    return tuple(
        generate_scene(
            sources,
            scene_id=f"{prefix}-{boundary}-{speed}x",
            seed=seed,
            boundary=boundary,
            speed=speed,
        )
        for boundary in BOUNDARIES
        for speed in SPEEDS
    )
