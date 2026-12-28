import hashlib
import unittest

import numpy as np

from temporal_review.moving_mnist import SourceImage
from temporal_review.moving_mnist_boundary import (
    BOUNDARIES,
    SPEEDS,
    generate_scene,
    matrix_scenes,
    render_scene,
    scene_digest,
    trajectory,
)


def source(index: int, value: int) -> SourceImage:
    pixels = bytearray(28 * 28)
    pixels[4 + index : 4 + index + 8] = bytes([value]) * 8
    raw = bytes(pixels)
    return SourceImage(
        hashlib.sha256(raw).hexdigest(), index, index, (index,), (index,), "dev", raw
    )


class BoundaryMatrixTests(unittest.TestCase):
    def test_linear_and_bounce_stay_in_bounds(self):
        for boundary in BOUNDARIES:
            for speed in SPEEDS:
                points = trajectory((72, 72), (1, -1), boundary=boundary, speed=speed)
                self.assertEqual(len(points), 20)
                self.assertTrue(all(0 <= x <= 36 and 0 <= y <= 36 for x, y in points))

    def test_linear_rejects_out_of_bounds(self):
        with self.assertRaises(ValueError):
            trajectory((0, 0), (-1, 1), boundary="linear", speed=1)
        points = trajectory((0, 0), (-1, 1), boundary="bounce", speed=1)
        self.assertEqual(points[0], (0, 0))

    def test_four_condition_matrix_is_renderable_and_reproducible(self):
        sources = (source(1, 80), source(2, 160))
        first = matrix_scenes(sources, seed=20261229)
        second = matrix_scenes(sources, seed=20261229)
        self.assertEqual(first, second)
        digests = []
        for scene in first:
            frames = render_scene(scene)
            self.assertEqual(frames.shape, (20, 1, 64, 64))
            self.assertEqual(frames.dtype, np.float32)
            digests.append(scene_digest(frames))
        self.assertEqual(len(set(digests)), 4)

    def test_scene_requires_two_distinct_sources(self):
        same = source(1, 80)
        with self.assertRaises(ValueError):
            generate_scene((same, same), scene_id="x", seed=1, boundary="bounce", speed=1)


if __name__ == "__main__":
    unittest.main()

