"""Tests for quarter-pixel trajectories."""

import unittest

from temporal_review.speed_geometry import axis_counts, track


class SpeedGeometryTests(unittest.TestCase):
    def test_positive_velocity(self):
        origin, velocity = (20, 30), (1, 2)
        result = track(origin, velocity)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 20)
        self.assertTrue(all(type(point) is tuple for point in result))
        for j, point in enumerate(result):
            expected = ((20 - 9 + j + 2) // 4, (30 - 18 + 2 * j + 2) // 4)
            self.assertEqual(point, expected)

    def test_negative_velocity_and_negative_rounding(self):
        result = track((8, 20), (-1, 0))
        self.assertEqual(result[0], (4, 5))
        self.assertEqual(result[19], (0, 5))
        with self.assertRaises(ValueError):
            track((7, 20), (-1, 0))

    def test_scale_from_first_frame(self):
        origin, velocity = (72, 72), (1, -1)
        single = track(origin, velocity, 1)
        double = track(origin, velocity, 2)
        self.assertEqual(double[0], single[0])
        self.assertEqual(double[0], (16, 20))
        self.assertEqual(double[19], (25, 11))
        self.assertEqual(single[19], (21, 16))

    def test_upper_bound(self):
        result = track((135, 144), (1, 0))
        self.assertEqual(result[0], (32, 36))
        self.assertEqual(result[19], (36, 36))

    def test_original_out_of_bounds_even_scale_two(self):
        for scale in (1, 2):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError):
                    track((136, 0), (1, 0), scale)

    def test_only_double_out_of_bounds(self):
        self.assertIsNotNone(track((120, 0), (1, 0), 1))
        self.assertIsNone(track((120, 0), (1, 0), 2))

    def test_invalid_inputs(self):
        pairs = [
            ("00", (1, 0)),
            ((0, 0, 0), (1, 0)),
            ((0, 0), None),
            ((0, 0), [1]),
            ((True, 0), (1, 0)),
            ((0, 0), (False, 0)),
            ((0.0, 0), (1, 0)),
            ((0, 0), (1, 0.0)),
            ((-1, 0), (1, 0)),
            ((145, 0), (1, 0)),
            ((0, 0), (7, 0)),
            ((0, 0), (0, -7)),
            ((0, 0), (0, 0)),
        ]
        for origin, velocity in pairs:
            with self.subTest(origin=origin, velocity=velocity):
                with self.assertRaises(ValueError):
                    track(origin, velocity)
        for bad_scale in (True, 0, 3, 1.0, "1"):
            with self.subTest(scale=bad_scale):
                with self.assertRaises(ValueError):
                    track((20, 20), (1, 0), bad_scale)

    def test_list_inputs_and_immutability(self):
        origin, velocity = [8, 20], [-1, 0]
        result = track(origin, velocity)
        self.assertEqual(origin, [8, 20])
        self.assertEqual(velocity, [-1, 0])
        self.assertIsInstance(result, tuple)
        self.assertTrue(all(type(point) is tuple for point in result))
        with self.assertRaises(TypeError):
            result[0] = (0, 0)
        with self.assertRaises(TypeError):
            result[0][0] = 0

    def test_axis_counts(self):
        def fits(q, v, scale):
            start = q - 9 * v
            end = start + 19 * scale * v
            return -2 <= min(start, end) and max(start, end) <= 145
        original = sum(fits(q, v, 1)
                       for q in range(145) for v in range(-6, 7))
        both = sum(fits(q, v, 1) and fits(q, v, 2)
                   for q in range(145) for v in range(-6, 7))
        self.assertEqual(axis_counts(), (original, both))


if __name__ == "__main__":
    unittest.main()
