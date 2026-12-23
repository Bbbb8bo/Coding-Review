import dataclasses
import unittest

import numpy as np

from temporal_review import speed_fixture as fx


class TestPairedRender(unittest.TestCase):
    def test_renderer_and_controls(self):
        result = fx.check_arms()
        self.assertEqual(result["changed_pixels"], 3977)
        self.assertFalse(result["trained_models_checked"])

    def test_time_and_offset(self):
        s = fx.mock_scene()
        one, two = [fx.render(s, k) for k in (1, 2)]
        np.testing.assert_array_equal(two[:10], one[::2])
        np.testing.assert_array_equal(two[5:10], one[10::2])
        self.assertTrue(np.any(two[8:10] != one[8:10]))
        with self.assertRaises(ValueError):
            fx.controls(one[None, 8:10])
        with self.assertRaises(ValueError):
            fx.render(fx.mock_scene(unpaired=True), 2)

    def test_wrong_image_or_track(self):
        s = fx.mock_scene()
        bad = dataclasses.replace(s.sources[0], pixels=bytes(784))
        for trial in (dataclasses.replace(s, sources=(bad, s.sources[1])),
                      dataclasses.replace(s, tracks=s.tracks[::-1])):
            with self.assertRaises(ValueError):
                fx.render(trial, 1)

    def test_A_only_duplicate(self):
        self.assertTrue(fx.translated_collision())

    def test_all_three_hash_namespaces(self):
        video = fx.render(fx.mock_scene(), 1)
        for key in fx.PIXEL_KEYS:
            past = dict.fromkeys(fx.PIXEL_KEYS, "0"*64)
            past[key] = fx.fingerprints(video)[key]
            with self.assertRaisesRegex(ValueError, key):
                fx.ContentGuard([past]).add("g", 2, video)
        for k, part in (("target_sha256", slice(10, 20)), ("protected_tail_sha256", slice(8, 10))):
            b = np.zeros_like(video)
            b[part] = video[part]
            guard = fx.ContentGuard([])
            guard.add("g", 1, video)
            with self.assertRaisesRegex(ValueError, k):
                guard.add("other", 2, b)
            self.assertEqual(len(guard.seen), 1)

    def test_keep_zero_change_within_group(self):
        blank = np.zeros((20, 1, 64, 64), np.float32)
        guard = fx.ContentGuard([])
        self.assertEqual(guard.add("g", 1, blank), guard.add("g", 2, blank))
        self.assertEqual(len(guard.seen), 2)
        with self.assertRaises(ValueError):
            guard.add("g", 2, blank)

    def test_greedy_ring(self):
        result = fx.ring_counterexample()
        self.assertEqual(result["roster_means"], [1., -1.]*4)
        self.assertEqual(result["resampling_intervals_covering_candidate_mean"], 0)
