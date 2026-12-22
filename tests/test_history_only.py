"""Tests for temporal_review.history_only."""

import hashlib
import unittest

import numpy as np

from temporal_review.history_only import audit_history

_SAMPLE_SHAPE = (10, 1, 64, 64)
_ALLOWED_MESSAGES = {
    "expected",
    "clip_id",
    "tail_sha256",
    "batches",
    "ids",
    "x",
}


class _ListSubclass(list):
    pass


class _TupleSubclass(tuple):
    pass


class _StrSubclass(str):
    pass


class _ArraySubclass(np.ndarray):
    pass


class _OneShotIterable:
    def __init__(self, batches):
        self._batches = batches
        self.iter_calls = 0

    def __iter__(self):
        self.iter_calls += 1
        if self.iter_calls != 1:
            raise RuntimeError("iterated more than once")
        return iter(self._batches)


def _make_sample(base=0.125, step=0.0625):
    sample = np.empty(_SAMPLE_SHAPE, dtype="<f4")
    for frame in range(10):
        sample[frame].fill(np.float32(base + step * frame))
    return sample


def _make_batch(ids, samples):
    x = np.stack(samples).astype("<f4")
    return (list(ids), x)


def _stream(batches):
    yield from batches


def _tail_digest(sample):
    return hashlib.sha256(sample[8:10].tobytes(order="C")).hexdigest()


def _full_digest(sample):
    return hashlib.sha256(sample.tobytes(order="C")).hexdigest()


def _expected(ids, samples):
    return [
        (clip_id, _tail_digest(sample))
        for clip_id, sample in zip(ids, samples)
    ]


def _expected_motion(sample):
    frame8 = sample[8].astype(np.float64)
    frame9 = sample[9].astype(np.float64)
    return float(np.mean(np.abs(frame9 - frame8)))


class AuditHistoryTests(unittest.TestCase):
    def _assert_rejected(self, expected, batches, message, private=()):
        with self.assertRaises(ValueError) as caught:
            audit_history(expected, batches)
        text = str(caught.exception)
        self.assertEqual(text, message)
        self.assertIn(text, _ALLOWED_MESSAGES)
        for value in private:
            self.assertNotIn(str(value), text)

    def test_valid_two_plus_one_and_other_partitions(self):
        ids = ["clip-0", "clip-1", "clip-2"]
        samples = [
            _make_sample(0.0, 0.0625),
            _make_sample(0.125, 0.0625),
            _make_sample(0.25, 0.0625),
        ]
        expected = _expected(ids, samples)
        expected_motion = np.array(
            [_expected_motion(sample) for sample in samples],
            dtype=np.float64,
        )
        expected_hashes = tuple(_full_digest(sample) for sample in samples)

        partitions = [
            [(0, 2), (2, 3)],
            [(0, 3)],
            [(0, 1), (1, 2), (2, 3)],
            [(0, 1), (1, 3)],
        ]
        for partition in partitions:
            with self.subTest(partition=partition):
                batches = [
                    _make_batch(ids[start:end], samples[start:end])
                    for start, end in partition
                ]
                result = audit_history(expected, _stream(batches))

                self.assertIs(type(result), tuple)
                self.assertEqual(len(result), 2)
                motion, history_hashes = result

                self.assertIs(type(motion), np.ndarray)
                self.assertEqual(motion.shape, (3,))
                self.assertEqual(motion.dtype, np.dtype(np.float64))
                np.testing.assert_array_equal(motion, expected_motion)

                self.assertIs(type(history_hashes), tuple)
                self.assertEqual(history_hashes, expected_hashes)
                for digest in history_hashes:
                    self.assertIs(type(digest), str)
                    self.assertEqual(len(digest), 64)
                    self.assertEqual(digest, digest.lower())

    def test_one_shot_iterable_is_consumed_once(self):
        ids = ["once-0", "once-1"]
        samples = [_make_sample(0.125, 0.0625), _make_sample(0.25, 0.0625)]
        expected = _expected(ids, samples)
        batches = _OneShotIterable(
            [
                _make_batch(ids[:1], samples[:1]),
                _make_batch(ids[1:], samples[1:]),
            ]
        )
        motion, history_hashes = audit_history(expected, batches)
        self.assertEqual(batches.iter_calls, 1)
        self.assertEqual(history_hashes, tuple(_full_digest(s) for s in samples))
        self.assertEqual(motion.shape, (2,))

    def test_stationary_tail_frames_have_zero_motion(self):
        sample = _make_sample(0.125, 0.0625)
        sample[8].fill(np.float32(0.75))
        sample[9].fill(np.float32(0.75))
        ids = ["stationary"]
        expected = _expected(ids, [sample])
        motion, history_hashes = audit_history(
            expected, _stream([_make_batch(ids, [sample])])
        )
        self.assertEqual(float(motion[0]), 0.0)
        self.assertEqual(history_hashes, (_full_digest(sample),))

    def test_float64_conversion_precedes_subtraction(self):
        sample = np.zeros(_SAMPLE_SHAPE, dtype="<f4")
        sample[8, 0, 0, 0] = np.float32(2.0**-25)
        sample[9, 0, 0, 0] = np.float32(1.0)
        ids = ["precision"]
        expected = _expected(ids, [sample])
        motion, _ = audit_history(
            expected, _stream([_make_batch(ids, [sample])])
        )
        exact_mean = (1.0 - 2.0**-25) / 4096.0
        float32_mean = 1.0 / 4096.0
        self.assertAlmostEqual(float(motion[0]), exact_mean, places=15)
        self.assertNotAlmostEqual(float(motion[0]), float32_mean, places=14)

    def test_only_early_frames_change(self):
        original = _make_sample(0.125, 0.0625)
        changed = original.copy()
        changed[0].fill(np.float32(0.875))
        changed[7].fill(np.float32(0.9375))
        self.assertEqual(_tail_digest(original), _tail_digest(changed))
        ids = ["early"]
        expected = [(ids[0], _tail_digest(original))]

        motion_original, hashes_original = audit_history(
            expected, _stream([_make_batch(ids, [original])])
        )
        motion_changed, hashes_changed = audit_history(
            expected, _stream([_make_batch(ids, [changed])])
        )

        self.assertEqual(motion_original[0], motion_changed[0])
        self.assertNotEqual(hashes_original[0], hashes_changed[0])
        self.assertEqual(hashes_original, (_full_digest(original),))
        self.assertEqual(hashes_changed, (_full_digest(changed),))

    def test_inputs_are_not_modified(self):
        first_ids = ["immutable-0"]
        second_ids = ["immutable-1"]
        samples = [_make_sample(0.125, 0.0625), _make_sample(0.25, 0.0625)]
        first_x = _make_batch(first_ids, samples[:1])[1]
        second_x = _make_batch(second_ids, samples[1:])[1]
        expected = _expected(["immutable-0", "immutable-1"], samples)
        expected_before = list(expected)
        ids_before = [list(first_ids), list(second_ids)]
        x_before = [first_x.copy(), second_x.copy()]

        batches = [(first_ids, first_x), (second_ids, second_x)]
        audit_history(expected, _stream(batches))

        self.assertEqual(expected, expected_before)
        self.assertEqual([first_ids, second_ids], ids_before)
        np.testing.assert_array_equal(first_x, x_before[0])
        np.testing.assert_array_equal(second_x, x_before[1])

    def test_tail_frame_tampering_is_rejected(self):
        ids = ["tamper"]
        sample = _make_sample(0.125, 0.0625)
        expected = _expected(ids, [sample])
        private = (ids[0], expected[0][1])
        for frame in (8, 9):
            with self.subTest(frame=frame):
                x = _make_batch(ids, [sample])[1]
                x[0, frame, 0, 0, 0] = np.float32(0.0)
                self._assert_rejected(
                    expected,
                    _stream([(list(ids), x)]),
                    "tail_sha256",
                    private,
                )

    def test_identity_order_and_completeness(self):
        ids = ["id-a", "id-b", "id-c"]
        samples = [
            _make_sample(0.0, 0.0625),
            _make_sample(0.125, 0.0625),
            _make_sample(0.25, 0.0625),
        ]
        expected = _expected(ids, samples)
        private = tuple(ids) + tuple(digest for _, digest in expected)

        for count in range(3):
            with self.subTest(case="missing", count=count):
                batches = []
                if count:
                    batches.append(_make_batch(ids[:count], samples[:count]))
                self._assert_rejected(
                    expected, _stream(batches), "ids", private
                )

        empty_batch = ([], np.zeros((0, 10, 1, 64, 64), dtype="<f4"))
        with self.subTest(case="empty batch"):
            self._assert_rejected(
                expected, _stream([empty_batch]), "ids", private
            )

        extra_batch = _make_batch(
            ["id-d"], [_make_sample(0.375, 0.0625)]
        )
        with self.subTest(case="extra"):
            self._assert_rejected(
                expected,
                _stream([_make_batch(ids, samples), extra_batch]),
                "ids",
                private,
            )

        duplicate = _make_batch(["id-a", "id-a", "id-c"], samples)
        with self.subTest(case="duplicate"):
            self._assert_rejected(
                expected, _stream([duplicate]), "ids", private
            )

        reordered = _make_batch(["id-b", "id-a", "id-c"], samples)
        with self.subTest(case="reordered"):
            self._assert_rejected(
                expected, _stream([reordered]), "ids", private
            )

        unknown = _make_batch(["id-a", "id-x", "id-c"], samples)
        with self.subTest(case="wrong identity"):
            self._assert_rejected(
                expected, _stream([unknown]), "ids", private
            )

    def test_invalid_expected(self):
        good_tail = "0" * 64
        cases = [
            ("not a list", (("ok", good_tail),), "expected"),
            ("none", None, "expected"),
            (
                "list subclass",
                _ListSubclass([("ok", good_tail)]),
                "expected",
            ),
            ("empty list", [], "expected"),
            ("item not tuple", [["ok", good_tail]], "expected"),
            (
                "item tuple subclass",
                [_TupleSubclass(("ok", good_tail))],
                "expected",
            ),
            ("item short tuple", [("ok",)], "expected"),
            (
                "item long tuple",
                [("ok", good_tail, "extra")],
                "expected",
            ),
            ("clip not str", [(123, good_tail)], "clip_id"),
            (
                "clip str subclass",
                [(_StrSubclass("ok"), good_tail)],
                "clip_id",
            ),
            ("empty clip", [("", good_tail)], "clip_id"),
            ("blank clip", [("bad id", good_tail)], "clip_id"),
            ("newline clip", [("bad\nid", good_tail)], "clip_id"),
            (
                "duplicate clip",
                [("dup", good_tail), ("dup", "1" * 64)],
                "clip_id",
            ),
            ("tail none", [("ok", None)], "tail_sha256"),
            ("tail bytes", [("ok", b"0" * 64)], "tail_sha256"),
            (
                "tail str subclass",
                [("ok", _StrSubclass(good_tail))],
                "tail_sha256",
            ),
            ("tail short", [("ok", "0" * 63)], "tail_sha256"),
            ("tail long", [("ok", "0" * 65)], "tail_sha256"),
            ("tail uppercase", [("ok", "A" * 64)], "tail_sha256"),
            (
                "tail uppercase mixed",
                [("ok", "0" * 63 + "A")],
                "tail_sha256",
            ),
            ("tail nonhex", [("ok", "g" * 64)], "tail_sha256"),
            (
                "tail whitespace",
                [("ok", "0" * 63 + " ")],
                "tail_sha256",
            ),
        ]
        private = ("dup", "bad id", "bad\nid", good_tail)
        for label, expected, message in cases:
            with self.subTest(case=label):
                self._assert_rejected(
                    expected, _stream([]), message, private
                )

    def test_invalid_batches_and_ids(self):
        ids = ["type-0"]
        sample = _make_sample(0.125, 0.0625)
        expected = _expected(ids, [sample])
        valid_x = _make_batch(ids, [sample])[1]

        self._assert_rejected(expected, None, "batches")
        self._assert_rejected(expected, 123, "batches")

        cases = [
            ("batch list", _stream([[list(ids), valid_x]]), "batches"),
            ("batch short", _stream([(list(ids),)]), "batches"),
            (
                "batch long",
                _stream([(list(ids), valid_x, "extra")]),
                "batches",
            ),
            (
                "batch tuple subclass",
                _stream([_TupleSubclass((list(ids), valid_x))]),
                "batches",
            ),
            ("ids tuple", _stream([((ids[0],), valid_x)]), "ids"),
            (
                "ids list subclass",
                _stream([(_ListSubclass(ids), valid_x)]),
                "ids",
            ),
            (
                "ids empty",
                _stream([([], np.zeros((0, 10, 1, 64, 64), dtype="<f4"))]),
                "ids",
            ),
            ("ids element not str", _stream([([7], valid_x)]), "ids"),
            (
                "ids element str subclass",
                _stream([([_StrSubclass(ids[0])], valid_x)]),
                "ids",
            ),
            ("ids element empty", _stream([([""], valid_x)]), "ids"),
            ("x is none", _stream([(list(ids), None)]), "x"),
            ("x is list", _stream([(list(ids), [sample])]), "x"),
        ]
        for label, batches, message in cases:
            with self.subTest(case=label):
                self._assert_rejected(
                    expected, batches, message, private=("type-0",)
                )

    def test_iterator_failure_becomes_value_error(self):
        ids = ["failure-0"]
        sample = _make_sample(0.125, 0.0625)
        expected = _expected(ids, [sample])

        def exploding_batches():
            yield _make_batch(ids, [sample])
            raise RuntimeError("private-failure")

        self._assert_rejected(
            expected,
            exploding_batches(),
            "batches",
            private=("private-failure", ids[0]),
        )

    def test_invalid_x_dtype_shape_and_values(self):
        ids = ["x-0"]
        sample = _make_sample(0.125, 0.0625)
        expected = _expected(ids, [sample])
        valid_x = _make_batch(ids, [sample])[1]

        dtype_cases = [
            ("float64", valid_x.astype(np.float64)),
            ("big endian", valid_x.astype(">f4")),
            ("float16", valid_x.astype(np.float16)),
            ("int32", np.zeros((1, 10, 1, 64, 64), dtype=np.int32)),
        ]
        for label, x in dtype_cases:
            with self.subTest(case=label):
                self._assert_rejected(
                    expected, _stream([(list(ids), x)]), "x"
                )

        shape_cases = [
            ("20 frames", np.zeros((1, 20, 1, 64, 64), dtype="<f4")),
            ("batch size", np.zeros((2, 10, 1, 64, 64), dtype="<f4")),
            ("spatial", np.zeros((1, 10, 1, 64, 63), dtype="<f4")),
            ("missing channel", np.zeros((1, 10, 64, 64), dtype="<f4")),
        ]
        for label, x in shape_cases:
            with self.subTest(case=label):
                self._assert_rejected(
                    expected, _stream([(list(ids), x)]), "x"
                )

        for bad in (np.nan, np.inf, -np.inf, -0.125, 1.125):
            with self.subTest(case="value", bad=bad):
                x = valid_x.copy()
                x[0, 0, 0, 0, 0] = np.float32(bad)
                self._assert_rejected(
                    expected, _stream([(list(ids), x)]), "x"
                )

    def test_views_non_independent_and_noncontiguous_arrays(self):
        zero_sample = np.zeros(_SAMPLE_SHAPE, dtype="<f4")

        ids_one = ["x-view"]
        expected_one = _expected(ids_one, [zero_sample])

        base = np.zeros((2, 10, 1, 64, 64), dtype="<f4")
        contiguous_view = base[:1]
        self.assertTrue(contiguous_view.flags["C_CONTIGUOUS"])
        self.assertFalse(contiguous_view.flags["OWNDATA"])
        self._assert_rejected(
            expected_one,
            _stream([(list(ids_one), contiguous_view)]),
            "x",
        )

        strided_base = np.zeros((1, 10, 1, 64, 65), dtype="<f4")
        strided_view = strided_base[..., :64]
        self.assertFalse(strided_view.flags["C_CONTIGUOUS"])
        self._assert_rejected(
            expected_one,
            _stream([(list(ids_one), strided_view)]),
            "x",
        )

        ids_two = ["x-array-0", "x-array-1"]
        expected_two = _expected(ids_two, [zero_sample, zero_sample])

        broadcast = np.broadcast_to(
            np.zeros((1, 10, 1, 64, 64), dtype="<f4"),
            (2, 10, 1, 64, 64),
        )
        self.assertFalse(broadcast.flags["OWNDATA"])
        self._assert_rejected(
            expected_two,
            _stream([(list(ids_two), broadcast)]),
            "x",
        )

        fortran_array = np.zeros(
            (2, 10, 1, 64, 64), dtype="<f4", order="F"
        )
        self.assertTrue(fortran_array.flags["OWNDATA"])
        self.assertFalse(fortran_array.flags["C_CONTIGUOUS"])
        self._assert_rejected(
            expected_two,
            _stream([(list(ids_two), fortran_array)]),
            "x",
        )

        subclass_array = np.ndarray.__new__(
            _ArraySubclass, (1, 10, 1, 64, 64), dtype="<f4"
        )
        subclass_array.fill(0.0)
        self.assertIs(type(subclass_array), _ArraySubclass)
        self._assert_rejected(
            expected_one,
            _stream([(list(ids_one), subclass_array)]),
            "x",
        )


if __name__ == "__main__":
    unittest.main()
