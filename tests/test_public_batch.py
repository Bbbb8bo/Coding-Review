"""Unit tests for D1 public double-window batching."""

import unittest

import torch

from temporal_review.public_batch import iter_batches, shuffle_prefix, split_windows


BASE_PERMUTATIONS = (
    (1, 0, 2, 3, 4, 5, 6, 7),
    (0, 2, 1, 3, 4, 5, 6, 7),
    (0, 1, 3, 2, 4, 5, 6, 7),
    (0, 1, 2, 4, 3, 5, 6, 7),
    (0, 1, 2, 3, 5, 4, 6, 7),
)


def make_frames(batch_size, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(
        (batch_size, 20, 1, 64, 64), generator=generator, dtype=torch.float32
    )


def make_marked_frames(batch_size):
    total = batch_size * 20
    values = torch.arange(total, dtype=torch.float32) / float(total)
    values = values.reshape(batch_size, 20, 1, 1, 1)
    return values.expand(batch_size, 20, 1, 64, 64).contiguous()


def make_permutations(batch_size):
    rows = []
    for b in range(batch_size):
        order = [(i + b) % len(BASE_PERMUTATIONS) for i in range(len(BASE_PERMUTATIONS))]
        rows.append([BASE_PERMUTATIONS[i] for i in order])
    return torch.tensor(rows, dtype=torch.int64)


def assert_bitwise_equal(test_case, left, right):
    test_case.assertEqual(tuple(left.shape), tuple(right.shape))
    left_bits = left.contiguous().view(torch.int32)
    right_bits = right.contiguous().view(torch.int32)
    test_case.assertTrue(torch.equal(left_bits, right_bits))


class SplitWindowsTests(unittest.TestCase):
    def test_shapes_values_order_and_contiguity(self):
        frames = make_frames(3, seed=1)
        original = frames.clone()
        ids = ["sample-a", "sample-b", "sample-c"]

        result = split_windows(frames, ids)

        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 4)
        out_ids, x10, x2, y = result
        self.assertEqual(out_ids, ("sample-a", "sample-b", "sample-c"))
        self.assertIsInstance(out_ids, tuple)
        self.assertEqual(tuple(x10.shape), (3, 10, 1, 64, 64))
        self.assertEqual(tuple(x2.shape), (3, 2, 1, 64, 64))
        self.assertEqual(tuple(y.shape), (3, 10, 1, 64, 64))
        for tensor in (x10, x2, y):
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device, frames.device)
            self.assertTrue(tensor.is_contiguous())
        self.assertTrue(torch.equal(x10, frames[:, 0:10]))
        self.assertTrue(torch.equal(x2, frames[:, 8:10]))
        self.assertTrue(torch.equal(y, frames[:, 10:20]))
        self.assertTrue(torch.equal(frames, original))

    def test_frame_by_frame_indexing_and_cross_sample_isolation(self):
        frames = make_marked_frames(3)

        out_ids, x10, x2, y = split_windows(frames, ("s0", "s1", "s2"))

        self.assertEqual(out_ids, ("s0", "s1", "s2"))
        self.assertTrue(torch.equal(x10, frames[:, 0:10]))
        self.assertTrue(torch.equal(x2, frames[:, 8:10]))
        self.assertTrue(torch.equal(y, frames[:, 10:20]))
        x10_snapshot = x10.clone()
        x2_snapshot = x2.clone()
        y_snapshot = y.clone()
        frames_snapshot = frames.clone()

        x10[1].fill_(0.0)

        self.assertTrue(torch.equal(x10[0], x10_snapshot[0]))
        self.assertTrue(torch.equal(x10[2], x10_snapshot[2]))
        self.assertTrue(torch.equal(x2, x2_snapshot))
        self.assertTrue(torch.equal(y, y_snapshot))
        self.assertTrue(torch.equal(frames, frames_snapshot))

    def test_outputs_are_independent_copies(self):
        frames = make_frames(2, seed=3)
        frames_original = frames.clone()
        ids = ["a", "b"]

        _, x10, x2, y = split_windows(frames, ids)
        self.assertNotEqual(x10.data_ptr(), frames.data_ptr())
        self.assertNotEqual(x2.data_ptr(), frames.data_ptr())
        self.assertNotEqual(y.data_ptr(), frames.data_ptr())
        self.assertNotEqual(x10.data_ptr(), x2.data_ptr())
        self.assertNotEqual(x10.data_ptr(), y.data_ptr())
        self.assertNotEqual(x2.data_ptr(), y.data_ptr())

        saved_x10 = x10.clone()
        saved_x2 = x2.clone()
        saved_y = y.clone()
        x10.zero_()
        self.assertTrue(torch.equal(x2, saved_x2))
        self.assertTrue(torch.equal(y, saved_y))
        self.assertTrue(torch.equal(frames, frames_original))

        _, x10, x2, y = split_windows(frames, ids)
        x2.zero_()
        self.assertTrue(torch.equal(x10, saved_x10))
        self.assertTrue(torch.equal(y, saved_y))
        self.assertTrue(torch.equal(frames, frames_original))

        _, x10, x2, y = split_windows(frames, ids)
        y.zero_()
        self.assertTrue(torch.equal(x10, saved_x10))
        self.assertTrue(torch.equal(x2, saved_x2))
        self.assertTrue(torch.equal(frames, frames_original))

        frames_after = frames.clone()
        _, x10, x2, y = split_windows(frames_after, ids)
        saved_x10 = x10.clone()
        saved_x2 = x2.clone()
        saved_y = y.clone()
        frames_after.zero_()
        self.assertTrue(torch.equal(x10, saved_x10))
        self.assertTrue(torch.equal(x2, saved_x2))
        self.assertTrue(torch.equal(y, saved_y))

    def test_static_frames(self):
        frames = torch.full((2, 20, 1, 64, 64), 0.25, dtype=torch.float32)

        _, x10, x2, y = split_windows(frames, ["s0", "s1"])

        for tensor, length in ((x10, 10), (x2, 2), (y, 10)):
            self.assertEqual(tuple(tensor.shape), (2, length, 1, 64, 64))
            self.assertTrue(torch.equal(tensor, torch.full_like(tensor, 0.25)))

    def test_deterministic_and_preserves_rng_state(self):
        frames = make_frames(2, seed=8)
        ids = ["a", "b"]

        torch.manual_seed(2025)
        expected_next = torch.rand(6)
        torch.manual_seed(2025)
        first = split_windows(frames, ids)
        second = split_windows(frames, ids)
        actual_next = torch.rand(6)

        self.assertTrue(torch.equal(expected_next, actual_next))
        self.assertEqual(first[0], second[0])
        for left, right in zip(first[1:], second[1:]):
            self.assertTrue(torch.equal(left, right))

    def test_invalid_frames(self):
        base = torch.zeros((2, 20, 1, 64, 64), dtype=torch.float32)
        valid_ids = ["a", "b"]
        invalid_cases = [
            ("not_tensor", [0.0], ["a"]),
            ("none", None, ["a"]),
            ("float64", base.to(torch.float64), valid_ids),
            ("float16", base.to(torch.float16), valid_ids),
            ("int64", base.to(torch.int64), valid_ids),
            ("ndim4", torch.zeros((20, 1, 64, 64)), ["a"]),
            ("ndim6", torch.zeros((1, 2, 20, 1, 64, 64)), ["a"]),
            ("frames19", torch.zeros((2, 19, 1, 64, 64)), valid_ids),
            ("frames21", torch.zeros((2, 21, 1, 64, 64)), valid_ids),
            ("channel3", torch.zeros((2, 20, 3, 64, 64)), valid_ids),
            ("height63", torch.zeros((2, 20, 1, 63, 64)), valid_ids),
            ("width65", torch.zeros((2, 20, 1, 64, 65)), valid_ids),
            ("empty_batch", torch.zeros((0, 20, 1, 64, 64)), []),
        ]
        nan_frames = base.clone()
        nan_frames[0, 0, 0, 0, 0] = float("nan")
        inf_frames = base.clone()
        inf_frames[0, 0, 0, 0, 0] = float("inf")
        neg_inf_frames = base.clone()
        neg_inf_frames[0, 0, 0, 0, 0] = float("-inf")
        low_frames = base.clone()
        low_frames[0, 0, 0, 0, 0] = -0.001
        high_frames = base.clone()
        high_frames[0, 0, 0, 0, 0] = 1.001
        invalid_cases.extend(
            [
                ("nan", nan_frames, valid_ids),
                ("inf", inf_frames, valid_ids),
                ("neg_inf", neg_inf_frames, valid_ids),
                ("below_zero", low_frames, valid_ids),
                ("above_one", high_frames, valid_ids),
            ]
        )

        for name, frames, ids in invalid_cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    split_windows(frames, ids)

    def test_invalid_sample_ids(self):
        frames = make_frames(2, seed=2)
        invalid_cases = [
            ("string", "ab"),
            ("none", None),
            ("set", {"a", "b"}),
            ("dict", {"a": 1, "b": 2}),
            ("too_short", ["a"]),
            ("too_long", ["a", "b", "c"]),
            ("empty", []),
            ("non_str_int", [1, "b"]),
            ("non_str_none", [None, "b"]),
            ("non_str_bytes", [b"a", "b"]),
            ("empty_string", ["", "b"]),
            ("leading_space", [" a", "b"]),
            ("trailing_space", ["a ", "b"]),
            ("only_space", ["   ", "b"]),
            ("leading_tab", ["\ta", "b"]),
            ("trailing_newline", ["a\n", "b"]),
            ("duplicate", ["a", "a"]),
        ]

        for name, ids in invalid_cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    split_windows(frames, ids)


class ShufflePrefixTests(unittest.TestCase):
    def test_reorders_only_prefix_and_preserves_tail_bitwise(self):
        x10 = make_frames(2, seed=4)[:, :10].contiguous()
        perms = make_permutations(2)
        x10_original = x10.clone()
        perms_original = perms.clone()

        out = shuffle_prefix(x10, perms)

        self.assertEqual(tuple(out.shape), (2, 5, 10, 1, 64, 64))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.device, x10.device)
        self.assertTrue(out.is_contiguous())
        self.assertTrue(torch.equal(x10, x10_original))
        self.assertTrue(torch.equal(perms, perms_original))
        for b in range(2):
            for k in range(5):
                self.assertTrue(torch.equal(out[b, k, :8], x10[b, perms[b, k]]))
                self.assertTrue(torch.equal(out[b, k, 8:], x10[b, 8:]))
                assert_bitwise_equal(self, out[b, k, 8:], x10[b, 8:])

    def test_cross_sample_isolation_and_shared_permutations(self):
        x10 = make_frames(3, seed=6)[:, :10].contiguous()
        perms = make_permutations(3)
        x10_original = x10.clone()

        out = shuffle_prefix(x10, perms)

        for b in range(3):
            for k in range(5):
                self.assertTrue(torch.equal(out[b, k, :8], x10[b, perms[b, k]]))
                self.assertTrue(torch.equal(out[b, k, 8:], x10[b, 8:]))
        self.assertTrue(torch.equal(x10, x10_original))

        shared_perms = perms[0].unsqueeze(0).expand(3, 5, 8).contiguous()
        shared_out = shuffle_prefix(x10, shared_perms)
        self.assertEqual(tuple(shared_out.shape), (3, 5, 10, 1, 64, 64))
        for b in range(3):
            for k in range(5):
                self.assertTrue(
                    torch.equal(shared_out[b, k, :8], x10[b, perms[0, k]])
                )
                self.assertTrue(torch.equal(shared_out[b, k, 8:], x10[b, 8:]))

        snapshot = out.clone()
        out[1].fill_(0.0)
        self.assertTrue(torch.equal(out[0], snapshot[0]))
        self.assertTrue(torch.equal(out[2], snapshot[2]))
        self.assertTrue(torch.equal(x10, x10_original))

    def test_static_frames_bitwise_stability(self):
        static = torch.full((2, 10, 1, 64, 64), 0.375, dtype=torch.float32)
        perms = make_permutations(2)

        out = shuffle_prefix(static, perms)

        expected = static.unsqueeze(1).expand_as(out)
        assert_bitwise_equal(self, out, expected)

        generator = torch.Generator().manual_seed(77)
        one_frame = torch.rand((1, 1, 1, 64, 64), generator=generator, dtype=torch.float32)
        repeated = one_frame.expand(2, 10, 1, 64, 64).contiguous()
        repeated_out = shuffle_prefix(repeated, perms)
        repeated_expected = repeated.unsqueeze(1).expand_as(repeated_out)
        assert_bitwise_equal(self, repeated_out, repeated_expected)

    def test_deterministic_and_preserves_rng_state(self):
        x10 = make_frames(2, seed=7)[:, :10].contiguous()
        perms = make_permutations(2)

        torch.manual_seed(99)
        expected_next = torch.rand(4)
        torch.manual_seed(99)
        first = shuffle_prefix(x10, perms)
        second = shuffle_prefix(x10, perms)
        actual_next = torch.rand(4)

        self.assertTrue(torch.equal(expected_next, actual_next))
        self.assertTrue(torch.equal(first, second))

    def test_invalid_x10(self):
        base = torch.zeros((2, 10, 1, 64, 64), dtype=torch.float32)
        perms = make_permutations(2)
        invalid_cases = [
            ("not_tensor", [0.0], perms),
            ("none", None, perms),
            ("float64", base.to(torch.float64), perms),
            ("float16", base.to(torch.float16), perms),
            ("int32", base.to(torch.int32), perms),
            ("ndim4", torch.zeros((10, 1, 64, 64)), perms),
            ("frames9", torch.zeros((2, 9, 1, 64, 64)), perms),
            ("frames11", torch.zeros((2, 11, 1, 64, 64)), perms),
            ("channel2", torch.zeros((2, 10, 2, 64, 64)), perms),
            ("height65", torch.zeros((2, 10, 1, 65, 64)), perms),
            ("width63", torch.zeros((2, 10, 1, 64, 63)), perms),
            (
                "empty_batch",
                torch.zeros((0, 10, 1, 64, 64)),
                torch.zeros((0, 5, 8), dtype=torch.int64),
            ),
        ]
        nan_input = base.clone()
        nan_input[0, 0, 0, 0, 0] = float("nan")
        inf_input = base.clone()
        inf_input[0, 0, 0, 0, 0] = float("inf")
        low_input = base.clone()
        low_input[0, 0, 0, 0, 0] = -0.001
        high_input = base.clone()
        high_input[0, 0, 0, 0, 0] = 1.001
        invalid_cases.extend(
            [
                ("nan", nan_input, perms),
                ("inf", inf_input, perms),
                ("below_zero", low_input, perms),
                ("above_one", high_input, perms),
            ]
        )

        for name, x10, input_perms in invalid_cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    shuffle_prefix(x10, input_perms)

    def test_invalid_permutations(self):
        x10 = make_frames(2, seed=9)[:, :10].contiguous()
        valid = make_permutations(2)
        high_value = valid.clone()
        high_value[1, 4, 7] = 8
        low_value = valid.clone()
        low_value[1, 4, 0] = -1
        duplicate_entries = valid.clone()
        duplicate_entries[1, 2] = torch.tensor(
            [0, 0, 1, 2, 3, 4, 5, 6], dtype=torch.int64
        )
        identity = valid.clone()
        identity[0, 0] = torch.arange(8, dtype=torch.int64)
        duplicate_permutation = valid.clone()
        duplicate_permutation[1, 4] = duplicate_permutation[1, 0].clone()
        cases = [
            ("not_tensor", [[list(range(8))] * 5] * 2),
            ("none", None),
            ("int32", valid.to(torch.int32)),
            ("float32", valid.to(torch.float32)),
            ("bool", torch.zeros((2, 5, 8), dtype=torch.bool)),
            ("batch_mismatch_small", make_permutations(1)),
            ("batch_mismatch_large", make_permutations(3)),
            ("four_permutations", valid[:, :4, :].contiguous()),
            (
                "six_permutations",
                torch.cat((valid, valid[:, :1, :]), dim=1).contiguous(),
            ),
            ("length7", valid[:, :, :7].contiguous()),
            (
                "length9",
                torch.cat((valid, valid[:, :, :1]), dim=2).contiguous(),
            ),
            ("ndim2", valid.reshape(2, 40)),
            ("value_too_high", high_value),
            ("value_negative", low_value),
            ("duplicate_entries", duplicate_entries),
            ("identity", identity),
            ("duplicate_permutation", duplicate_permutation),
            (
                "device_mismatch",
                torch.empty((2, 5, 8), dtype=torch.int64, device="meta"),
            ),
        ]

        for name, perms in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    shuffle_prefix(x10, perms)


class IterBatchesTests(unittest.TestCase):
    def test_five_samples_in_two_two_one_batches(self):
        frames = make_frames(5, seed=12)
        ids = ["s0", "s1", "s2", "s3", "s4"]

        batches = list(iter_batches(frames, ids, 2))

        self.assertEqual(len(batches), 3)
        self.assertEqual([len(batch[0]) for batch in batches], [2, 2, 1])
        bounds = [(0, 2), (2, 4), (4, 5)]
        collected_ids = []
        for batch, (start, end) in zip(batches, bounds):
            out_ids, x10, x2, y = batch
            size = end - start
            self.assertIsInstance(batch, tuple)
            self.assertIsInstance(out_ids, tuple)
            self.assertEqual(out_ids, tuple(ids[start:end]))
            self.assertEqual(tuple(x10.shape), (size, 10, 1, 64, 64))
            self.assertEqual(tuple(x2.shape), (size, 2, 1, 64, 64))
            self.assertEqual(tuple(y.shape), (size, 10, 1, 64, 64))
            for tensor in (x10, x2, y):
                self.assertTrue(tensor.is_contiguous())
            self.assertTrue(torch.equal(x10, frames[start:end, 0:10]))
            self.assertTrue(torch.equal(x2, frames[start:end, 8:10]))
            self.assertTrue(torch.equal(y, frames[start:end, 10:20]))
            collected_ids.extend(out_ids)
        self.assertEqual(tuple(collected_ids), tuple(ids))

        single = list(iter_batches(frames, tuple(ids), 10))
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0][0], tuple(ids))
        self.assertTrue(torch.equal(single[0][1], frames[:, 0:10]))
        self.assertTrue(torch.equal(single[0][2], frames[:, 8:10]))
        self.assertTrue(torch.equal(single[0][3], frames[:, 10:20]))

    def test_returns_iterator_and_is_deterministic(self):
        frames = make_frames(3, seed=17)
        ids = ["a", "b", "c"]

        iterator = iter_batches(frames, ids, 2)
        self.assertTrue(hasattr(iterator, "__next__"))
        first = list(iterator)
        second = list(iter_batches(frames, ids, 2))

        self.assertEqual(len(first), len(second))
        for left_batch, right_batch in zip(first, second):
            self.assertEqual(left_batch[0], right_batch[0])
            for left, right in zip(left_batch[1:], right_batch[1:]):
                self.assertTrue(torch.equal(left, right))

    def test_cross_batch_duplicate_ids_rejected(self):
        frames = make_frames(3, seed=13)
        with self.assertRaises(ValueError):
            list(iter_batches(frames, ["a", "b", "a"], 2))

        frames_five = make_frames(5, seed=14)
        with self.assertRaises(ValueError):
            list(iter_batches(frames_five, ["a", "b", "c", "d", "a"], 3))

    def test_invalid_batch_size(self):
        frames = make_frames(2, seed=15)
        ids = ["a", "b"]
        for value in (0, -1, -5, 1.0, 2.5, True, False, "2", None, torch.tensor(2)):
            with self.subTest(batch_size=value):
                with self.assertRaises(ValueError):
                    list(iter_batches(frames, ids, value))

    def test_invalid_inputs(self):
        frames = make_frames(2, seed=16)
        ids = ["a", "b"]
        bad_frames = [
            ("not_tensor", None),
            ("float64", frames.to(torch.float64)),
            ("float16", frames.to(torch.float16)),
            ("bad_ndim", torch.zeros((2, 20, 1, 64))),
            ("bad_frames", torch.zeros((2, 19, 1, 64, 64))),
            ("bad_size", torch.zeros((2, 20, 1, 63, 64))),
            ("empty_batch", torch.zeros((0, 20, 1, 64, 64))),
        ]
        for name, bad in bad_frames:
            use_ids = [] if name == "empty_batch" else ids
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    list(iter_batches(bad, use_ids, 1))

        nan_frames = frames.clone()
        nan_frames[0, 0, 0, 0, 0] = float("nan")
        inf_frames = frames.clone()
        inf_frames[0, 0, 0, 0, 0] = float("inf")
        low_frames = frames.clone()
        low_frames[0, 0, 0, 0, 0] = -0.1
        high_frames = frames.clone()
        high_frames[0, 0, 0, 0, 0] = 1.1
        for name, bad in (
            ("nan", nan_frames),
            ("inf", inf_frames),
            ("below_zero", low_frames),
            ("above_one", high_frames),
        ):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    list(iter_batches(bad, ids, 1))

        bad_ids_cases = [
            ("not_sequence", "ab"),
            ("none", None),
            ("too_short", ["a"]),
            ("too_long", ["a", "b", "c"]),
            ("empty_item", ["", "b"]),
            ("leading_space", [" a", "b"]),
            ("trailing_space", ["a ", "b"]),
            ("duplicate", ["a", "a"]),
            ("non_str", ["a", 2]),
        ]
        for name, bad_ids in bad_ids_cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    list(iter_batches(frames, bad_ids, 1))


if __name__ == "__main__":
    unittest.main()
