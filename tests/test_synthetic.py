"""Engineering tests for the B1 deterministic synthetic video generators."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

from temporal_review.records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from temporal_review.rendering import (
    FRAME_PIXELS,
    IMAGE_SIZE,
    TOTAL_FRAMES,
    centroid_x,
)
from temporal_review.synthetic import (
    ACCELERATION_MAGNITUDE,
    ALL_TIMES,
    ASSIGNMENT_BUCKET_COUNT,
    ASSIGNMENT_BUCKET_RANGES,
    BASE_SEEDS,
    CENTROID_TOLERANCE,
    DATASET,
    FPS,
    FRAME_IDS,
    FUTURE_TIMES,
    GENERATOR_VERSION,
    HISTORY_TIMES,
    MAX_ASSIGNMENT_ATTEMPTS,
    MECHANISMS,
    ORIGIN,
    PREPROCESSING_VERSION,
    SPLIT_SIZES,
    SPLITS,
    TARGET_IDS,
    TRAINING_SEED,
    SyntheticError,
    assignment_bucket_for_group_key,
    build_full_split_rows,
    build_split_rows,
    derive_candidate_seed,
    derive_group_seed,
    generate_fixed_group,
    generate_group,
    group_fingerprint,
    group_trajectory_key,
    iter_groups,
    owner_split_for_group_key,
    recover_constant_acceleration,
    recover_constant_velocity,
    split_row_for_sample,
    trajectory_intersections_from_rows,
    trajectory_key_from_frames,
    trajectory_key_from_parameters,
    trajectory_key_from_positions,
    validate_cross_split_trajectories,
    validate_unique_content,
    verify_split_row_pixels,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot.toml"


def _general_groups(limit: int = 2) -> list:
    return [
        group
        for mechanism in MECHANISMS
        for split in SPLITS
        for group in iter_groups(mechanism, split, limit=limit)
    ]


def _samples(groups: list) -> list:
    return [sample for group in groups for sample in group.members]


def _rows_by_sample(rows: list[dict]) -> dict[str, dict]:
    return {row["sample_id"]: row for row in rows}


def _independent_frame_bytes(frame) -> bytes:
    return struct.pack(f"<{FRAME_PIXELS}f", *frame)


def _independent_hashes(sample) -> dict[str, str]:
    frames = [sample.frame(index) for index in range(TOTAL_FRAMES)]
    full = b"".join(_independent_frame_bytes(frame) for frame in frames)
    tail = b"".join(_independent_frame_bytes(frame) for frame in frames[8:10])
    target = b"".join(_independent_frame_bytes(frame) for frame in frames[10:20])
    return {
        "source_sha256": hashlib.sha256(full).hexdigest(),
        "protected_tail_sha256": hashlib.sha256(tail).hexdigest(),
        "target_sha256": hashlib.sha256(target).hexdigest(),
    }


def _max_centroid_error(sample) -> float:
    return max(
        abs(centroid_x(sample.frame(index)) - sample.positions[index])
        for index in range(TOTAL_FRAMES)
    )


def _luminance_totals(sample) -> list[float]:
    return [
        math.fsum(sample.frame(index))
        for index in range(TOTAL_FRAMES)
    ]


def _replace_row(
    rows: list[dict],
    *,
    split: str,
    sample_id: str,
    **updates,
) -> list[dict]:
    copied = copy.deepcopy(rows)
    for row in copied:
        if row["split"] == split and row["sample_id"] == sample_id:
            row.update(updates)
            return copied
    raise AssertionError(f"row not found for split={split!r}, sample={sample_id!r}")


class B1TestCase(unittest.TestCase):
    maxDiff = None

    def assertSyntheticError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(SyntheticError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def assertRecordError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(RecordError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def assertBoundarySafe(self, sample) -> None:
        radius = sample.appearance.radius
        self.assertGreaterEqual(min(sample.positions), float(radius))
        self.assertLessEqual(
            max(sample.positions),
            float(IMAGE_SIZE - 1 - radius),
        )
        self.assertGreaterEqual(sample.y, radius)
        self.assertLessEqual(sample.y, IMAGE_SIZE - 1 - radius)


class ContractTests(B1TestCase):
    def test_default_contract_constants_and_seed_separation(self) -> None:
        self.assertEqual(MECHANISMS, ("SYN-01", "SYN-02"))
        self.assertEqual(SPLITS, ("train", "dev", "pilot_check"))
        self.assertEqual(SPLIT_SIZES, {"train": 1024, "dev": 128, "pilot_check": 256})
        self.assertEqual(BASE_SEEDS, {"train": 1101, "dev": 1102, "pilot_check": 1103})
        self.assertEqual(TRAINING_SEED, 2024)
        self.assertNotIn(TRAINING_SEED, set(BASE_SEEDS.values()))
        self.assertEqual(DATASET, "synthetic_fixture")
        self.assertEqual(ORIGIN, 9)
        self.assertEqual(FRAME_IDS, tuple(range(10)))
        self.assertEqual(TARGET_IDS, tuple(range(10, 20)))
        self.assertEqual(HISTORY_TIMES, tuple(range(-9, 1)))
        self.assertEqual(FUTURE_TIMES, tuple(range(1, 11)))
        self.assertEqual(ACCELERATION_MAGNITUDE, 0.25)
        self.assertEqual(FPS, 1.0)
        self.assertEqual(GENERATOR_VERSION, "B1-v2")
        self.assertEqual(PREPROCESSING_VERSION, "B1-v1-direct-float32")
        self.assertEqual(ASSIGNMENT_BUCKET_COUNT, 1408)
        self.assertEqual(
            ASSIGNMENT_BUCKET_RANGES,
            {"train": (0, 1024), "dev": (1024, 1152), "pilot_check": (1152, 1408)},
        )
        self.assertGreater(MAX_ASSIGNMENT_ATTEMPTS, 0)

        seeds = {
            (mechanism, split): derive_group_seed(mechanism, split, 0)
            for mechanism in MECHANISMS
            for split in SPLITS
        }
        self.assertEqual(len(set(seeds.values())), 6)
        self.assertEqual(
            derive_group_seed("SYN-01", "train", 0),
            derive_group_seed("SYN-01", "train", 0),
        )
        self.assertNotEqual(
            derive_group_seed("SYN-01", "train", 0),
            derive_group_seed("SYN-01", "train", 1),
        )
        self.assertEqual(
            derive_candidate_seed("SYN-01", "train", 0, 0),
            derive_candidate_seed("SYN-01", "train", 0, 0),
        )
        self.assertNotEqual(
            derive_candidate_seed("SYN-01", "train", 0, 0),
            derive_candidate_seed("SYN-01", "train", 0, 1),
        )
        self.assertSyntheticError(
            "candidate_index",
            derive_candidate_seed,
            "SYN-01",
            "train",
            0,
            -1,
        )

    def test_invalid_mechanism_split_group_index_and_limit_are_rejected(self) -> None:
        for mechanism in ("SYN-03", "syn-01", "SYN-2", ""):
            with self.subTest(mechanism=mechanism):
                self.assertSyntheticError(
                    "mechanism",
                    generate_group,
                    mechanism,
                    "dev",
                    0,
                )

        for split in ("test", "formal", "validation", ""):
            with self.subTest(split=split):
                self.assertSyntheticError(
                    "split",
                    generate_group,
                    "SYN-01",
                    split,
                    0,
                )

        for index in (-1, SPLIT_SIZES["train"], True, 1.0, "0"):
            with self.subTest(group_index=index):
                self.assertSyntheticError(
                    "group_index",
                    generate_group,
                    "SYN-01",
                    "train",
                    index,
                )

        self.assertSyntheticError(
            "mechanism",
            generate_fixed_group,
            "SYN-03",
        )
        self.assertSyntheticError(
            "split",
            generate_fixed_group,
            "SYN-01",
            split="formal",
        )
        self.assertSyntheticError(
            "limit",
            lambda: list(iter_groups("SYN-01", "dev", limit=-1)),
        )
        self.assertSyntheticError(
            "limit",
            lambda: list(iter_groups("SYN-01", "dev", limit=True)),
        )

    def test_maximum_default_group_index_is_valid(self) -> None:
        for mechanism in MECHANISMS:
            for split in SPLITS:
                with self.subTest(mechanism=mechanism, split=split):
                    maximum = SPLIT_SIZES[split] - 1
                    group = generate_group(mechanism, split, maximum)
                    self.assertEqual(group.group_index, maximum)
                    self.assertEqual(group.split, split)
                    self.assertEqual(group.mechanism, mechanism)
                    self.assertEqual(
                        group.sample_count,
                        1 if mechanism == "SYN-01" else 2,
                    )


class FixedExampleTests(B1TestCase):
    def test_fixed_syn01_positions_and_pixel_only_recovery(self) -> None:
        group = generate_fixed_group("SYN-01")
        self.assertEqual(group.sample_count, 1)
        self.assertEqual(group.member_weights, (1.0,))
        self.assertIsNone(group.pair_id)
        self.assertTrue(group.fixed_example)
        sample = group.members[0]
        self.assertEqual(sample.group_id, group.group_id)
        self.assertEqual(sample.sample_id, "syn01-dev-fixed-s1")
        self.assertEqual(sample.source_id, "syn01-dev-fixed-s1-src")
        self.assertEqual(sample.shape, (TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(sample.dtype, "float32")
        self.assertEqual(sample.origin, 9)
        self.assertEqual(sample.frame_ids, FRAME_IDS)
        self.assertEqual(sample.target_ids, TARGET_IDS)
        self.assertEqual(sample.history_positions[-2:], (23.0, 24.0))
        self.assertEqual(
            sample.future_positions,
            tuple(float(value) for value in range(25, 35)),
        )
        self.assertEqual(sample.frame_count, 20)
        self.assertTrue(all(position.is_integer() for position in sample.positions))
        self.assertEqual(sample.parameters["x0"], 24)
        self.assertEqual(sample.parameters["velocity"], 1)
        self.assertEqual(sample.parameters["acceleration"], 0.0)
        self.assertEqual(
            sample.pixel_hashes().source_sha256,
            "67493425c836f9d525101b15388d6d6c0438617ece8a8661e22949e95aa76938",
        )
        self.assertBoundarySafe(sample)
        self.assertLessEqual(_max_centroid_error(sample), CENTROID_TOLERANCE)
        totals = _luminance_totals(sample)
        self.assertLessEqual(max(totals) - min(totals), CENTROID_TOLERANCE)

        recovery = recover_constant_velocity(sample.frames, sample.appearance)
        self.assertEqual(recovery.anchor_positions, (23.0, 24.0))
        self.assertEqual(recovery.velocity, 1.0)
        self.assertIsNone(recovery.acceleration)
        self.assertEqual(recovery.y, 32)
        self.assertEqual(recovery.positions, sample.future_positions)
        self.assertEqual(recovery.rendered_frames, sample.target)

    def test_fixed_syn02_positions_pairing_and_pixel_only_recovery(self) -> None:
        group = generate_fixed_group("SYN-02")
        self.assertEqual(group.sample_count, 2)
        self.assertEqual(group.member_weights, (0.5, 0.5))
        self.assertTrue(group.fixed_example)
        self.assertEqual(group.group_id, "syn02-dev-fixed")
        self.assertEqual(group.pair_id, "syn02-dev-fixed-pair")
        plus, minus = group.members
        self.assertEqual(plus.group_id, group.group_id)
        self.assertEqual(minus.group_id, group.group_id)
        self.assertEqual(plus.pair_id, group.pair_id)
        self.assertEqual(minus.pair_id, group.pair_id)
        self.assertNotEqual(plus.sample_id, minus.sample_id)
        self.assertNotEqual(plus.source_id, minus.source_id)
        self.assertEqual(plus.generator_seed, minus.generator_seed)
        self.assertEqual(plus.split, "dev")
        self.assertEqual(minus.split, "dev")
        self.assertBoundarySafe(plus)
        self.assertBoundarySafe(minus)
        self.assertLessEqual(_max_centroid_error(plus), CENTROID_TOLERANCE)
        self.assertLessEqual(_max_centroid_error(minus), CENTROID_TOLERANCE)
        plus_totals = _luminance_totals(plus)
        minus_totals = _luminance_totals(minus)
        self.assertLessEqual(
            max(plus_totals + minus_totals) - min(plus_totals + minus_totals),
            CENTROID_TOLERANCE,
        )

        plus_positions = dict(zip(ALL_TIMES, plus.positions))
        minus_positions = dict(zip(ALL_TIMES, minus.positions))
        for member_positions in (plus_positions, minus_positions):
            self.assertEqual(member_positions[-1], 30.0)
            self.assertEqual(member_positions[0], 31.0)
        self.assertEqual(plus_positions[-2], 29.25)
        self.assertEqual(minus_positions[-2], 28.75)
        self.assertEqual(plus_positions[1], 32.25)
        self.assertEqual(minus_positions[1], 31.75)
        self.assertEqual(plus.history_positions[-2:], minus.history_positions[-2:])
        self.assertEqual(
            plus.pixel_hashes().source_sha256,
            "967fcd31cb1866612163fdf157675435ab182af6f7b4c14c8b4e426f60e326e7",
        )
        self.assertEqual(
            minus.pixel_hashes().source_sha256,
            "853963de5127e79f9f9821a9c0f7714700bb4b758dda2818685d6a0f4ae6b594",
        )

        for field in ("x0", "y", "appearance", "final_step_velocity"):
            self.assertEqual(
                plus.parameters[field],
                minus.parameters[field],
            )
        self.assertEqual(plus.parameters["acceleration"], 0.25)
        self.assertEqual(minus.parameters["acceleration"], -0.25)

        self.assertEqual(plus.short_history, minus.short_history)
        self.assertEqual(plus.frame(8), minus.frame(8))
        self.assertEqual(plus.frame(9), minus.frame(9))
        self.assertTrue(
            any(plus.frame(index) != minus.frame(index) for index in range(8))
        )
        self.assertNotEqual(plus.target, minus.target)

        plus_recovery = recover_constant_acceleration(plus.frames, plus.appearance)
        minus_recovery = recover_constant_acceleration(minus.frames, minus.appearance)
        self.assertEqual(plus_recovery.anchor_positions, (29.25, 30.0, 31.0))
        self.assertEqual(minus_recovery.anchor_positions, (28.75, 30.0, 31.0))
        self.assertEqual(plus_recovery.velocity, 1.0)
        self.assertEqual(minus_recovery.velocity, 1.0)
        self.assertEqual(plus_recovery.acceleration, 0.25)
        self.assertEqual(minus_recovery.acceleration, -0.25)
        self.assertEqual(plus_recovery.positions, plus.future_positions)
        self.assertEqual(minus_recovery.positions, minus.future_positions)
        self.assertEqual(plus_recovery.rendered_frames, plus.target)
        self.assertEqual(minus_recovery.rendered_frames, minus.target)
        self.assertEqual(plus_recovery.y, 32)
        self.assertEqual(minus_recovery.y, 32)
        self.assertEqual(plus_recovery.y_centroid, 32.0)
        self.assertEqual(minus_recovery.y_centroid, 32.0)

    def test_two_frame_ambiguity_and_three_frame_recovery(self) -> None:
        plus, minus = generate_fixed_group("SYN-02").members
        self.assertEqual(plus.short_history, minus.short_history)

        two_plus = recover_constant_velocity(plus.frames, plus.appearance)
        two_minus = recover_constant_velocity(minus.frames, minus.appearance)
        self.assertEqual(two_plus.anchor_positions, two_minus.anchor_positions)
        self.assertEqual(two_plus.positions, two_minus.positions)
        self.assertEqual(two_plus.velocity, two_minus.velocity)
        self.assertEqual(two_plus.rendered_frames, two_minus.rendered_frames)
        self.assertNotEqual(plus.target, minus.target)

        three_plus = recover_constant_acceleration(plus.frames, plus.appearance)
        three_minus = recover_constant_acceleration(minus.frames, minus.appearance)
        self.assertEqual(three_plus.acceleration, 0.25)
        self.assertEqual(three_minus.acceleration, -0.25)
        self.assertEqual(three_plus.rendered_frames, plus.target)
        self.assertEqual(three_minus.rendered_frames, minus.target)

    def test_fixed_groups_produce_valid_a4_rows(self) -> None:
        rows = [
            split_row_for_sample(sample)
            for mechanism in MECHANISMS
            for sample in generate_fixed_group(mechanism).members
        ]
        self.assertEqual(len(rows), 3)
        validate_unique_content(rows)
        validate_split_manifest(rows)
        self.assertEqual(len({row["group_id"] for row in rows}), 2)


class GeneralGenerationTests(B1TestCase):
    def test_counts_pairing_variety_boundaries_and_pixel_recovery(self) -> None:
        groups = _general_groups(limit=2)
        samples = _samples(groups)
        self.assertEqual(len(groups), 12)
        self.assertEqual(len(samples), 18)
        self.assertEqual(len({group.group_id for group in groups}), 12)
        self.assertEqual(len({sample.sample_id for sample in samples}), 18)
        self.assertEqual(len({sample.source_id for sample in samples}), 18)
        self.assertEqual(
            len({sample.pixel_hashes().source_sha256 for sample in samples}),
            18,
        )
        self.assertEqual(
            Counter(sample.mechanism for sample in samples),
            {"SYN-01": 6, "SYN-02": 12},
        )
        counts = Counter((group.mechanism, group.split) for group in groups)
        for mechanism in MECHANISMS:
            for split in SPLITS:
                self.assertEqual(counts[(mechanism, split)], 2)

        for group in groups:
            with self.subTest(group=group.group_id):
                expected_count = 1 if group.mechanism == "SYN-01" else 2
                self.assertEqual(group.sample_count, expected_count)
                self.assertEqual(
                    group.member_weights,
                    (1.0,) if group.mechanism == "SYN-01" else (0.5, 0.5),
                )
                self.assertEqual(sum(group.member_weights), 1.0)
                self.assertFalse(group.fixed_example)
                if group.mechanism == "SYN-01":
                    self.assertIsNone(group.pair_id)
                else:
                    self.assertIsNotNone(group.pair_id)
                for sample in group.members:
                    self.assertEqual(sample.group_id, group.group_id)
                    self.assertEqual(sample.pair_id, group.pair_id)
                    self.assertEqual(sample.generator_seed, group.generator_seed)
                    self.assertEqual(sample.group_index, group.group_index)
                    self.assertFalse(sample.fixed_example)
                    self.assertBoundarySafe(sample)
                    self.assertLessEqual(
                        _max_centroid_error(sample),
                        CENTROID_TOLERANCE,
                    )
                    totals = _luminance_totals(sample)
                    self.assertLessEqual(
                        max(totals) - min(totals),
                        CENTROID_TOLERANCE,
                    )
                    self.assertEqual(len(sample.positions), 20)
                    if group.mechanism == "SYN-01":
                        self.assertTrue(
                            all(
                                float(position).is_integer()
                                for position in sample.positions
                            )
                        )
                    if group.mechanism == "SYN-01":
                        recovery = recover_constant_velocity(
                            sample.frames,
                            sample.appearance,
                        )
                        self.assertEqual(recovery.positions, sample.future_positions)
                        self.assertEqual(recovery.rendered_frames, sample.target)
                        self.assertEqual(
                            recovery.velocity,
                            float(sample.parameters["velocity"]),
                        )
                    else:
                        recovery = recover_constant_acceleration(
                            sample.frames,
                            sample.appearance,
                        )
                        expected_acceleration = sample.parameters["acceleration"]
                        self.assertEqual(
                            recovery.acceleration,
                            expected_acceleration,
                        )
                        self.assertEqual(
                            recovery.velocity,
                            float(sample.parameters["final_step_velocity"]),
                        )
                        self.assertEqual(recovery.positions, sample.future_positions)
                        self.assertEqual(recovery.rendered_frames, sample.target)

                if group.mechanism == "SYN-02":
                    first, second = group.members
                    self.assertEqual(first.short_history, second.short_history)
                    self.assertTrue(
                        any(
                            first.frame(index) != second.frame(index)
                            for index in range(8)
                        )
                    )
                    self.assertNotEqual(first.target, second.target)
                    for field in ("x0", "y", "appearance", "final_step_velocity"):
                        self.assertEqual(first.parameters[field], second.parameters[field])
                    self.assertEqual(
                        sorted(
                            [
                                first.parameters["acceleration"],
                                second.parameters["acceleration"],
                            ]
                        ),
                        [-ACCELERATION_MAGNITUDE, ACCELERATION_MAGNITUDE],
                    )

        for mechanism in MECHANISMS:
            mechanism_groups = [group for group in groups if group.mechanism == mechanism]
            x0s = {group.parameters["x0"] for group in mechanism_groups}
            ys = {group.parameters["y"] for group in mechanism_groups}
            appearances = {
                tuple(sorted(group.parameters["appearance"].items()))
                for group in mechanism_groups
            }
            velocity_key = "velocity" if mechanism == "SYN-01" else "final_step_velocity"
            velocities = {group.parameters[velocity_key] for group in mechanism_groups}
            self.assertGreater(len(x0s), 1)
            self.assertGreater(len(ys), 1)
            self.assertGreater(len(appearances), 1)
            self.assertGreater(len(velocities), 1)
            self.assertTrue(any(value < 0 for value in velocities))
            self.assertTrue(any(value > 0 for value in velocities))
            if mechanism == "SYN-01":
                self.assertTrue(all(type(value) is int for value in x0s))
                self.assertTrue(all(type(value) is int for value in velocities))
            else:
                self.assertTrue(
                    any(not float(value).is_integer() for value in x0s)
                    or any(not float(value).is_integer() for value in velocities)
                )

        rows = [split_row_for_sample(sample) for sample in samples]
        validate_unique_content(rows)
        validate_split_manifest(rows)

    def test_limit_is_a_prefix_and_generation_order_is_stable(self) -> None:
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                groups_two = list(iter_groups(mechanism, "dev", limit=2))
                groups_three = list(iter_groups(mechanism, "dev", limit=3))
                self.assertEqual(
                    [group_fingerprint(group) for group in groups_three[:2]],
                    [group_fingerprint(group) for group in groups_two],
                )
                reversed_groups = [
                    generate_group(mechanism, "dev", index) for index in (1, 0)
                ]
                self.assertEqual(
                    [group_fingerprint(group) for group in reversed_groups],
                    [group_fingerprint(group) for group in reversed(groups_two)],
                )
                for direct, iterated in zip(reversed_groups, reversed(groups_two)):
                    for direct_sample, iterated_sample in zip(
                        direct.members,
                        iterated.members,
                    ):
                        self.assertEqual(direct_sample.frames, iterated_sample.frames)

    def test_batch_and_whole_split_rows_match(self) -> None:
        for mechanism in MECHANISMS:
            with self.subTest(mechanism=mechanism):
                whole = build_split_rows(mechanism, "dev", limit=3)
                first_two = build_split_rows(mechanism, "dev", limit=2)
                third_group = generate_group(mechanism, "dev", 2)
                third_rows = [
                    split_row_for_sample(sample)
                    for sample in third_group.members
                ]
                self.assertEqual(whole, first_two + third_rows)

    def test_separate_processes_and_hash_seeds_reproduce_a_group(self) -> None:
        group = generate_group("SYN-02", "dev", 1)
        expected = json.loads(json.dumps(group_fingerprint(group), sort_keys=True))
        script = (
            "import json\n"
            "from temporal_review.synthetic import generate_group, group_fingerprint\n"
            "print(json.dumps(group_fingerprint(generate_group('SYN-02', 'dev', 1)), "
            "sort_keys=True, separators=(',', ':')))\n"
        )
        outputs = []
        for hash_seed in ("1", "987654"):
            environment = os.environ.copy()
            environment["PYTHONHASHSEED"] = hash_seed
            completed = subprocess.run(
                [sys.executable, "-B", "-c", script],
                cwd=REPO_ROOT,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(completed.stderr, "")
            outputs.append(json.loads(completed.stdout))
        self.assertEqual(outputs[0], expected)
        self.assertEqual(outputs[1], expected)
        direct = generate_group("SYN-02", "dev", 1)
        self.assertEqual(group.members[0].frames, direct.members[0].frames)
        self.assertEqual(group.members[1].frames, direct.members[1].frames)

    def test_pixel_shape_dtype_windows_and_no_future_leakage(self) -> None:
        sample = generate_group("SYN-01", "train", 0).members[0]
        self.assertEqual(sample.frames.typecode, "f")
        self.assertEqual(sample.shape, (TOTAL_FRAMES, 1, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(sample.dtype, "float32")
        self.assertEqual(sample.frame_count, 20)
        self.assertEqual(len(sample.frames), TOTAL_FRAMES * FRAME_PIXELS)
        self.assertTrue(
            all(
                math.isfinite(value) and 0.0 <= value <= 1.0
                for value in sample.frames
            )
        )
        self.assertEqual(len(sample.frame(0)), FRAME_PIXELS)
        self.assertEqual(len(sample.frame(19)), FRAME_PIXELS)
        self.assertEqual(sample.frame(9), sample.long_history[-FRAME_PIXELS:])
        self.assertEqual(sample.short_history, sample.frame(8) + sample.frame(9))
        self.assertEqual(
            sample.short_history,
            sample.long_history[-2 * FRAME_PIXELS :],
        )
        self.assertEqual(sample.long_history + sample.target, sample.frames)
        self.assertEqual(sample.long_history, sample.frames[: 10 * FRAME_PIXELS])
        self.assertEqual(sample.target, sample.frames[10 * FRAME_PIXELS :])
        self.assertEqual(sample.history_positions, sample.positions[:10])
        self.assertEqual(sample.future_positions, sample.positions[10:])
        self.assertEqual(len(sample.short_history), 2 * FRAME_PIXELS)
        self.assertEqual(len(sample.target), 10 * FRAME_PIXELS)
        self.assertSyntheticError(
            "frame_index",
            sample.frame,
            20,
        )
        self.assertSyntheticError(
            "frame_index",
            sample.frame,
            -1,
        )


class TrajectoryOwnershipTests(B1TestCase):
    def _rows_for(self, rows: list[dict], mechanism: str) -> dict[str, list[dict]]:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if row["parameters"]["mechanism"] == mechanism:
                grouped[row["split"]].append(row)
        return grouped

    def test_member_keys_pixels_parameters_owner_and_candidate_metadata(self) -> None:
        groups = _general_groups(limit=2)
        for group in groups:
            self.assertIsNotNone(group.group_index)
            member_keys = []
            for sample in group.members:
                key = trajectory_key_from_positions(sample.positions, sample.y)
                self.assertEqual(len(key), 20)
                self.assertEqual(key, sample.trajectory_key)
                self.assertEqual(
                    key,
                    trajectory_key_from_parameters(sample.parameters),
                )
                self.assertEqual(key, trajectory_key_from_frames(sample.frames))
                self.assertEqual(
                    sample.parameters["trajectory_quarter_units"],
                    [list(pair) for pair in key],
                )
                self.assertEqual(
                    sample.parameters["trajectory_units"],
                    "quarter_pixel",
                )
                self.assertEqual(
                    sample.parameters["base_seed"],
                    BASE_SEEDS[group.split],
                )
                self.assertEqual(
                    sample.parameters["group_seed"],
                    group.generator_seed,
                )
                self.assertEqual(
                    sample.parameters["group_seed"],
                    sample.generator_seed,
                )
                self.assertEqual(
                    sample.parameters["group_seed"],
                    derive_group_seed(
                        group.mechanism,
                        group.split,
                        group.group_index,
                    ),
                )
                candidate_index = sample.parameters["candidate_index"]
                self.assertIsInstance(candidate_index, int)
                self.assertGreaterEqual(candidate_index, 0)
                self.assertLess(candidate_index, MAX_ASSIGNMENT_ATTEMPTS)
                self.assertEqual(
                    sample.parameters["candidate_seed"],
                    derive_candidate_seed(
                        group.mechanism,
                        group.split,
                        group.group_index,
                        candidate_index,
                    ),
                )
                for x_units, y_units in key:
                    self.assertEqual(type(x_units), int)
                    self.assertEqual(type(y_units), int)
                    self.assertGreaterEqual(x_units, 0)
                    self.assertLessEqual(x_units, 4 * (IMAGE_SIZE - 1))
                    self.assertEqual(y_units, sample.y * 4)
                member_keys.append(key)

            self.assertEqual(group.trajectory_key, tuple(sorted(member_keys)))
            self.assertEqual(
                group.trajectory_key,
                group_trajectory_key(member_keys),
            )
            self.assertEqual(
                owner_split_for_group_key(group.trajectory_key),
                group.split,
            )
            bucket = assignment_bucket_for_group_key(group.trajectory_key)
            self.assertGreaterEqual(bucket, 0)
            self.assertLess(bucket, ASSIGNMENT_BUCKET_COUNT)
            self.assertEqual(
                group.parameters["candidate_index"],
                group.members[0].parameters["candidate_index"],
            )
            self.assertEqual(
                group.parameters["candidate_seed"],
                group.members[0].parameters["candidate_seed"],
            )

    def test_build_full_split_rows_invokes_cross_split_trajectory_check(self) -> None:
        zero = {
            mechanism: {
                "train/dev": 0,
                "train/pilot_check": 0,
                "dev/pilot_check": 0,
            }
            for mechanism in MECHANISMS
        }
        with mock.patch(
            "temporal_review.synthetic.validate_cross_split_trajectories",
            wraps=validate_cross_split_trajectories,
        ) as checker:
            rows = build_full_split_rows(limit=1)
            checker.assert_called_once()
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({row["group_id"] for row in rows}), 6)
        self.assertEqual(
            trajectory_intersections_from_rows(rows),
            zero,
        )

    def test_cross_split_same_trajectory_is_rejected_despite_different_surface(self) -> None:
        rows = build_full_split_rows(limit=2)
        by_split = self._rows_for(rows, "SYN-01")
        pair = None
        for train_row in by_split["train"]:
            for dev_row in by_split["dev"]:
                if (
                    train_row["parameters"]["appearance"]
                    != dev_row["parameters"]["appearance"]
                    and train_row["source_sha256"] != dev_row["source_sha256"]
                ):
                    pair = (train_row, dev_row)
                    break
            if pair is not None:
                break
        self.assertIsNotNone(pair)
        train_row, dev_row = pair
        for field in ("sample_id", "source_id", "group_id"):
            self.assertNotEqual(train_row[field], dev_row[field])
        self.assertNotEqual(train_row["source_sha256"], dev_row["source_sha256"])
        self.assertNotEqual(
            train_row["parameters"]["appearance"],
            dev_row["parameters"]["appearance"],
        )

        bad_rows = copy.deepcopy(rows)
        bad_dev = next(
            row
            for row in bad_rows
            if row["sample_id"] == dev_row["sample_id"]
        )
        for field in (
            "x0",
            "y",
            "velocity",
            "acceleration",
            "trajectory_quarter_units",
        ):
            bad_dev["parameters"][field] = copy.deepcopy(
                train_row["parameters"][field]
            )
        self.assertEqual(
            trajectory_key_from_parameters(bad_dev["parameters"]),
            trajectory_key_from_parameters(train_row["parameters"]),
        )
        validate_split_manifest(bad_rows)
        intersections = trajectory_intersections_from_rows(bad_rows)
        self.assertGreaterEqual(intersections["SYN-01"]["train/dev"], 1)
        self.assertSyntheticError(
            "trajectory",
            validate_cross_split_trajectories,
            bad_rows,
        )

    def test_same_speed_different_trajectory_and_internal_duplicates(self) -> None:
        rows = build_full_split_rows(limit=2)
        by_split = self._rows_for(rows, "SYN-01")
        pair = None
        for train_row in by_split["train"]:
            for dev_row in by_split["dev"]:
                if (
                    train_row["parameters"]["velocity"]
                    == dev_row["parameters"]["velocity"]
                    and trajectory_key_from_parameters(train_row["parameters"])
                    != trajectory_key_from_parameters(dev_row["parameters"])
                ):
                    pair = (train_row, dev_row)
                    break
            if pair is not None:
                break
        self.assertIsNotNone(pair)
        train_row, dev_row = pair
        self.assertEqual(
            train_row["parameters"]["velocity"],
            dev_row["parameters"]["velocity"],
        )
        self.assertNotEqual(
            trajectory_key_from_parameters(train_row["parameters"]),
            trajectory_key_from_parameters(dev_row["parameters"]),
        )
        validate_cross_split_trajectories([train_row, dev_row])

        train_rows = by_split["train"]
        self.assertGreaterEqual(len(train_rows), 2)
        source_row = train_rows[0]
        target_row = train_rows[1]
        internal = copy.deepcopy(rows)
        internal_target = next(
            row
            for row in internal
            if row["sample_id"] == target_row["sample_id"]
        )
        for field in (
            "x0",
            "y",
            "velocity",
            "acceleration",
            "trajectory_quarter_units",
        ):
            internal_target["parameters"][field] = copy.deepcopy(
                source_row["parameters"][field]
            )
        validate_split_manifest(internal)
        validate_cross_split_trajectories(internal)

    def test_reported_v1_cross_split_pair_is_no_longer_a_shared_2d_trajectory(self) -> None:
        train_sample = generate_group("SYN-01", "train", 33).members[0]
        pilot_sample = generate_group("SYN-01", "pilot_check", 137).members[0]
        self.assertNotEqual(
            (train_sample.positions, train_sample.y),
            (pilot_sample.positions, pilot_sample.y),
        )
        self.assertNotEqual(
            train_sample.trajectory_key,
            pilot_sample.trajectory_key,
        )
        self.assertEqual(
            owner_split_for_group_key((train_sample.trajectory_key,)),
            "train",
        )
        self.assertEqual(
            owner_split_for_group_key((pilot_sample.trajectory_key,)),
            "pilot_check",
        )

    def test_allocation_retry_failure_is_bounded_and_clear(self) -> None:
        with (
            mock.patch(
                "temporal_review.synthetic.owner_split_for_group_key",
                return_value="train",
            ),
            mock.patch(
                "temporal_review.synthetic.MAX_ASSIGNMENT_ATTEMPTS",
                3,
            ),
        ):
            error = self.assertSyntheticError(
                "allocation",
                generate_group,
                "SYN-01",
                "dev",
                0,
            )
        self.assertIn("3 deterministic candidates", error.message)


class A4ManifestTests(B1TestCase):
    def test_a4_rows_match_independent_pixel_hashes_and_metadata(self) -> None:
        groups = _general_groups(limit=2)
        rows = build_full_split_rows(limit=2)
        rows_by_sample = _rows_by_sample(rows)
        self.assertEqual(len(rows), 18)
        for group in groups:
            for sample in group.members:
                with self.subTest(sample=sample.sample_id):
                    independent = _independent_hashes(sample)
                    hashes = sample.pixel_hashes()
                    self.assertEqual(hashes.as_dict(), independent)
                    row = rows_by_sample[sample.sample_id]
                    for field in (
                        "source_sha256",
                        "protected_tail_sha256",
                        "target_sha256",
                    ):
                        self.assertEqual(row[field], independent[field])
                    self.assertEqual(
                        verify_split_row_pixels(sample, row),
                        hashes,
                    )
                    self.assertEqual(row["dataset"], DATASET)
                    self.assertEqual(row["split"], sample.split)
                    self.assertEqual(row["source_id"], sample.source_id)
                    self.assertIsNone(row["subject_id"])
                    self.assertEqual(row["group_id"], sample.group_id)
                    self.assertEqual(row["sample_id"], sample.sample_id)
                    self.assertEqual(row["origin"], ORIGIN)
                    self.assertEqual(row["frame_ids"], list(FRAME_IDS))
                    self.assertEqual(row["target_ids"], list(TARGET_IDS))
                    self.assertEqual(row["fps"], FPS)
                    self.assertEqual(
                        row["preprocessing_version"],
                        PREPROCESSING_VERSION,
                    )
                    self.assertEqual(row["pair_id"], sample.pair_id)
                    self.assertEqual(row["generator_seed"], sample.generator_seed)
                    self.assertEqual(row["generator_version"], GENERATOR_VERSION)
                    self.assertEqual(row["parameters"], sample.parameters)

    def test_temp_root_roundtrip_writes_once_reads_back_and_refuses_overwrite(self) -> None:
        rows = build_full_split_rows(limit=2)
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({row["group_id"] for row in rows}), 12)
        self.assertEqual(
            {row["split"] for row in rows},
            set(SPLITS),
        )
        with tempfile.TemporaryDirectory(prefix="b1-a4-") as temporary:
            root = Path(temporary)
            path = write_split_manifest(rows, CONFIG_PATH, root)
            self.assertEqual(path.name, "split.jsonl")
            self.assertTrue(path.is_file())
            self.assertEqual(read_split_manifest(CONFIG_PATH, root), rows)
            read_back = read_split_manifest(CONFIG_PATH, root)
            validate_split_manifest(read_back)
            validate_unique_content(read_back)
            files = [
                item.relative_to(root).as_posix()
                for item in root.rglob("*")
                if item.is_file()
            ]
            self.assertEqual(files, ["data/derived/split.jsonl"])
            with self.assertRaises(RecordError) as caught:
                write_split_manifest(rows, CONFIG_PATH, root)
            self.assertEqual(caught.exception.field, "path")

    def test_a4_rejects_misaligned_frame_and_target_ids(self) -> None:
        rows = build_full_split_rows(limit=2)
        row = rows[0]
        validate_split_manifest([row])
        bad_target = copy.deepcopy(row)
        bad_target["target_ids"] = list(range(11, 21))
        self.assertRecordError(
            "target_ids",
            validate_split_manifest,
            [bad_target],
        )
        bad_frames = copy.deepcopy(row)
        bad_frames["frame_ids"] = list(range(1, 11))
        self.assertRecordError(
            "frame_ids",
            validate_split_manifest,
            [bad_frames],
        )

    def test_a4_rejects_cross_split_duplicates(self) -> None:
        rows = build_full_split_rows(limit=2)
        by_split: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_split[row["split"]].append(row)
        train_row = by_split["train"][0]
        dev_row = by_split["dev"][0]
        self.assertNotEqual(train_row["group_id"], dev_row["group_id"])
        self.assertNotEqual(train_row["source_id"], dev_row["source_id"])
        self.assertNotEqual(train_row["source_sha256"], dev_row["source_sha256"])

        duplicate_group = _replace_row(
            rows,
            split="train",
            sample_id=train_row["sample_id"],
            group_id=dev_row["group_id"],
        )
        self.assertRecordError(
            "group_id",
            validate_split_manifest,
            duplicate_group,
        )
        duplicate_source = _replace_row(
            rows,
            split="dev",
            sample_id=dev_row["sample_id"],
            source_id=train_row["source_id"],
            origin=19,
            frame_ids=list(range(10, 20)),
            target_ids=list(range(20, 30)),
        )
        self.assertRecordError(
            "source_id",
            validate_split_manifest,
            duplicate_source,
        )
        duplicate_content = _replace_row(
            rows,
            split="train",
            sample_id=train_row["sample_id"],
            source_sha256=dev_row["source_sha256"],
        )
        self.assertRecordError(
            "source_sha256",
            validate_split_manifest,
            duplicate_content,
        )

    def test_tampered_frame_and_hash_fields_are_detected(self) -> None:
        sample = generate_group("SYN-02", "dev", 0).members[0]
        row = split_row_for_sample(sample)
        verify_split_row_pixels(sample, row)

        original = sample.frames[0]
        replacement = 0.5 if original != 0.5 else 0.25
        sample.frames[0] = replacement
        self.assertNotEqual(sample.frames[0], original)
        self.assertSyntheticError(
            "source_sha256",
            verify_split_row_pixels,
            sample,
            row,
        )

        fresh = generate_group("SYN-01", "dev", 0).members[0]
        fresh_row = split_row_for_sample(fresh)
        for field in (
            "source_sha256",
            "protected_tail_sha256",
            "target_sha256",
        ):
            with self.subTest(field=field):
                corrupted = copy.deepcopy(fresh_row)
                corrupted[field] = "0" * 64
                self.assertSyntheticError(
                    field,
                    verify_split_row_pixels,
                    fresh,
                    corrupted,
                )

    def test_unique_content_check_rejects_duplicate_pixels_even_with_distinct_ids(self) -> None:
        groups = _general_groups(limit=1)
        sample = groups[0].members[0]
        other = groups[1].members[0]
        rows = [split_row_for_sample(sample), split_row_for_sample(other)]
        self.assertNotEqual(rows[0]["sample_id"], rows[1]["sample_id"])
        validate_unique_content(rows)
        rows[1]["source_sha256"] = rows[0]["source_sha256"]
        self.assertSyntheticError(
            "source_sha256",
            validate_unique_content,
            rows,
        )

    def test_cli_small_sample_and_roundtrip_commands(self) -> None:
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "3"
        sample_command = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "temporal_review.synthetic",
                "--split",
                "dev",
                "--limit",
                "2",
            ],
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sample_command.returncode, 0, sample_command.stderr)
        self.assertEqual(sample_command.stderr, "")
        self.assertIn(
            "SYN-01 generated split=dev groups=2 samples=2",
            sample_command.stdout,
        )
        self.assertIn(
            "SYN-02 generated split=dev groups=2 samples=4",
            sample_command.stdout,
        )

        roundtrip_command = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "temporal_review.synthetic",
                "--roundtrip",
                "--limit",
                "2",
            ],
            cwd=REPO_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(roundtrip_command.returncode, 0, roundtrip_command.stderr)
        self.assertEqual(roundtrip_command.stderr, "")
        self.assertIn(
            "roundtrip_ok rows=18 groups=12 samples=18 splits=3 mechanisms=2",
            roundtrip_command.stdout,
        )


if __name__ == "__main__":
    unittest.main()
