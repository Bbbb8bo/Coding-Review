"""Engineering tests for the B2 SYN-03 occlusion-pair generator."""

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
from array import array
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from unittest import mock

from temporal_review.occlusion import (
    FIXED_APPEARANCE,
    FIXED_MASK_LEFT,
    FIXED_MASK_RIGHT,
    FIXED_SPEED,
    FIXED_X_CENTER,
    FIXED_Y,
    GENERATOR_VERSION,
    MECHANISM,
    OBJECT_RADIUS,
    OBJECT_WIDTH,
    OCCLUSION_VALUE,
    PREPROCESSING_VERSION,
    SYN03_SPEEDS,
    OcclusionError,
    OcclusionMask,
    apply_occlusion,
    build_combined_split_rows,
    build_full_split_rows,
    build_split_rows,
    cross_mechanism_trajectory_overlap,
    derive_candidate_seed,
    derive_group_seed,
    generate_fixed_group,
    generate_group,
    group_fingerprint,
    iter_groups,
    split_row_for_sample,
    trajectory_intersections_from_rows,
    trajectory_key_from_parameters,
    trajectory_key_from_unoccluded_frames,
    validate_cross_split_trajectories,
    validate_occlusion_pairs,
    verify_split_row_pixels,
)
from temporal_review.plot_occlusion import (
    SELECTED_TIMES,
    build_fixed_comparison_svg,
    main as plot_main,
)
from temporal_review.records import (
    RecordError,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)
from temporal_review.rendering import FRAME_PIXELS, IMAGE_SIZE, TOTAL_FRAMES
from temporal_review.synthetic import (
    BASE_SEEDS,
    DATASET,
    ORIGIN,
    SPLIT_SIZES,
    SPLITS,
    TARGET_IDS,
    build_full_split_rows as b1_build_full_split_rows,
    owner_split_for_group_key,
    validate_unique_content,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "pilot.toml"


def _groups(limit: int = 2) -> list:
    return [
        group
        for split in SPLITS
        for group in iter_groups(split, limit=limit)
    ]


def _samples(limit: int = 2) -> list:
    return [sample for group in _groups(limit) for sample in group.members]


def _rows_by_split(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["split"]].append(row)
    return grouped


def _independent_frame_bytes(frame) -> bytes:
    return struct.pack(f"<{FRAME_PIXELS}f", *frame)


def _independent_hashes_from_frames(frames) -> dict[str, str]:
    frame_bytes = [_independent_frame_bytes(frame) for frame in frames]
    return {
        "source_sha256": hashlib.sha256(b"".join(frame_bytes)).hexdigest(),
        "protected_tail_sha256": hashlib.sha256(
            b"".join(frame_bytes[8:10])
        ).hexdigest(),
        "target_sha256": hashlib.sha256(
            b"".join(frame_bytes[10:20])
        ).hexdigest(),
    }


def _independent_sample_hashes(sample) -> dict[str, str]:
    return _independent_hashes_from_frames(
        [sample.frame(index) for index in range(TOTAL_FRAMES)]
    )


def _visible_columns(frame) -> set[int]:
    return {
        index % IMAGE_SIZE
        for index, value in enumerate(frame)
        if value > OCCLUSION_VALUE + 1e-5
    }


def _mirror_frame(frame, center: int) -> tuple[float, ...]:
    center = int(center)
    mirrored: list[float] = []
    for row in range(IMAGE_SIZE):
        for column in range(IMAGE_SIZE):
            source = 2 * center - column
            mirrored.append(
                frame[row * IMAGE_SIZE + source]
                if 0 <= source < IMAGE_SIZE
                else 0.0
            )
    return tuple(mirrored)


def _copy_trajectory_fields(source: dict, target: dict) -> None:
    for field_name in (
        "x_center",
        "speed",
        "direction",
        "y",
        "trajectory_quarter_units",
    ):
        target["parameters"][field_name] = copy.deepcopy(
            source["parameters"][field_name]
        )


class B2TestCase(unittest.TestCase):
    maxDiff = None

    def assertOcclusionError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(OcclusionError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def assertRecordError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(RecordError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception


class ContractTests(B2TestCase):
    def test_default_contract_constants_versions_and_seeds(self) -> None:
        self.assertEqual(MECHANISM, "SYN-03")
        self.assertEqual(GENERATOR_VERSION, "B2-v1")
        self.assertEqual(PREPROCESSING_VERSION, "B2-v1-occlusion-direct-float32")
        self.assertEqual(DATASET, "synthetic_fixture")
        self.assertEqual(SPLITS, ("train", "dev", "pilot_check"))
        self.assertEqual(SPLIT_SIZES, {"train": 1024, "dev": 128, "pilot_check": 256})
        self.assertEqual(BASE_SEEDS, {"train": 1101, "dev": 1102, "pilot_check": 1103})
        self.assertEqual(OBJECT_RADIUS, 2)
        self.assertEqual(OBJECT_WIDTH, 5)
        self.assertEqual(OCCLUSION_VALUE, 0.5)
        self.assertEqual(FIXED_X_CENTER, 32)
        self.assertEqual(FIXED_SPEED, 2.0)
        self.assertEqual(FIXED_Y, 32)
        self.assertEqual(FIXED_MASK_LEFT, 28)
        self.assertEqual(FIXED_MASK_RIGHT, 36)
        self.assertEqual(FIXED_APPEARANCE.radius, 2)
        self.assertEqual(FIXED_APPEARANCE.shape, "square")
        self.assertEqual(FIXED_APPEARANCE.intensity, 1.0)

        self.assertTrue(all(speed > 0.0 for speed in SYN03_SPEEDS))
        self.assertTrue(
            all(abs(speed * 4.0 - round(speed * 4.0)) < 1e-9 for speed in SYN03_SPEEDS)
        )
        self.assertTrue(all(speed != int(speed) for speed in SYN03_SPEEDS))
        self.assertNotIn(1.0, SYN03_SPEEDS)
        self.assertNotIn(2.0, SYN03_SPEEDS)

        self.assertEqual(
            derive_group_seed("dev", 1),
            derive_group_seed("dev", 1),
        )
        self.assertNotEqual(
            derive_group_seed("dev", 1),
            derive_group_seed("dev", 2),
        )
        self.assertNotEqual(
            derive_group_seed("dev", 1),
            derive_group_seed("train", 1),
        )
        self.assertEqual(
            derive_candidate_seed("dev", 1, 0),
            derive_candidate_seed("dev", 1, 0),
        )
        self.assertNotEqual(
            derive_candidate_seed("dev", 1, 0),
            derive_candidate_seed("dev", 1, 1),
        )

    def test_invalid_split_group_index_limit_and_candidate(self) -> None:
        for split in ("test", "formal", "", "train "):
            with self.subTest(split=split):
                self.assertOcclusionError(
                    "split",
                    generate_group,
                    split,
                    0,
                )
                self.assertOcclusionError(
                    "split",
                    build_split_rows,
                    split,
                    limit=1,
                )
        for group_index in (-1, SPLIT_SIZES["dev"], True, 1.0):
            with self.subTest(group_index=group_index):
                self.assertOcclusionError(
                    "group_index",
                    generate_group,
                    "dev",
                    group_index,
                )
        for limit in (-1, True, 1.0):
            with self.subTest(limit=limit):
                self.assertOcclusionError(
                    "limit",
                    build_split_rows,
                    "dev",
                    limit=limit,
                )
        self.assertOcclusionError(
            "candidate_index",
            derive_candidate_seed,
            "dev",
            0,
            -1,
        )

    def test_fixed_example_is_not_in_default_iterators(self) -> None:
        fixed = generate_fixed_group()
        self.assertTrue(fixed.fixed_example)
        self.assertEqual(fixed.group_index, None)
        self.assertEqual(fixed.group_id, "syn03-dev-fixed")
        groups = _groups(limit=2)
        self.assertTrue(all(not group.fixed_example for group in groups))
        self.assertTrue(all(group.group_index is not None for group in groups))
        self.assertNotIn(fixed.group_id, {group.group_id for group in groups})

    def test_allocation_retry_failure_is_bounded_and_clear(self) -> None:
        with (
            mock.patch(
                "temporal_review.occlusion.owner_split_for_group_key",
                return_value="train",
            ),
            mock.patch(
                "temporal_review.occlusion.MAX_ASSIGNMENT_ATTEMPTS",
                3,
            ),
        ):
            error = self.assertOcclusionError(
                "allocation",
                generate_group,
                "dev",
                0,
            )
        self.assertIn("3 deterministic candidates", error.message)


class FixedExampleTests(B2TestCase):
    def test_fixed_geometry_object_width_and_occlusion_timeline(self) -> None:
        fixed = generate_fixed_group()
        self.assertEqual(fixed.x_center, 32.0)
        self.assertEqual(fixed.speed, 2.0)
        self.assertEqual(fixed.y, 32)
        self.assertEqual(fixed.appearance, FIXED_APPEARANCE)
        self.assertEqual(fixed.mask.left, 28)
        self.assertEqual(fixed.mask.right, 36)
        self.assertEqual(fixed.mask.top, 0)
        self.assertEqual(fixed.mask.bottom, 63)
        self.assertEqual(fixed.mask.value, 0.5)
        plus, minus = fixed.members
        self.assertEqual(plus.positions[0], 14.0)
        self.assertEqual(plus.positions[9], 32.0)
        self.assertEqual(plus.positions[10], 34.0)
        self.assertEqual(plus.positions[-1], 52.0)
        self.assertEqual(minus.positions[0], 50.0)
        self.assertEqual(minus.positions[9], 32.0)
        self.assertEqual(minus.positions[10], 30.0)
        self.assertEqual(minus.positions[-1], 12.0)

        for member in fixed.members:
            self.assertEqual(_visible_columns(member.frame(9)), set())
            self.assertEqual(_visible_columns(member.frame(8)), set())
            self.assertEqual(_visible_columns(member.frame(10)), set())
            self.assertEqual(len(_visible_columns(member.frame(0))), 5)
            self.assertTrue(_visible_columns(member.frame(11)))
            self.assertTrue(_visible_columns(member.frame(19)))

        for time in (-1, 0):
            frame_index = 9 + time
            self.assertEqual(plus.frame(frame_index), minus.frame(frame_index))
            frame = plus.frame(frame_index)
            for row in range(IMAGE_SIZE):
                for column in range(IMAGE_SIZE):
                    expected = (
                        OCCLUSION_VALUE
                        if 28 <= column <= 36
                        else 0.0
                    )
                    self.assertEqual(frame[row * IMAGE_SIZE + column], expected)
        self.assertEqual(plus.frame(10), minus.frame(10))
        self.assertNotEqual(plus.frame(7), minus.frame(7))
        self.assertNotEqual(plus.frame(11), minus.frame(11))
        self.assertNotEqual(plus.frame(0), minus.frame(0))
        self.assertNotEqual(plus.frame(19), minus.frame(19))
        self.assertEqual(
            sorted(_visible_columns(plus.frame(0))),
            list(range(12, 17)),
        )
        self.assertEqual(
            sorted(_visible_columns(minus.frame(0))),
            list(range(48, 53)),
        )

    def test_fixed_symmetry_and_unoccluded_audit_reference(self) -> None:
        fixed = generate_fixed_group()
        plus, minus = fixed.members
        for time in SELECTED_TIMES:
            frame_index = 9 + time
            self.assertEqual(
                tuple(plus.frame(frame_index)),
                _mirror_frame(minus.frame(frame_index), fixed.x_center),
            )
        self.assertEqual(
            _visible_columns(plus.frame(8)),
            set(),
        )
        self.assertNotEqual(plus.frame(7), minus.frame(7))
        self.assertNotEqual(plus.unoccluded_frame(8), minus.unoccluded_frame(8))
        self.assertNotEqual(plus.frame(8), plus.unoccluded_frame(8))
        self.assertTrue(_visible_columns(plus.frame(0)))
        self.assertEqual(plus.frame(8), plus.frame(9))

    def test_fixed_a4_row_uses_observed_pixels_not_unoccluded_frames(self) -> None:
        fixed = generate_fixed_group()
        sample = fixed.members[0]
        row = split_row_for_sample(sample)
        validate_split_manifest([row])
        observed = _independent_sample_hashes(sample)
        unoccluded_frames = [
            sample.unoccluded_frame(index) for index in range(TOTAL_FRAMES)
        ]
        unoccluded = _independent_hashes_from_frames(unoccluded_frames)
        for name in ("source_sha256", "protected_tail_sha256", "target_sha256"):
            self.assertEqual(row[name], observed[name])
            self.assertNotEqual(row[name], unoccluded[name])
        self.assertEqual(row["generator_version"], GENERATOR_VERSION)
        self.assertEqual(row["preprocessing_version"], PREPROCESSING_VERSION)
        self.assertEqual(row["frame_ids"], list(range(10)))
        self.assertEqual(row["target_ids"], list(TARGET_IDS))
        self.assertEqual(row["parameters"]["model_feature_policy"], "observed_pixels_only")
        self.assertEqual(row["parameters"]["target_policy"], "occluded_observation")
        self.assertEqual(row["parameters"]["occlusion"]["left"], 28)
        self.assertEqual(row["parameters"]["occlusion"]["right"], 36)
        self.assertEqual(sample.long_history, sample.frames[: 10 * FRAME_PIXELS])
        self.assertEqual(
            sample.short_history,
            sample.frames[8 * FRAME_PIXELS : 10 * FRAME_PIXELS],
        )
        self.assertEqual(sample.target, sample.frames[10 * FRAME_PIXELS :])
        self.assertNotEqual(sample.long_history, sample.unoccluded_long_history)
        self.assertEqual(
            verify_split_row_pixels(sample, row).source_sha256,
            row["source_sha256"],
        )


class GeneralGenerationTests(B2TestCase):
    def test_counts_pairing_style_shared_mask_and_direction(self) -> None:
        groups = _groups(limit=2)
        self.assertEqual(len(groups), 6)
        self.assertEqual(len(_samples(limit=2)), 12)
        directions = Counter()
        for group in groups:
            self.assertEqual(group.mechanism, MECHANISM)
            self.assertEqual(group.sample_count, 2)
            self.assertEqual(group.members[0].member_weight, 0.5)
            self.assertEqual(group.members[1].member_weight, 0.5)
            self.assertNotEqual(group.members[0].sample_id, group.members[1].sample_id)
            self.assertNotEqual(group.members[0].source_id, group.members[1].source_id)
            self.assertEqual(group.members[0].group_id, group.members[1].group_id)
            self.assertEqual(group.members[0].pair_id, group.members[1].pair_id)
            self.assertTrue(group.pair_id)
            for sample in group.members:
                self.assertEqual(sample.dataset, DATASET)
                self.assertEqual(sample.origin, ORIGIN)
                self.assertEqual(sample.mask, group.mask)
                self.assertEqual(sample.appearance, group.appearance)
                self.assertEqual(sample.background, group.background)
                self.assertEqual(sample.y, group.y)
                self.assertEqual(sample.split, group.split)
                directions[sample.parameters["direction"]] += 1
                self.assertEqual(
                    sample.frame_ids,
                    tuple(range(10)),
                )
            self.assertEqual(directions[1], directions[-1])
            self.assertEqual(
                {sample.parameters["direction"] for sample in group.members},
                {-1, 1},
            )
            for left_position, right_position in zip(
                group.members[0].positions,
                group.members[1].positions,
            ):
                self.assertAlmostEqual(
                    left_position + right_position,
                    2.0 * group.x_center,
                    places=9,
                )
        self.assertGreater(len({group.speed for group in groups}), 1)
        self.assertGreater(len({group.x_center for group in groups}), 1)
        self.assertGreater(len({group.mask for group in groups}), 1)
        self.assertGreater(len({group.appearance for group in groups}), 1)

    def test_hidden_endpoints_and_future_reappearance(self) -> None:
        for group in _groups(limit=2):
            plus, minus = group.members
            for time in (-1, 0, 1):
                frame_index = 9 + time
                self.assertEqual(plus.frame(frame_index), minus.frame(frame_index))
                self.assertLessEqual(max(plus.frame(frame_index)), OCCLUSION_VALUE)
                self.assertLessEqual(max(minus.frame(frame_index)), OCCLUSION_VALUE)
            self.assertNotEqual(plus.unoccluded_frame(8), minus.unoccluded_frame(8))
            self.assertEqual(plus.unoccluded_frame(9), minus.unoccluded_frame(9))
            self.assertNotEqual(plus.frame(8), plus.unoccluded_frame(8))
            self.assertNotEqual(plus.frame(0), minus.frame(0))
            self.assertNotEqual(plus.frame(19), minus.frame(19))
            self.assertTrue(_visible_columns(plus.frame(0)))
            self.assertTrue(_visible_columns(plus.frame(19)))
            self.assertTrue(
                any(plus.frame(index) != minus.frame(index) for index in range(10, 20))
            )
            self.assertTrue(
                any(plus.frame(index) != minus.frame(index) for index in range(0, 8))
            )
            self.assertTrue(
                any(
                    value > OCCLUSION_VALUE + 1e-5
                    for value in plus.frame(19)
                )
            )

    def test_boundaries_mask_coverage_style_width_and_reemergence(self) -> None:
        for group in _groups(limit=2):
            radius = group.appearance.radius
            self.assertEqual(radius, OBJECT_RADIUS)
            self.assertEqual(OBJECT_WIDTH, 2 * radius + 1)
            self.assertGreaterEqual(group.y, radius)
            self.assertLessEqual(group.y, IMAGE_SIZE - 1 - radius)
            for sample in group.members:
                self.assertGreaterEqual(min(sample.positions), float(radius))
                self.assertLessEqual(
                    max(sample.positions),
                    float(IMAGE_SIZE - 1 - radius),
                )
                self.assertEqual(
                    set(_visible_columns(sample.unoccluded_frame(9))),
                    set(range(int(group.x_center) - 2, int(group.x_center) + 3)),
                )
                for time in (-1, 0, 1):
                    position = sample.positions[9 + time]
                    low = math.floor(position) - radius
                    high = math.ceil(position) + radius
                    self.assertGreaterEqual(low, group.mask.left)
                    self.assertLessEqual(high, group.mask.right)
                differences = [
                    sample.positions[index + 1] - sample.positions[index]
                    for index in range(len(sample.positions) - 1)
                ]
                expected_step = sample.parameters["direction"] * group.speed
                self.assertTrue(
                    all(
                        abs(step - expected_step) < 1e-9
                        for step in differences
                    )
                )

    def test_direct_prefix_reverse_and_batch_generation_match(self) -> None:
        expected = [group_fingerprint(generate_group("dev", index)) for index in range(3)]
        iterated = [
            group_fingerprint(group)
            for group in iter_groups("dev", limit=3)
        ]
        self.assertEqual(iterated, expected)
        self.assertEqual(
            [group_fingerprint(group) for group in iter_groups("dev", limit=2)],
            expected[:2],
        )
        self.assertEqual(list(iter_groups("dev", limit=0)), [])
        reverse = [
            group_fingerprint(generate_group("dev", index))
            for index in (2, 1, 0)
        ]
        self.assertEqual(reverse, list(reversed(expected)))
        first_two = [group_fingerprint(group) for group in iter_groups("dev", limit=2)]
        third = [group_fingerprint(generate_group("dev", 2))]
        self.assertEqual(first_two + third, expected)
        for left, right in zip(
            [group_fingerprint(group) for group in iter_groups("dev", limit=3)],
            expected,
        ):
            self.assertEqual(left, right)

    def test_separate_processes_and_hash_seeds_reproduce_a_group(self) -> None:
        group = generate_group("dev", 1)
        expected = json.loads(json.dumps(group_fingerprint(group), sort_keys=True))
        script = (
            "import json\n"
            "from temporal_review.occlusion import generate_group, group_fingerprint\n"
            "print(json.dumps(group_fingerprint(generate_group('dev', 1)), "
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
        direct = generate_group("dev", 1)
        for left, right in zip(group.members, direct.members):
            self.assertEqual(left.frames, right.frames)
            self.assertEqual(left.unoccluded_frames, right.unoccluded_frames)


class TrajectoryAndPairValidationTests(B2TestCase):
    def test_unoccluded_pixel_keys_parameters_candidate_and_owner(self) -> None:
        for group in _groups(limit=2):
            self.assertEqual(
                owner_split_for_group_key(group.trajectory_key),
                group.split,
            )
            member_keys = []
            for sample in group.members:
                pixel_key = trajectory_key_from_unoccluded_frames(
                    sample.unoccluded_frames
                )
                self.assertEqual(pixel_key, sample.trajectory_key)
                self.assertEqual(pixel_key, trajectory_key_from_parameters(sample.parameters))
                self.assertEqual(
                    trajectory_key_from_parameters(sample.parameters),
                    pixel_key,
                )
                self.assertEqual(len(pixel_key), TOTAL_FRAMES)
                member_keys.append(pixel_key)
                self.assertEqual(
                    sample.parameters["candidate_seed"],
                    derive_candidate_seed(
                        group.split,
                        group.group_index,
                        sample.parameters["candidate_index"],
                    ),
                )
                self.assertEqual(
                    sample.parameters["group_seed"],
                    group.generator_seed,
                )
                self.assertEqual(
                    sample.parameters["trajectory_quarter_units"],
                    [list(pair) for pair in pixel_key],
                )
                self.assertLess(
                    sample.parameters["candidate_index"],
                    4096,
                )
            self.assertEqual(
                group.trajectory_key,
                tuple(sorted(member_keys)),
            )
            self.assertEqual(group.generator_seed, sample.parameters["group_seed"])

    def test_small_full_rows_are_unique_and_intersection_free(self) -> None:
        rows = build_full_split_rows(limit=2)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["group_id"] for row in rows}), 6)
        self.assertEqual(len({row["source_sha256"] for row in rows}), 12)
        self.assertEqual({row["split"] for row in rows}, set(SPLITS))
        intersections = trajectory_intersections_from_rows(rows)
        self.assertIn(MECHANISM, intersections)
        self.assertEqual(
            intersections[MECHANISM],
            {
                "train/dev": 0,
                "train/pilot_check": 0,
                "dev/pilot_check": 0,
            },
        )
        validate_cross_split_trajectories(rows)

    def test_same_trajectory_different_appearance_across_splits_is_rejected(self) -> None:
        rows = build_full_split_rows(limit=2)
        by_split = _rows_by_split(rows)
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
        for field_name in ("sample_id", "source_id", "group_id"):
            self.assertNotEqual(train_row[field_name], dev_row[field_name])
        self.assertNotEqual(train_row["source_sha256"], dev_row["source_sha256"])

        bad_rows = copy.deepcopy(rows)
        bad_dev = next(
            row for row in bad_rows if row["sample_id"] == dev_row["sample_id"]
        )
        _copy_trajectory_fields(train_row, bad_dev)
        self.assertEqual(
            trajectory_key_from_parameters(bad_dev["parameters"]),
            trajectory_key_from_parameters(train_row["parameters"]),
        )
        self.assertNotEqual(
            bad_dev["parameters"]["appearance"],
            train_row["parameters"]["appearance"],
        )
        validate_split_manifest(bad_rows)
        intersections = trajectory_intersections_from_rows(bad_rows)
        self.assertGreaterEqual(intersections[MECHANISM]["train/dev"], 1)
        self.assertOcclusionError(
            "trajectory",
            validate_cross_split_trajectories,
            bad_rows,
        )

    def test_same_speed_different_path_and_same_split_duplicates(self) -> None:
        rows = build_full_split_rows(limit=2)
        pair = None
        for left in rows:
            for right in rows:
                if (
                    left["split"] != right["split"]
                    and left["parameters"]["speed"]
                    == right["parameters"]["speed"]
                    and trajectory_key_from_parameters(left["parameters"])
                    != trajectory_key_from_parameters(right["parameters"])
                ):
                    pair = (left, right)
                    break
            if pair is not None:
                break
        self.assertIsNotNone(pair)
        left, right = pair
        self.assertNotEqual(
            trajectory_key_from_parameters(left["parameters"]),
            trajectory_key_from_parameters(right["parameters"]),
        )
        validate_cross_split_trajectories([left, right])

        train_rows = [row for row in rows if row["split"] == "train"]
        self.assertGreaterEqual(len(train_rows), 2)
        internal = copy.deepcopy(rows)
        source_row = train_rows[0]
        target_row = train_rows[1]
        internal_target = next(
            row for row in internal if row["sample_id"] == target_row["sample_id"]
        )
        _copy_trajectory_fields(source_row, internal_target)
        validate_cross_split_trajectories(internal)

    def test_pair_completion_and_split_pairing_are_enforced(self) -> None:
        rows = build_split_rows("train", limit=1)
        self.assertEqual(len(rows), 2)
        pair_rows = copy.deepcopy(rows)
        self.assertOcclusionError(
            "pair_id",
            validate_occlusion_pairs,
            pair_rows[:1],
        )
        moved = copy.deepcopy(pair_rows)
        moved[1]["split"] = "dev"
        self.assertOcclusionError(
            "pair_id",
            validate_occlusion_pairs,
            moved,
        )
        wrong_member = copy.deepcopy(pair_rows)
        wrong_member[0]["parameters"]["member_index"] = 1
        self.assertOcclusionError(
            "member_index",
            validate_occlusion_pairs,
            wrong_member,
        )


class PairDigestValidationTests(B2TestCase):
    def _fixed_rows(self) -> tuple:
        fixed = generate_fixed_group()
        rows = [split_row_for_sample(sample) for sample in fixed.members]
        return fixed, rows

    def _remasked_samples(self, mask: OcclusionMask) -> tuple:
        fixed = generate_fixed_group()
        samples = []
        for member in fixed.members:
            parameters = copy.deepcopy(dict(member.parameters))
            parameters["occlusion"] = mask.as_dict()
            samples.append(
                replace(
                    member,
                    mask=mask,
                    frames=mask.apply(member.unoccluded_frames),
                    parameters=parameters,
                )
            )
        return tuple(samples)

    def test_pair_rejects_remasked_tail_conflict_and_accepts_original_band(self) -> None:
        fixed, original_rows = self._fixed_rows()
        self.assertEqual(
            original_rows[0]["protected_tail_sha256"],
            original_rows[1]["protected_tail_sha256"],
        )
        self.assertNotEqual(
            original_rows[0]["target_sha256"],
            original_rows[1]["target_sha256"],
        )
        self.assertEqual(fixed.members[0].frame(10), fixed.members[1].frame(10))
        validate_occlusion_pairs(original_rows)

        for mask in (OcclusionMask(29, 36), OcclusionMask(28, 35)):
            with self.subTest(mask=(mask.left, mask.right)):
                samples = self._remasked_samples(mask)
                rows = [split_row_for_sample(sample) for sample in samples]
                for sample, row in zip(samples, rows):
                    verify_split_row_pixels(sample, row)
                validate_split_manifest(rows)
                self.assertNotEqual(
                    samples[0].short_history,
                    samples[1].short_history,
                )
                self.assertNotEqual(
                    rows[0]["protected_tail_sha256"],
                    rows[1]["protected_tail_sha256"],
                )
                error = self.assertOcclusionError(
                    "protected_tail_sha256",
                    validate_occlusion_pairs,
                    rows,
                )
                self.assertIn(rows[0]["pair_id"], error.message)

    def test_pair_rejects_identical_ten_frame_target_sequence(self) -> None:
        fixed = generate_fixed_group()
        first, second = fixed.members
        future_replaced = array("f", second.frames)
        future_replaced[10 * FRAME_PIXELS :] = first.frames[10 * FRAME_PIXELS :]
        second_rebuilt = replace(
            second,
            frames=future_replaced,
            parameters=copy.deepcopy(dict(second.parameters)),
        )
        rows = [
            split_row_for_sample(first),
            split_row_for_sample(second_rebuilt),
        ]
        for sample, row in zip((first, second_rebuilt), rows):
            verify_split_row_pixels(sample, row)
        validate_split_manifest(rows)
        self.assertEqual(
            rows[0]["protected_tail_sha256"],
            rows[1]["protected_tail_sha256"],
        )
        self.assertEqual(
            rows[0]["target_sha256"],
            rows[1]["target_sha256"],
        )
        self.assertEqual(
            second_rebuilt.frames[10 * FRAME_PIXELS :],
            first.frames[10 * FRAME_PIXELS :],
        )
        error = self.assertOcclusionError(
            "target_sha256",
            validate_occlusion_pairs,
            rows,
        )
        self.assertIn(rows[0]["pair_id"], error.message)

    def test_pair_rejects_missing_or_invalid_digests(self) -> None:
        _, rows = self._fixed_rows()
        validate_occlusion_pairs(rows)
        for field_name in ("protected_tail_sha256", "target_sha256"):
            for member_index in (0, 1):
                for mutation in ("missing", "invalid"):
                    with self.subTest(
                        field=field_name,
                        member=member_index,
                        mutation=mutation,
                    ):
                        bad_rows = copy.deepcopy(rows)
                        if mutation == "missing":
                            del bad_rows[member_index][field_name]
                        else:
                            bad_rows[member_index][field_name] = "0" * 63
                        error = self.assertOcclusionError(
                            field_name,
                            validate_occlusion_pairs,
                            bad_rows,
                        )
                        self.assertIn(rows[0]["pair_id"], error.message)


class MaskTests(B2TestCase):
    def test_mask_rejects_out_of_bounds_and_nonfinite_values(self) -> None:
        invalid_cases = [
            (-1, 0),
            (0, IMAGE_SIZE),
            (10, 9),
            (0, 0, -1, 0),
            (0, 0, 0, IMAGE_SIZE),
            (0, 0, 2, 1),
        ]
        for left, right, *rows in invalid_cases:
            with self.subTest(left=left, right=right, rows=rows):
                with self.assertRaises(OcclusionError) as caught:
                    if rows:
                        OcclusionMask(left, right, rows[0], rows[1])
                    else:
                        OcclusionMask(left, right)
                self.assertEqual(caught.exception.field, "mask")
        for value in (-0.01, 1.01, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                with self.assertRaises(OcclusionError) as caught:
                    OcclusionMask(0, 0, value=value)
                self.assertEqual(caught.exception.field, "mask")
        self.assertOcclusionError(
            "frames",
            OcclusionMask(0, 0).apply,
            array("f", [0.0]),
        )

    def test_mask_applies_only_to_inclusive_band(self) -> None:
        mask = OcclusionMask(3, 5, 2, 4, 0.25)
        frames = array("f", [0.0]) * (TOTAL_FRAMES * FRAME_PIXELS)
        painted = apply_occlusion(frames, mask)
        self.assertEqual(len(painted), len(frames))
        self.assertTrue(all(value == 0.0 for value in frames))
        for frame_index in range(TOTAL_FRAMES):
            base = frame_index * FRAME_PIXELS
            for row in range(IMAGE_SIZE):
                for column in range(IMAGE_SIZE):
                    expected = (
                        0.25
                        if 2 <= row <= 4 and 3 <= column <= 5
                        else 0.0
                    )
                    self.assertEqual(
                        painted[base + row * IMAGE_SIZE + column],
                        expected,
                    )


class A4ManifestTests(B2TestCase):
    def test_rows_match_observed_hashes_and_metadata(self) -> None:
        rows = build_full_split_rows(limit=2)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len({row["group_id"] for row in rows}), 6)
        samples = {
            sample.sample_id: sample
            for group in _groups(limit=2)
            for sample in group.members
        }
        for row in rows:
            sample = samples[row["sample_id"]]
            self.assertEqual(row["dataset"], DATASET)
            self.assertEqual(row["origin"], ORIGIN)
            self.assertEqual(row["generator_version"], GENERATOR_VERSION)
            self.assertEqual(row["preprocessing_version"], PREPROCESSING_VERSION)
            self.assertEqual(row["frame_ids"], list(range(10)))
            self.assertEqual(row["target_ids"], list(TARGET_IDS))
            self.assertEqual(row["source_sha256"], _independent_sample_hashes(sample)["source_sha256"])
            self.assertEqual(row["protected_tail_sha256"], _independent_sample_hashes(sample)["protected_tail_sha256"])
            self.assertEqual(row["target_sha256"], _independent_sample_hashes(sample)["target_sha256"])
            unoccluded = _independent_hashes_from_frames(
                [sample.unoccluded_frame(index) for index in range(TOTAL_FRAMES)]
            )
            self.assertNotEqual(row["source_sha256"], unoccluded["source_sha256"])
            self.assertNotEqual(row["target_sha256"], unoccluded["target_sha256"])
            self.assertEqual(row["parameters"], sample.parameters)
            self.assertEqual(row["parameters"]["member_index"], sample.member_index)
            self.assertEqual(row["parameters"]["direction"], sample.parameters["direction"])

    def test_combined_b1_syn03_small_roundtrip(self) -> None:
        b1_rows = b1_build_full_split_rows(limit=2)
        combined = build_combined_split_rows(b1_limit=2, b2_limit=2)
        self.assertEqual(len(b1_rows), 18)
        self.assertEqual(len(combined), 30)
        self.assertEqual(len({row["group_id"] for row in combined}), 18)
        self.assertEqual(
            Counter(row["parameters"]["mechanism"] for row in combined),
            Counter({"SYN-01": 6, "SYN-02": 12, "SYN-03": 12}),
        )
        validate_split_manifest(combined)
        validate_unique_content(combined)
        validate_occlusion_pairs(combined)
        validate_cross_split_trajectories(combined)
        overlap = cross_mechanism_trajectory_overlap(combined)
        self.assertEqual(overlap["total_shared_member_keys"], 0)
        self.assertEqual(overlap["total_cross_split_shared_member_keys"], 0)
        self.assertEqual(
            overlap["pairs"]["SYN-01/SYN-03"]["shared_member_keys"],
            0,
        )
        self.assertEqual(
            overlap["pairs"]["SYN-02/SYN-03"]["shared_member_keys"],
            0,
        )
        with tempfile.TemporaryDirectory(prefix="b2-a4-") as temporary:
            root = Path(temporary)
            path = write_split_manifest(combined, CONFIG_PATH, root)
            self.assertEqual(path.name, "split.jsonl")
            self.assertTrue(path.is_file())
            self.assertEqual(read_split_manifest(CONFIG_PATH, root), combined)
            files = [
                item.relative_to(root).as_posix()
                for item in root.rglob("*")
                if item.is_file()
            ]
            self.assertEqual(files, ["data/derived/split.jsonl"])
            with self.assertRaises(RecordError) as caught:
                write_split_manifest(combined, CONFIG_PATH, root)
            self.assertEqual(caught.exception.field, "path")

    def test_target_and_frame_misalignment_are_rejected(self) -> None:
        rows = build_split_rows("dev", limit=2)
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

    def test_split_pair_is_also_rejected_by_manifest_validation(self) -> None:
        rows = build_split_rows("train", limit=1)
        moved = copy.deepcopy(rows)
        moved[1]["split"] = "dev"
        with self.assertRaises(RecordError):
            validate_split_manifest(moved)


class PlotExportTests(B2TestCase):
    def test_plot_requires_explicit_output_and_refuses_overwrite(self) -> None:
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="b2-plot-") as temporary:
            root = Path(temporary)
            os.chdir(root)
            try:
                with self.assertRaises(SystemExit) as caught:
                    plot_main([])
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(list(root.iterdir()), [])
            finally:
                os.chdir(old_cwd)

            output = root / "comparison.svg"
            self.assertEqual(plot_main(["--output", str(output)]), 0)
            self.assertTrue(output.is_file())
            content = output.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("<svg "))
            self.assertEqual(content.count("<image "), 14)
            self.assertEqual(content.count("data:image/png;base64,"), 14)
            self.assertIn("HISTORY", content)
            self.assertIn("FUTURE", content)
            self.assertIn("history / future boundary", content)
            self.assertIn("rightward", content)
            self.assertIn("leftward", content)
            for time in SELECTED_TIMES:
                label = f"t={time:+d}" if time else "t=0"
                self.assertIn(label, content)
            self.assertEqual(plot_main(["--output", str(output)]), 2)
            self.assertEqual(output.read_text(encoding="utf-8"), content)

    def test_build_fixed_svg_is_self_contained_and_uses_observed_pixels(self) -> None:
        svg = build_fixed_comparison_svg()
        self.assertTrue(svg.startswith("<svg "))
        self.assertEqual(svg.count("<image "), 14)
        self.assertEqual(svg.count('href="data:image/png;base64,'), 14)
        self.assertNotIn('href="http', svg)
        self.assertNotIn('href="//', svg)
        fixed = generate_fixed_group()
        self.assertEqual(fixed.members[0].frame(9), fixed.members[1].frame(9))


if __name__ == "__main__":
    unittest.main()
