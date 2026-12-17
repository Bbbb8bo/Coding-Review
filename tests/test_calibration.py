"""Engineering tests for B5 E1 analytic calibration."""

from __future__ import annotations

import copy
import csv
import json
import tempfile
import unittest
from array import array
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from temporal_review import occlusion as b2
from temporal_review import synthetic as b1
from temporal_review.calibration import (
    ALL_DEV_LIMIT,
    DEFAULT_DEV_LIMIT,
    E1_FIELDS,
    FAILURE_CASES,
    FAILURE_FIELDS,
    IDENTITY_TOLERANCE,
    MEMBER_METHOD_CLASS,
    PAIR_METHODS,
    PIXEL_MSE_TOLERANCE,
    POSITION_TOLERANCE,
    CalibrationError,
    build_failure_examples,
    evaluate_common_pair,
    lower_bound_components,
    main,
    member_analytic_records,
    pair_lower_bound_records,
    resolve_dev_limit,
    run_calibration,
    validate_common_prediction,
    validate_pair_group,
    write_evidence,
)
from temporal_review.rendering import (
    FRAME_PIXELS,
    HISTORY_FRAMES,
    canonical_float32_bytes,
)
from temporal_review.synthetic import (
    recover_constant_acceleration,
    recover_constant_velocity,
)


@lru_cache(maxsize=1)
def _small_run() -> dict:
    return run_calibration(dev_limit=2)


def _future(sample) -> array:
    return array("f", sample.target)


def _future_double(sample) -> array:
    return array("d", sample.target)


def _fixed_syn03():
    return b2.generate_fixed_group()


def _fixed_syn02():
    return b1.generate_fixed_group("SYN-02")


class CalibrationTestCase(unittest.TestCase):
    maxDiff = None

    def assertCalibrationError(self, field: str, function, *args, **kwargs):
        with self.assertRaises(CalibrationError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.field, field)
        return caught.exception


class ManualIdentityTests(CalibrationTestCase):
    def test_independent_hand_scalar_A0_B1_Z0(self) -> None:
        components = lower_bound_components([0.0], [1.0], [0.0])
        self.assertEqual(components.mse_z_a, 0.0)
        self.assertEqual(components.mse_z_b, 1.0)
        self.assertEqual(components.mse_a_b, 1.0)
        self.assertEqual(components.mse_z_m, 0.25)
        self.assertEqual(components.avg_error, 0.5)
        self.assertEqual(components.lower_bound, 0.25)
        self.assertEqual(components.rhs, 0.5)
        self.assertEqual(components.residual, 0.0)
        self.assertTrue(components.identity_pass)
        self.assertFalse(components.midpoint_reaches_bound)

        midpoint = lower_bound_components([0.0], [1.0], [0.5])
        self.assertEqual(midpoint.avg_error, 0.25)
        self.assertEqual(midpoint.lower_bound, 0.25)
        self.assertEqual(midpoint.mse_z_m, 0.0)
        self.assertTrue(midpoint.identity_pass)
        self.assertTrue(midpoint.midpoint_reaches_bound)

    def test_common_prediction_rejects_target_specific_outputs(self) -> None:
        group = _fixed_syn03()
        a_values = _future_double(group.members[0])
        b_values = _future_double(group.members[1])
        self.assertCalibrationError(
            "common_prediction",
            evaluate_common_pair,
            a_values,
            b_values,
            a_values,
            b_values,
        )
        self.assertCalibrationError(
            "common_prediction",
            validate_common_prediction,
            a_values,
            b_values,
        )
        failure = next(
            record
            for record in build_failure_examples()
            if record["case"] == "future_read_A_B_syn03"
        )
        self.assertEqual(failure["decision"], "rejected")
        self.assertEqual(failure["apparent_avg_error"], 0.0)
        self.assertGreater(failure["lower_bound"], 0.0)
        self.assertGreater(failure["max_abs_output_diff"], 0.0)
        self.assertEqual(failure["observed_field"], "common_prediction")

    def test_wrong_shape_and_nan_are_rejected(self) -> None:
        self.assertCalibrationError(
            "shape",
            lower_bound_components,
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0],
        )
        self.assertCalibrationError(
            "finite",
            lower_bound_components,
            [0.0, float("nan")],
            [0.0, 1.0],
            [0.0, 0.0],
        )
        self.assertCalibrationError(
            "finite",
            lower_bound_components,
            [0.0, float("inf")],
            [0.0, 1.0],
            [0.0, 0.0],
        )
        self.assertCalibrationError(
            "shape",
            evaluate_common_pair,
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0],
        )


class PairConditionTests(CalibrationTestCase):
    def test_fixed_pair_conditions_and_observed_syn03_target(self) -> None:
        for mechanism, group in (
            ("SYN-02", _fixed_syn02()),
            ("SYN-03", _fixed_syn03()),
        ):
            with self.subTest(mechanism=mechanism):
                validate_pair_group(group)
                self.assertEqual(group.member_weights, (0.5, 0.5))
                self.assertEqual(len(group.members), 2)
                first, second = group.members
                self.assertEqual(first.frame(8), second.frame(8))
                self.assertEqual(first.frame(9), second.frame(9))
                self.assertTrue(
                    any(first.frame(index) != second.frame(index) for index in range(HISTORY_FRAMES - 2))
                )
                self.assertNotEqual(first.target, second.target)

        fixed_syn03 = _fixed_syn03()
        first = fixed_syn03.members[0]
        self.assertEqual(first.target, first.frames[10 * FRAME_PIXELS :])
        self.assertEqual(first.target[:FRAME_PIXELS], first.frame(10))
        self.assertLessEqual(max(first.target[:FRAME_PIXELS]), b2.OCCLUSION_VALUE)
        self.assertNotEqual(first.target[:FRAME_PIXELS], first.unoccluded_frame(10))

    def test_pair_failure_mutations_are_rejected(self) -> None:
        group = _fixed_syn03()
        first, second = group.members

        tampered_frames = array("f", second.frames)
        tampered_frames[
            (HISTORY_FRAMES - 1) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS
        ] = array("f", [0.0]) * FRAME_PIXELS
        tampered = replace(
            group,
            members=(first, replace(second, frames=tampered_frames)),
        )
        self.assertCalibrationError("last_two_frames", validate_pair_group, tampered)

        same_target_frames = array("f", second.frames)
        same_target_frames[10 * FRAME_PIXELS :] = first.frames[10 * FRAME_PIXELS :]
        same_target = replace(
            group,
            members=(first, replace(second, frames=same_target_frames)),
        )
        self.assertCalibrationError("future", validate_pair_group, same_target)

        misaligned = replace(
            group,
            members=(first, replace(second, group_id="syn03-dev-misaligned")),
        )
        self.assertCalibrationError("group_id", validate_pair_group, misaligned)

        unequal = replace(
            group,
            members=(
                replace(first, member_weight=0.6),
                replace(second, member_weight=0.4),
            ),
            member_weights=(0.6, 0.4),
        )
        self.assertCalibrationError("weights", validate_pair_group, unequal)

        missing = replace(
            group,
            members=(first,),
            member_weights=(0.5,),
        )
        self.assertCalibrationError("pair", validate_pair_group, missing)

    def test_member_analytic_controls_and_generator_versions(self) -> None:
        run = _small_run()
        summaries = run["summary_records"]
        for mechanism in ("SYN-01", "SYN-02"):
            member_rows = [
                record
                for record in summaries
                if record["mechanism"] == mechanism
                and record["record_type"] == "member_analytic"
            ]
            self.assertTrue(member_rows)
            for record in member_rows:
                self.assertEqual(record["decision"], "pass")
                self.assertEqual(record["max_abs_position_error"], 0.0)
                self.assertEqual(record["pixel_mse"], 0.0)
                self.assertEqual(record["method_class"], MEMBER_METHOD_CLASS)
                self.assertEqual(record["generator_version"], "B1-v2")
        self.assertEqual(
            run["metadata"]["generator_versions"],
            {"SYN-01": "B1-v2", "SYN-02": "B1-v2", "SYN-03": "B2-v1"},
        )

    def test_future_masking_does_not_change_analytic_recovery(self) -> None:
        samples = [b1.generate_fixed_group("SYN-01").members[0]]
        samples.extend(_fixed_syn02().members)
        for sample in samples:
            for masked_value in (0.0, float("nan")):
                with self.subTest(sample=sample.sample_id, masked=masked_value):
                    masked_frames = array("f", sample.frames)
                    masked_frames[10 * FRAME_PIXELS :] = (
                        array("f", [masked_value]) * (10 * FRAME_PIXELS)
                    )
                    if sample.mechanism == "SYN-01":
                        original = recover_constant_velocity(
                            sample.frames,
                            sample.appearance,
                        )
                        masked = recover_constant_velocity(
                            masked_frames,
                            sample.appearance,
                        )
                    else:
                        original = recover_constant_acceleration(
                            sample.frames,
                            sample.appearance,
                        )
                        masked = recover_constant_acceleration(
                            masked_frames,
                            sample.appearance,
                        )
                    self.assertEqual(original.positions, masked.positions)
                    self.assertEqual(original.rendered_frames, masked.rendered_frames)
                    self.assertEqual(original.anchor_positions, masked.anchor_positions)
                    self.assertEqual(original.velocity, masked.velocity)
                    self.assertEqual(original.acceleration, masked.acceleration)
                    self.assertEqual(original.y, masked.y)

    def test_common_pair_methods_ignore_unoccluded_positions_and_member_ids(self) -> None:
        group = _fixed_syn03()
        original_steps, original_summaries = pair_lower_bound_records(group)
        mutated_members = []
        for member in group.members:
            mutated_members.append(
                replace(
                    member,
                    sample_id=f"renamed-{member.member_index}",
                    source_id=f"renamed-source-{member.member_index}",
                    positions=tuple(999.0 for _ in member.positions),
                    unoccluded_frames=array("f", [0.0]) * len(member.frames),
                )
            )
        mutated_group = replace(group, members=tuple(mutated_members))
        mutated_steps, mutated_summaries = pair_lower_bound_records(mutated_group)
        fields = (
            "method",
            "method_class",
            "avg_error",
            "lower_bound",
            "residual",
            "identity_pass",
            "common_prediction",
            "midpoint_reaches_bound",
            "lower_bound_positive",
            "decision",
        )
        self.assertEqual(len(original_steps), len(mutated_steps))
        self.assertEqual(len(original_summaries), len(mutated_summaries))
        for original, mutated in zip(original_steps, mutated_steps):
            for field_name in fields:
                self.assertEqual(original[field_name], mutated[field_name])
        for original, mutated in zip(original_summaries, mutated_summaries):
            for field_name in fields:
                self.assertEqual(original[field_name], mutated[field_name])

    def test_default_and_all_dev_limit_resolution(self) -> None:
        self.assertEqual(DEFAULT_DEV_LIMIT, 2)
        self.assertEqual(ALL_DEV_LIMIT, 128)
        self.assertEqual(resolve_dev_limit(DEFAULT_DEV_LIMIT), 2)
        self.assertEqual(resolve_dev_limit(DEFAULT_DEV_LIMIT, all_dev=True), 128)
        self.assertCalibrationError("dev_limit", resolve_dev_limit, -1)
        self.assertCalibrationError("dev_limit", resolve_dev_limit, 129)
        self.assertCalibrationError("dev_limit", resolve_dev_limit, True)
        fixed_only = run_calibration(dev_limit=0)
        self.assertEqual(
            fixed_only["metadata"]["fixed_group_counts"],
            {"SYN-01": 1, "SYN-02": 1, "SYN-03": 1},
        )
        self.assertEqual(
            fixed_only["metadata"]["dev_group_counts"],
            {"SYN-01": 0, "SYN-02": 0, "SYN-03": 0},
        )
        self.assertFalse(any(record["suite"] == "dev" for record in fixed_only["summary_records"]))


class CalibrationInputValidationTests(CalibrationTestCase):
    def test_group_member_suite_validation_and_normal_paths(self) -> None:
        fixed_syn01 = b1.generate_fixed_group("SYN-01")
        member = fixed_syn01.members[0]

        relabeled = replace(
            fixed_syn01,
            split="pilot_check",
            members=(replace(member, split="pilot_check"),),
        )
        self.assertCalibrationError("split", member_analytic_records, relabeled)

        foreign = replace(
            fixed_syn01,
            members=(replace(member, group_id="foreign"),),
        )
        self.assertCalibrationError("group_id", member_analytic_records, foreign)

        dev_syn01 = next(b1.iter_groups("SYN-01", "dev", limit=1))
        self.assertCalibrationError(
            "suite", member_analytic_records, dev_syn01, suite="fixed"
        )
        self.assertCalibrationError(
            "suite", member_analytic_records, fixed_syn01, suite="dev"
        )
        self.assertCalibrationError(
            "suite", member_analytic_records, fixed_syn01, suite="typo"
        )
        self.assertCalibrationError(
            "pair", member_analytic_records, replace(fixed_syn01, members=())
        )
        self.assertCalibrationError(
            "member_index",
            member_analytic_records,
            replace(fixed_syn01, members=(replace(member, member_index=1),)),
        )
        self.assertCalibrationError(
            "group_index",
            member_analytic_records,
            replace(fixed_syn01, members=(replace(member, group_index=7),)),
        )
        self.assertCalibrationError(
            "fixed_example",
            member_analytic_records,
            replace(fixed_syn01, members=(replace(member, fixed_example=False),)),
        )

        fixed_syn02 = b1.generate_fixed_group("SYN-02")
        for bad_suite in ("dev", "typo"):
            self.assertCalibrationError(
                "suite", pair_lower_bound_records, fixed_syn02, suite=bad_suite
            )
        first, second = fixed_syn02.members
        self.assertCalibrationError(
            "fixed_example",
            pair_lower_bound_records,
            replace(
                fixed_syn02,
                members=(first, replace(second, fixed_example=False)),
            ),
        )

        # Positive controls: fixed and ordinary dev groups for both member
        # mechanisms and both pair mechanisms.
        for mechanism in ("SYN-01", "SYN-02"):
            fixed = b1.generate_fixed_group(mechanism)
            steps, summaries = member_analytic_records(fixed)
            self.assertTrue(steps)
            self.assertEqual(
                {record["suite"] for record in steps + summaries},
                {"fixed"},
            )
            dev = next(b1.iter_groups(mechanism, "dev", limit=1))
            steps, summaries = member_analytic_records(dev)
            self.assertTrue(steps)
            self.assertEqual(
                {record["suite"] for record in steps + summaries},
                {"dev"},
            )
            steps, _ = member_analytic_records(dev, suite="dev")
            self.assertTrue(steps)

        fixed_pair_groups = (
            ("SYN-02", b1.generate_fixed_group("SYN-02")),
            ("SYN-03", b2.generate_fixed_group()),
        )
        for mechanism, fixed in fixed_pair_groups:
            steps, summaries = pair_lower_bound_records(fixed, suite="fixed")
            self.assertTrue(steps)
            self.assertEqual(
                {record["suite"] for record in steps + summaries},
                {"fixed"},
            )
            if mechanism == "SYN-02":
                dev = next(b1.iter_groups(mechanism, "dev", limit=1))
            else:
                dev = next(b2.iter_groups("dev", limit=1))
            steps, summaries = pair_lower_bound_records(dev)
            self.assertTrue(steps)
            self.assertEqual(
                {record["suite"] for record in steps + summaries},
                {"dev"},
            )

    def test_observed_frames_are_validated_before_pair_checks(self) -> None:
        fixed_syn02 = b1.generate_fixed_group("SYN-02")
        first, second = fixed_syn02.members
        copied = array("f", second.frames)
        copied[: 8 * FRAME_PIXELS] = first.frames[: 8 * FRAME_PIXELS]
        copied[0] = float("nan")
        invalid_history = replace(
            fixed_syn02, members=(first, replace(second, frames=copied))
        )
        self.assertCalibrationError("finite", validate_pair_group, invalid_history)
        self.assertCalibrationError("finite", pair_lower_bound_records, invalid_history)

        copied_without_nan = array("f", second.frames)
        copied_without_nan[: 8 * FRAME_PIXELS] = first.frames[: 8 * FRAME_PIXELS]
        no_early_difference = replace(
            fixed_syn02,
            members=(first, replace(second, frames=copied_without_nan)),
        )
        self.assertCalibrationError(
            "early_history", validate_pair_group, no_early_difference
        )
        self.assertCalibrationError(
            "early_history", pair_lower_bound_records, no_early_difference
        )

        fixed_syn03 = b2.generate_fixed_group()
        first3, second3 = fixed_syn03.members
        infinite = array("f", second3.frames)
        infinite[0] = float("inf")
        invalid_syn03 = replace(
            fixed_syn03, members=(first3, replace(second3, frames=infinite))
        )
        self.assertCalibrationError("finite", validate_pair_group, invalid_syn03)
        self.assertCalibrationError("finite", pair_lower_bound_records, invalid_syn03)

        fixed_syn01 = b1.generate_fixed_group("SYN-01")
        member = fixed_syn01.members[0]
        invalid_syn01_frames = array("f", member.frames)
        invalid_syn01_frames[0] = float("inf")
        invalid_syn01 = replace(
            fixed_syn01, members=(replace(member, frames=invalid_syn01_frames),)
        )
        self.assertCalibrationError("finite", member_analytic_records, invalid_syn01)

        truncated = replace(
            fixed_syn01,
            members=(
                replace(member, frames=array("f", member.frames[:-FRAME_PIXELS])),
            ),
        )
        self.assertCalibrationError("shape", member_analytic_records, truncated)

    def test_last_two_frames_use_canonical_float32_bytes(self) -> None:
        fixed_syn02 = b1.generate_fixed_group("SYN-02")
        first, second = fixed_syn02.members
        frames = array("f", second.frames)
        index = (HISTORY_FRAMES - 2) * FRAME_PIXELS
        self.assertEqual(frames[index], 0.0)
        frames[index] = -0.0
        self.assertEqual(frames[index], second.frames[index])
        self.assertNotEqual(
            canonical_float32_bytes(frames[index : index + 1]),
            canonical_float32_bytes(second.frames[index : index + 1]),
        )
        mutated = replace(
            fixed_syn02,
            members=(first, replace(second, frames=frames)),
        )
        self.assertCalibrationError("last_two_frames", validate_pair_group, mutated)
        self.assertCalibrationError("last_two_frames", pair_lower_bound_records, mutated)


class CalibrationRunTests(CalibrationTestCase):
    def test_small_run_is_separated_and_all_normal_controls_pass(self) -> None:
        run = _small_run()
        metadata = run["metadata"]
        self.assertEqual(metadata["fixed_group_counts"], {"SYN-01": 1, "SYN-02": 1, "SYN-03": 1})
        self.assertEqual(metadata["dev_group_counts"], {"SYN-01": 2, "SYN-02": 2, "SYN-03": 2})
        self.assertEqual(metadata["step_rows"], 270)
        self.assertEqual(metadata["summary_rows"], 27)
        self.assertTrue(metadata["normal_all_pass"])
        self.assertTrue(metadata["failures_all_rejected"])
        self.assertLessEqual(metadata["max_residual"], IDENTITY_TOLERANCE)
        self.assertLessEqual(metadata["max_abs_position_error"], POSITION_TOLERANCE)
        self.assertLessEqual(metadata["max_pixel_mse"], PIXEL_MSE_TOLERANCE)
        self.assertEqual({record["split"] for record in run["step_records"]}, {"dev"})
        self.assertEqual({record["split"] for record in run["summary_records"]}, {"dev"})
        self.assertEqual({record["suite"] for record in run["summary_records"]}, {"fixed", "dev"})
        self.assertTrue(all(record["decision"] == "pass" for record in run["step_records"]))
        self.assertTrue(all(record["decision"] == "pass" for record in run["summary_records"]))
        pair_methods = {
            record["method"]
            for record in run["summary_records"]
            if record["record_type"] == "pair_lower_bound"
        }
        self.assertEqual(pair_methods, set(PAIR_METHODS))
        for record in run["summary_records"]:
            if record["record_type"] == "pair_lower_bound":
                self.assertTrue(record["common_prediction"])
                self.assertTrue(record["lower_bound_positive"])
                self.assertEqual(record["identity_pass"], True)
                self.assertTrue(record["source_sha256_a"])
                self.assertTrue(record["target_sha256_b"])
            if record["record_type"] == "member_analytic":
                self.assertTrue(record["source_sha256_a"])
                self.assertTrue(record["target_sha256_a"])

    def test_fixed_pair_identity_midpoint_and_stepwise_zero(self) -> None:
        run = _small_run()
        pair_summaries = [
            record
            for record in run["summary_records"]
            if record["suite"] == "fixed"
            and record["mechanism"] in ("SYN-02", "SYN-03")
            and record["record_type"] == "pair_lower_bound"
        ]
        self.assertEqual(len(pair_summaries), 6)
        for record in pair_summaries:
            self.assertGreater(record["lower_bound"], 0.0)
            self.assertLessEqual(record["residual"], IDENTITY_TOLERANCE)
            self.assertTrue(record["identity_pass"])
            if record["method"] == "posthoc_midpoint":
                self.assertTrue(record["midpoint_reaches_bound"])
                self.assertAlmostEqual(
                    record["avg_error"],
                    record["lower_bound"],
                    delta=IDENTITY_TOLERANCE,
                )
            else:
                self.assertFalse(record["midpoint_reaches_bound"])

        fixed_syn03 = _fixed_syn03()
        steps, summaries = pair_lower_bound_records(fixed_syn03)
        self.assertEqual(len(summaries), len(PAIR_METHODS))
        self.assertEqual(len(steps), len(PAIR_METHODS) * 10)
        for record in summaries:
            self.assertGreater(record["lower_bound"], 0.0)
        for record in steps:
            self.assertTrue(record["identity_pass"])
        step_one = [
            record
            for record in steps
            if record["method"] == "posthoc_midpoint" and record["prediction_step"] == 1
        ]
        self.assertEqual(len(step_one), 1)
        self.assertEqual(step_one[0]["lower_bound"], 0.0)
        self.assertTrue(step_one[0]["decision"] == "pass")

    def test_failure_examples_cover_required_cases_and_never_pass(self) -> None:
        records = build_failure_examples()
        self.assertEqual({record["case"] for record in records}, set(FAILURE_CASES))
        for record in records:
            self.assertEqual(record["decision"], "rejected")
            self.assertEqual(record["expected_field"], record["observed_field"])
        for mechanism in ("SYN-02", "SYN-03"):
            record = next(
                item
                for item in records
                if item["case"] == f"future_read_A_B_{mechanism.lower().replace('-', '')}"
            )
            self.assertEqual(record["apparent_error_a"], 0.0)
            self.assertEqual(record["apparent_error_b"], 0.0)
            self.assertEqual(record["apparent_avg_error"], 0.0)
            self.assertGreater(record["lower_bound"], 0.0)
            self.assertGreater(record["max_abs_output_diff"], 0.0)


class EvidenceTests(CalibrationTestCase):
    def test_evidence_writer_separates_fixed_dev_and_failures(self) -> None:
        run = _small_run()
        with tempfile.TemporaryDirectory(prefix="b5-evidence-test-") as temporary:
            output = Path(temporary) / "new-evidence"
            path = write_evidence(run, output)
            self.assertEqual(path, output)
            expected_files = {
                "check_table.md",
                "e1_calibration.svg",
                "e1_failures.csv",
                "e1_steps_dev.csv",
                "e1_steps_fixed.csv",
                "e1_summary_dev.csv",
                "e1_summary_fixed.csv",
                "run_metadata.json",
            }
            self.assertEqual({item.name for item in path.iterdir()}, expected_files)
            fixed_steps = list(
                csv.DictReader((path / "e1_steps_fixed.csv").open(encoding="utf-8"))
            )
            dev_steps = list(
                csv.DictReader((path / "e1_steps_dev.csv").open(encoding="utf-8"))
            )
            self.assertEqual(list(fixed_steps[0].keys()), list(E1_FIELDS))
            self.assertEqual(list(dev_steps[0].keys()), list(E1_FIELDS))
            self.assertEqual({row["suite"] for row in fixed_steps}, {"fixed"})
            self.assertEqual({row["suite"] for row in dev_steps}, {"dev"})
            self.assertTrue(all(row["mechanism"] in ("SYN-01", "SYN-02", "SYN-03") for row in dev_steps))
            self.assertTrue(all(row["prediction_step"] != "" for row in fixed_steps))
            self.assertTrue(all(row["generator_version"] in ("B1-v2", "B2-v1") for row in dev_steps))
            self.assertTrue(all(row["lower_bound"] == "" for row in fixed_steps if row["record_type"] == "member_analytic"))
            failure_rows = list(
                csv.DictReader((path / "e1_failures.csv").open(encoding="utf-8"))
            )
            self.assertEqual({row["case"] for row in failure_rows}, set(FAILURE_CASES))
            self.assertEqual(list(failure_rows[0].keys()), list(FAILURE_FIELDS))
            self.assertTrue(all(row["decision"] == "rejected" for row in failure_rows))
            normal_text = "".join(
                item.read_text(encoding="utf-8")
                for item in path.glob("e1_*csv")
                if item.name != "e1_failures.csv"
            )
            self.assertNotIn("future_read_A_B", normal_text)
            check_table = (path / "check_table.md").read_text(encoding="utf-8")
            self.assertNotIn("future_read_A_B", check_table)
            self.assertIn("e1_failures.csv", check_table)
            svg = (path / "e1_calibration.svg").read_text(encoding="utf-8")
            self.assertTrue(svg.startswith("<svg "))
            self.assertIn("E1 analytic lower-bound calibration", svg)
            self.assertIn("correct controls", svg)
            self.assertIn("violation", svg)
            self.assertIn("REJECTED", svg)
            self.assertIn("lower bound", svg)
            self.assertIn("SYN-02", svg)
            self.assertIn("SYN-03", svg)
            self.assertNotIn('href="http', svg)
            self.assertNotIn('href="//', svg)
            metadata = json.loads((path / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(metadata["normal_all_pass"])
            self.assertTrue(metadata["failures_all_rejected"])

            with self.assertRaises(CalibrationError) as caught:
                write_evidence(run, output)
            self.assertEqual(caught.exception.field, "output")

    def test_cli_requires_new_explicit_output_and_refuses_existing(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            main([])
        self.assertEqual(caught.exception.code, 2)
        with tempfile.TemporaryDirectory(prefix="b5-cli-test-") as temporary:
            root = Path(temporary)
            existing = root / "existing"
            existing.mkdir()
            existing_file = existing / "keep.txt"
            existing_file.write_text("keep", encoding="utf-8")
            self.assertEqual(main(["--output", str(existing), "--dev-limit", "0"]), 2)
            self.assertEqual(existing_file.read_text(encoding="utf-8"), "keep")
            output = root / "new"
            self.assertEqual(main(["--output", str(output), "--dev-limit", "0"]), 0)
            self.assertTrue((output / "e1_steps_fixed.csv").is_file())
            self.assertTrue((output / "e1_summary_fixed.csv").is_file())
            self.assertFalse((output / "e1_steps_dev.csv").exists())

    def test_check_table_counts_group_steps_and_plot_note_units(self) -> None:
        run = _small_run()
        with tempfile.TemporaryDirectory(prefix="b5-v2-table-test-") as temporary:
            path = write_evidence(run, Path(temporary) / "evidence")
            table = (path / "check_table.md").read_text(encoding="utf-8")
            svg = (path / "e1_calibration.svg").read_text(encoding="utf-8")
        self.assertIn("zero-bound group-steps", table)
        self.assertIn("zero-bound method rows", table)
        self.assertNotIn("zero step lower bounds", table)
        self.assertIn("Count units:", table)
        syn01_rows = [
            line for line in table.splitlines() if line.startswith("| SYN-01 |")
        ]
        self.assertEqual(len(syn01_rows), 2)
        for row in syn01_rows:
            cells = [cell.strip() for cell in row.strip("|").split("|")]
            self.assertEqual(cells[7], "N/A")
            self.assertEqual(cells[8], "N/A")
        fixed_syn03 = next(
            line for line in table.splitlines() if line.startswith("| SYN-03 |")
        )
        cells = [cell.strip() for cell in fixed_syn03.strip("|").split("|")]
        self.assertEqual(cells[7], "1")
        self.assertEqual(cells[8], "3")
        self.assertIn("post-hoc midpoint", svg)
        self.assertIn("future targets", svg)
        self.assertIn("post-hoc mathematical reference only", svg)
        self.assertIn("avg error / decision", svg)

    def test_calibration_svg_builder_contains_correct_and_violation_labels(self) -> None:
        run = _small_run()
        from temporal_review.plot_calibration import build_calibration_svg

        svg = build_calibration_svg(
            run["summary_records"],
            run["failure_records"],
            run["metadata"],
        )
        self.assertTrue(svg.startswith("<svg "))
        self.assertIn("correct controls", svg)
        self.assertIn("violation", svg)
        self.assertIn("REJECTED", svg)
        self.assertNotIn('href="http', svg)


if __name__ == "__main__":
    unittest.main()
