"""E1 analytic calibration for SYN-01, SYN-02, and SYN-03 synthetic data.

This module is an engineering calibration, not model training.  It uses only
the fixed examples and the dev split.  SYN-01 is extrapolated from the last two
history centroids with the B1 analytic recovery.  SYN-02 is recovered per member
from the last three history centroids; the repaint uses the known appearance and
is explicitly an analytic oracle control, not a trained model.  SYN-03 common
predictions use only the observed occluded frames: ``last_frame_copy`` and
``zero_output``.  The post-hoc midpoint is a mathematical reference that depends
on both targets.

All calibration groups use the underlying ``dev`` split, including the fixed
examples.  Observed frame arrays are checked for the protocol float32 shape and
finite values before any pairwise comparison; suffix equality uses canonical
little-endian float32 bytes, while early-history distinguishability uses
numeric differences.

For equal-weight SYN-02/SYN-03 pairs, the E1 identity is evaluated in float64:

    (MSE(Z,A) + MSE(Z,B)) / 2 = MSE(Z,M) + MSE(A,B) / 4,  M = (A+B)/2.

A single prediction Z must be common to both members.  Target-specific A/B
outputs are rejected even when their apparent per-member errors are zero.  The
conclusion is scoped to identical suffixes, deterministic common predictions,
and equal-weight pair targets; it is not a general lower bound for arbitrary
video prediction.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import occlusion as b2
from . import synthetic as b1
from .occlusion import GENERATOR_VERSION as B2_GENERATOR_VERSION
from .rendering import (
    FRAME_PIXELS,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    TOTAL_FRAMES,
    canonical_float32_bytes,
)
from .synthetic import (
    GENERATOR_VERSION as B1_GENERATOR_VERSION,
    recover_constant_acceleration,
    recover_constant_velocity,
)

CALIBRATION_STAGE = "E1-B5-v2"
CALIBRATION_MECHANISMS = ("SYN-01", "SYN-02", "SYN-03")
PAIR_MECHANISMS = ("SYN-02", "SYN-03")
ALL_DEV_LIMIT = 128
DEFAULT_DEV_LIMIT = 2
IDENTITY_TOLERANCE = 1e-10
POSITION_TOLERANCE = 1e-9
PIXEL_MSE_TOLERANCE = 1e-12
FUTURE_STEP_COUNT = FUTURE_FRAMES
FUTURE_ELEMENTS = FUTURE_FRAMES * FRAME_PIXELS

PAIR_METHODS = (
    "last_frame_copy",
    "zero_output",
    "posthoc_midpoint",
)
MEMBER_METHODS = {
    "SYN-01": "constant_velocity_two_frame_analytic",
    "SYN-02": "constant_acceleration_three_frame_analytic",
}
MEMBER_METHOD_CLASS = "analytic_repaint_with_given_appearance_not_a_trained_model"
PAIR_METHOD_CLASSES = {
    "last_frame_copy": "common_input_observed_history_prediction",
    "zero_output": "common_input_zero_prediction",
    "posthoc_midpoint": "posthoc_target_midpoint_reference",
}
FAILURE_CASES = (
    "future_read_A_B_syn02",
    "future_read_A_B_syn03",
    "last_frame_tamper",
    "same_target",
    "pair_misalignment",
    "non_equal_weights",
    "missing_member",
    "wrong_shape",
    "nan_value",
)

E1_FIELDS = (
    "suite",
    "split",
    "mechanism",
    "record_type",
    "scope",
    "group_id",
    "group_index",
    "fixed_example",
    "pair_id",
    "member_ids",
    "sample_id",
    "member_index",
    "member_weight",
    "generator_version",
    "method",
    "method_class",
    "prediction_step",
    "target_time",
    "error",
    "position_error",
    "position_abs_error",
    "pixel_mse",
    "mse_z_a",
    "mse_z_b",
    "mse_a_b",
    "mse_z_m",
    "avg_error",
    "lower_bound",
    "rhs",
    "residual",
    "identity_pass",
    "common_prediction",
    "midpoint_reaches_bound",
    "lower_bound_positive",
    "decision",
    "source_sha256_a",
    "protected_tail_sha256_a",
    "target_sha256_a",
    "source_sha256_b",
    "protected_tail_sha256_b",
    "target_sha256_b",
    "max_abs_position_error",
    "note",
)

FAILURE_FIELDS = (
    "case",
    "suite",
    "mechanism",
    "group_id",
    "pair_id",
    "expected_field",
    "observed_field",
    "decision",
    "message",
    "apparent_error_a",
    "apparent_error_b",
    "apparent_avg_error",
    "lower_bound",
    "max_abs_output_diff",
    "details",
)


class CalibrationError(ValueError):
    """An E1 calibration or manifest error tied to a field."""

    def __init__(self, field: str, message: str) -> None:
        self.field = field
        self.message = message
        super().__init__(f"field {field}: {message}")


@dataclass(frozen=True)
class LowerBoundComponents:
    """Float64 MSE terms for one equal-weight pair identity."""

    mse_z_a: float
    mse_z_b: float
    mse_a_b: float
    mse_z_m: float
    avg_error: float
    lower_bound: float
    rhs: float
    residual: float
    identity_pass: bool
    midpoint_reaches_bound: bool


def _as_double_array(values: object, *, field_name: str) -> array:
    if isinstance(values, (str, bytes)):
        raise CalibrationError(field_name, "must be a numeric sequence")
    if isinstance(values, array):
        if values.typecode == "d":
            work = values
        elif values.typecode == "f":
            work = array("d", values)
        else:
            raise CalibrationError(field_name, "must contain real numbers")
    else:
        if not isinstance(values, Sequence):
            raise CalibrationError(field_name, "must be a sequence of real numbers")
        try:
            work = array("d", (float(value) for value in values))
        except (TypeError, ValueError):
            raise CalibrationError(field_name, "must contain finite real numbers") from None
    if len(work) == 0:
        raise CalibrationError("shape", f"{field_name} must not be empty")
    for index, value in enumerate(work):
        if not math.isfinite(value):
            raise CalibrationError(
                "finite",
                f"{field_name}[{index}] must be finite",
            )
    return work


def _mse_double(left: array, right: array) -> float:
    if len(left) != len(right):
        raise CalibrationError("shape", "MSE operands must have equal lengths")
    return math.fsum(
        (left_value - right_value) * (left_value - right_value)
        for left_value, right_value in zip(left, right)
    ) / len(left)


def _components_from_double(
    a: array,
    b: array,
    z: array,
    *,
    tolerance: float,
) -> LowerBoundComponents:
    if not (len(a) == len(b) == len(z)):
        raise CalibrationError("shape", "A, B, and Z must have equal lengths")
    midpoint = array("d", ((a_value + b_value) * 0.5 for a_value, b_value in zip(a, b)))
    mse_a_b = _mse_double(a, b)
    lower_bound = mse_a_b / 4.0
    mse_z_a = _mse_double(z, a)
    mse_z_b = _mse_double(z, b)
    mse_z_m = _mse_double(z, midpoint)
    avg_error = (mse_z_a + mse_z_b) / 2.0
    rhs = mse_z_m + lower_bound
    residual = abs(avg_error - rhs)
    return LowerBoundComponents(
        mse_z_a=mse_z_a,
        mse_z_b=mse_z_b,
        mse_a_b=mse_a_b,
        mse_z_m=mse_z_m,
        avg_error=avg_error,
        lower_bound=lower_bound,
        rhs=rhs,
        residual=residual,
        identity_pass=residual <= tolerance,
        midpoint_reaches_bound=(
            abs(mse_z_m) <= tolerance
            and abs(mse_z_a - lower_bound) <= tolerance
            and abs(mse_z_b - lower_bound) <= tolerance
        ),
    )


def lower_bound_components(
    a: Sequence[float],
    b: Sequence[float],
    z: Sequence[float],
    *,
    tolerance: float = IDENTITY_TOLERANCE,
) -> LowerBoundComponents:
    """Compute the E1 identity terms for equal-length float64 arrays.

    The arguments are A, B, and a single common prediction Z.  This lower-level
    helper also supports the independent hand scalar test.
    """

    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise CalibrationError("tolerance", "must be finite and non-negative")
    a_values = _as_double_array(a, field_name="a")
    b_values = _as_double_array(b, field_name="b")
    z_values = _as_double_array(z, field_name="z")
    return _components_from_double(
        a_values,
        b_values,
        z_values,
        tolerance=tolerance,
    )


def max_abs_difference(left: array, right: array) -> float:
    if len(left) != len(right):
        raise CalibrationError("shape", "prediction outputs must have equal lengths")
    return max(
        (abs(left_value - right_value) for left_value, right_value in zip(left, right)),
        default=0.0,
    )


def validate_common_prediction(
    z_a: Sequence[float],
    z_b: Sequence[float],
) -> array:
    """Reject paired outputs that are not one common prediction."""

    left = _as_double_array(z_a, field_name="z_a")
    right = _as_double_array(z_b, field_name="z_b")
    if len(left) != len(right):
        raise CalibrationError("shape", "paired prediction outputs have different shapes")
    if left != right:
        difference = max_abs_difference(left, right)
        raise CalibrationError(
            "common_prediction",
            "paired outputs differ; a common-input prediction must be identical "
            f"for both members (max abs difference {difference:.6g})",
        )
    return left


def evaluate_common_pair(
    a: Sequence[float],
    b: Sequence[float],
    z_a: Sequence[float],
    z_b: Sequence[float],
    *,
    tolerance: float = IDENTITY_TOLERANCE,
) -> LowerBoundComponents:
    """Require one common Z for both sides and evaluate the identity."""

    a_values = _as_double_array(a, field_name="a")
    b_values = _as_double_array(b, field_name="b")
    z_a_values = _as_double_array(z_a, field_name="z_a")
    z_b_values = _as_double_array(z_b, field_name="z_b")
    if not (
        len(a_values)
        == len(b_values)
        == len(z_a_values)
        == len(z_b_values)
    ):
        raise CalibrationError("shape", "A, B, Z_A, and Z_B must have equal lengths")
    validate_common_prediction(z_a_values, z_b_values)
    return _components_from_double(
        a_values,
        b_values,
        z_a_values,
        tolerance=tolerance,
    )


def _future_array(sample: Any, *, field_name: str = "target") -> array:
    target = sample.target
    values = _as_double_array(target, field_name=field_name)
    if len(values) != FUTURE_ELEMENTS:
        raise CalibrationError(
            "shape",
            f"{field_name} must contain {FUTURE_STEP_COUNT} future frames",
        )
    return values


def _generator_version(mechanism: str) -> str:
    if mechanism in ("SYN-01", "SYN-02"):
        return B1_GENERATOR_VERSION
    if mechanism == "SYN-03":
        return B2_GENERATOR_VERSION
    raise CalibrationError("mechanism", f"unsupported mechanism {mechanism!r}")


def _validate_member_identity(group: Any, member: Any) -> None:
    label = getattr(member, "sample_id", "?")
    if getattr(member, "mechanism", None) != group.mechanism:
        raise CalibrationError(
            "mechanism",
            f"member {label!r} does not match its group",
        )
    checks = (
        ("group_id", getattr(member, "group_id", None), group.group_id),
        ("group_index", getattr(member, "group_index", None), group.group_index),
        ("pair_id", getattr(member, "pair_id", None), group.pair_id),
        ("split", getattr(member, "split", None), "dev"),
        ("fixed_example", getattr(member, "fixed_example", None), group.fixed_example),
    )
    for field_name, actual, expected in checks:
        if actual != expected:
            if field_name == "split":
                message = f"member {label!r} must use the dev split"
            else:
                message = f"member {label!r} does not match its group"
            raise CalibrationError(field_name, message)
    if type(getattr(member, "fixed_example", None)) is not bool:
        raise CalibrationError("fixed_example", "member fixed_example must be a boolean")


def _resolve_suite(group: Any, suite: str | None) -> str:
    fixed_example = getattr(group, "fixed_example", None)
    if type(fixed_example) is not bool:
        raise CalibrationError("fixed_example", "group fixed_example must be a boolean")
    expected = "fixed" if fixed_example else "dev"
    if suite is None:
        return expected
    if suite not in ("fixed", "dev"):
        raise CalibrationError("suite", "suite must be 'fixed' or 'dev'")
    if suite != expected:
        raise CalibrationError(
            "suite",
            f"explicit suite {suite!r} conflicts with group.fixed_example="
            f"{fixed_example}; expected {expected!r}",
        )
    return suite


def _validate_group_structure(
    group: Any,
    *,
    suite: str | None,
) -> tuple[str, tuple[Any, ...]]:
    mechanism = getattr(group, "mechanism", None)
    if mechanism not in CALIBRATION_MECHANISMS:
        raise CalibrationError("mechanism", f"unsupported mechanism {mechanism!r}")
    if getattr(group, "split", None) != "dev":
        raise CalibrationError(
            "split",
            "E1 uses only the dev split; fixed examples also have underlying split dev",
        )
    group_id = getattr(group, "group_id", None)
    if not isinstance(group_id, str) or not group_id:
        raise CalibrationError("group_id", "group.group_id must be a non-empty string")
    resolved_suite = _resolve_suite(group, suite)
    members = tuple(getattr(group, "members", ()))
    expected_count = 1 if mechanism == "SYN-01" else 2
    if len(members) != expected_count:
        noun = "member" if expected_count == 1 else "members"
        raise CalibrationError(
            "pair",
            f"{mechanism} group {group_id!r} must contain exactly "
            f"{expected_count} {noun}",
        )
    if mechanism in PAIR_MECHANISMS:
        pair_id = getattr(group, "pair_id", None)
        if not isinstance(pair_id, str) or not pair_id:
            raise CalibrationError("pair_id", "a SYN-02/SYN-03 group requires a pair_id")
    expected_weights = (1.0,) if mechanism == "SYN-01" else (0.5, 0.5)
    if tuple(getattr(group, "member_weights", ())) != expected_weights:
        raise CalibrationError(
            "weights",
            f"{mechanism} group member weights must be {expected_weights}",
        )
    member_indices = {getattr(member, "member_index", None) for member in members}
    if member_indices != set(range(expected_count)):
        raise CalibrationError(
            "member_index",
            f"{mechanism} member indices must be {tuple(range(expected_count))}",
        )
    if len({getattr(member, "sample_id", None) for member in members}) != expected_count:
        raise CalibrationError("sample_id", "member sample IDs must be distinct")
    if mechanism in PAIR_MECHANISMS and len(
        {getattr(member, "source_id", None) for member in members}
    ) != 2:
        raise CalibrationError("source_id", "pair source IDs must be distinct")
    for member in members:
        _validate_member_identity(group, member)
        member_index = member.member_index
        if member.member_weight != expected_weights[member_index]:
            raise CalibrationError(
                "weights",
                f"member {getattr(member, 'sample_id', '?')!r} must have weight "
                f"{expected_weights[member_index]}",
            )
    return resolved_suite, members


def _validate_observed_frames(member: Any) -> None:
    label = f"member {getattr(member, 'sample_id', '?')!r}"
    frames = getattr(member, "frames", None)
    if not isinstance(frames, array) or frames.typecode != "f":
        raise CalibrationError("frames", f"{label} frames must be a float32 array")
    expected = TOTAL_FRAMES * FRAME_PIXELS
    if len(frames) != expected:
        raise CalibrationError(
            "shape",
            f"{label} frames must contain {TOTAL_FRAMES} frames of "
            f"{FRAME_PIXELS} values",
        )
    if not all(map(math.isfinite, frames)):
        for index, value in enumerate(frames):
            if not math.isfinite(value):
                frame_index, pixel_index = divmod(index, FRAME_PIXELS)
                raise CalibrationError(
                    "finite",
                    f"{label} frame {frame_index} pixel {pixel_index} must be finite",
                )


def _validate_pair_group(
    group: Any,
    *,
    suite: str | None,
) -> str:
    mechanism = getattr(group, "mechanism", None)
    if mechanism not in PAIR_MECHANISMS:
        raise CalibrationError("mechanism", "pair validation requires SYN-02 or SYN-03")
    resolved_suite, members = _validate_group_structure(group, suite=suite)
    for member in members:
        _validate_observed_frames(member)
    first, second = members
    tail_start = (HISTORY_FRAMES - 2) * FRAME_PIXELS
    tail_stop = HISTORY_FRAMES * FRAME_PIXELS
    if canonical_float32_bytes(first.frames[tail_start:tail_stop]) != canonical_float32_bytes(
        second.frames[tail_start:tail_stop]
    ):
        raise CalibrationError(
            "last_two_frames",
            "the last two observed history frames must be byte-identical as "
            "canonical little-endian float32",
        )
    if not any(
        first.frame(index) != second.frame(index)
        for index in range(HISTORY_FRAMES - 2)
    ):
        raise CalibrationError(
            "early_history",
            "the two members must be distinguishable by numeric values in early history",
        )
    target_a = _future_array(first, field_name="target_a")
    target_b = _future_array(second, field_name="target_b")
    if target_a == target_b:
        raise CalibrationError(
            "future",
            "the two members must have different complete future sequences",
        )
    return resolved_suite


def validate_pair_group(group: Any, *, suite: str | None = None) -> None:
    """Validate SYN-02/SYN-03 group/member identity and observed pair data.

    The checks operate on the actual observed frames.  For SYN-03 this is the
    occluded sequence; unoccluded frames are never inspected.  When ``suite`` is
    omitted it is inferred from ``group.fixed_example``; an explicit value must
    agree with the group and every member.  Fixed examples still use the
    underlying ``dev`` split.
    """

    _validate_pair_group(group, suite=suite)


def _common_last_frame(pair: Any) -> array:
    members = tuple(pair.members)
    if len(members) != 2:
        raise CalibrationError("pair", "pair must contain two members")
    tail_start = (HISTORY_FRAMES - 2) * FRAME_PIXELS
    tail_stop = HISTORY_FRAMES * FRAME_PIXELS
    if canonical_float32_bytes(members[0].frames[tail_start:tail_stop]) != canonical_float32_bytes(
        members[1].frames[tail_start:tail_stop]
    ):
        raise CalibrationError(
            "last_two_frames",
            "the last two observed history frames are not byte-identical",
        )
    return _as_double_array(members[0].frame(9), field_name="last_frame")


def _pair_method_prediction(
    method: str,
    a: array,
    b: array,
    last_frame: array,
) -> array:
    if method == "last_frame_copy":
        return last_frame * FUTURE_STEP_COUNT
    if method == "zero_output":
        return array("d", [0.0]) * len(a)
    if method == "posthoc_midpoint":
        return array(
            "d",
            ((a_value + b_value) * 0.5 for a_value, b_value in zip(a, b)),
        )
    raise CalibrationError("method", f"unsupported pair method {method!r}")


def _hash_fields(sample: Any) -> dict[str, str]:
    hashes = sample.pixel_hashes()
    return {
        "source_sha256": hashes.source_sha256,
        "protected_tail_sha256": hashes.protected_tail_sha256,
        "target_sha256": hashes.target_sha256,
    }


def _base_record(
    group: Any,
    *,
    suite: str,
    mechanism: str,
    record_type: str,
    scope: str,
) -> dict[str, Any]:
    return {
        "suite": suite,
        "split": group.split,
        "mechanism": mechanism,
        "record_type": record_type,
        "scope": scope,
        "group_id": group.group_id,
        "group_index": group.group_index,
        "fixed_example": group.fixed_example,
        "pair_id": group.pair_id,
        "generator_version": _generator_version(mechanism),
        "member_ids": "",
        "sample_id": "",
        "member_index": "",
        "member_weight": "",
        "prediction_step": "",
        "target_time": "",
        "error": "",
        "position_error": "",
        "position_abs_error": "",
        "pixel_mse": "",
        "mse_z_a": "",
        "mse_z_b": "",
        "mse_a_b": "",
        "mse_z_m": "",
        "avg_error": "",
        "lower_bound": "",
        "rhs": "",
        "residual": "",
        "identity_pass": "",
        "common_prediction": "",
        "midpoint_reaches_bound": "",
        "lower_bound_positive": "",
        "decision": "",
        "source_sha256_a": "",
        "protected_tail_sha256_a": "",
        "target_sha256_a": "",
        "source_sha256_b": "",
        "protected_tail_sha256_b": "",
        "target_sha256_b": "",
        "max_abs_position_error": "",
        "note": "",
    }


def _pixel_mse_arrays(left: array, right: array) -> tuple[array, array]:
    left_values = _as_double_array(left, field_name="prediction")
    right_values = _as_double_array(right, field_name="target")
    if len(left_values) != FUTURE_ELEMENTS or len(right_values) != FUTURE_ELEMENTS:
        raise CalibrationError("shape", "analytic controls require ten future frames")
    return left_values, right_values


def _member_analytic_records(
    group: Any,
    *,
    suite: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mechanism = getattr(group, "mechanism", None)
    if mechanism not in MEMBER_METHODS:
        raise CalibrationError("mechanism", "analytic member controls are SYN-01/SYN-02 only")
    resolved_suite, members = _validate_group_structure(group, suite=suite)
    if mechanism == "SYN-02":
        _validate_pair_group(group, suite=resolved_suite)
    else:
        for member in members:
            _validate_observed_frames(member)
    method = MEMBER_METHODS[mechanism]
    steps: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for member in members:
        recovery = (
            recover_constant_velocity(member.frames, member.appearance)
            if mechanism == "SYN-01"
            else recover_constant_acceleration(member.frames, member.appearance)
        )
        true_positions = tuple(member.future_positions)
        predicted_positions = tuple(recovery.positions)
        if len(true_positions) != FUTURE_STEP_COUNT or len(predicted_positions) != FUTURE_STEP_COUNT:
            raise CalibrationError("shape", "analytic recovery must return ten future steps")
        target_values = _future_array(member, field_name="target")
        rendered_values, target_values = _pixel_mse_arrays(
            recovery.rendered_frames,
            target_values,
        )
        hashes = _hash_fields(member)
        position_errors = [
            predicted - true
            for predicted, true in zip(predicted_positions, true_positions)
        ]
        step_mse = [
            _mse_double(
                rendered_values[step * FRAME_PIXELS : (step + 1) * FRAME_PIXELS],
                target_values[step * FRAME_PIXELS : (step + 1) * FRAME_PIXELS],
            )
            for step in range(FUTURE_STEP_COUNT)
        ]
        whole_mse = _mse_double(rendered_values, target_values)
        max_abs_position_error = max(
            (abs(error) for error in position_errors),
            default=0.0,
        )
        decision = (
            max_abs_position_error <= POSITION_TOLERANCE
            and whole_mse <= PIXEL_MSE_TOLERANCE
        )
        for step in range(FUTURE_STEP_COUNT):
            record = _base_record(
                group,
                suite=resolved_suite,
                mechanism=mechanism,
                record_type="member_analytic",
                scope="step",
            )
            record.update(
                {
                    "member_ids": member.sample_id,
                    "sample_id": member.sample_id,
                    "member_index": member.member_index,
                    "member_weight": member.member_weight,
                    "method": method,
                    "method_class": MEMBER_METHOD_CLASS,
                    "prediction_step": step + 1,
                    "target_time": step + 1,
                    "error": step_mse[step],
                    "position_error": position_errors[step],
                    "position_abs_error": abs(position_errors[step]),
                    "pixel_mse": step_mse[step],
                    "decision": "pass" if decision else "fail",
                    "source_sha256_a": hashes["source_sha256"],
                    "protected_tail_sha256_a": hashes["protected_tail_sha256"],
                    "target_sha256_a": hashes["target_sha256"],
                    "note": (
                        "member-specific analytic repaint using the given appearance; "
                        "not a trained model; future frames are post-hoc only"
                    ),
                }
            )
            steps.append(record)
        summary = _base_record(
            group,
            suite=resolved_suite,
            mechanism=mechanism,
            record_type="member_analytic",
            scope="whole",
        )
        summary.update(
            {
                "member_ids": member.sample_id,
                "sample_id": member.sample_id,
                "member_index": member.member_index,
                "member_weight": member.member_weight,
                "method": method,
                "method_class": MEMBER_METHOD_CLASS,
                "prediction_step": "all",
                "target_time": "all",
                "error": whole_mse,
                "pixel_mse": whole_mse,
                "decision": "pass" if decision else "fail",
                "source_sha256_a": hashes["source_sha256"],
                "protected_tail_sha256_a": hashes["protected_tail_sha256"],
                "target_sha256_a": hashes["target_sha256"],
                "max_abs_position_error": max_abs_position_error,
                "note": (
                    "member-specific analytic repaint using the given appearance; "
                    "not a trained model; future frames are post-hoc only"
                ),
            }
        )
        summaries.append(summary)
    return steps, summaries


def _pair_method_records(
    group: Any,
    *,
    suite: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mechanism = getattr(group, "mechanism", None)
    if mechanism not in PAIR_MECHANISMS:
        raise CalibrationError("mechanism", "pair lower-bound methods require SYN-02/SYN-03")
    resolved_suite = _validate_pair_group(group, suite=suite)
    members = tuple(group.members)
    a_values = _future_array(members[0], field_name="target_a")
    b_values = _future_array(members[1], field_name="target_b")
    if a_values == b_values:
        raise CalibrationError("future", "pair targets must differ")
    last_frame = _common_last_frame(group)
    hashes_a = _hash_fields(members[0])
    hashes_b = _hash_fields(members[1])
    steps: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for method in PAIR_METHODS:
        z_values = _pair_method_prediction(method, a_values, b_values, last_frame)
        whole = evaluate_common_pair(
            a_values,
            b_values,
            z_values,
            z_values,
        )
        whole_lower_positive = whole.lower_bound > 0.0
        midpoint_required = method == "posthoc_midpoint"
        whole_decision = (
            whole.identity_pass
            and whole_lower_positive
            and (whole.midpoint_reaches_bound if midpoint_required else True)
        )
        for step in range(FUTURE_STEP_COUNT):
            start = step * FRAME_PIXELS
            stop = (step + 1) * FRAME_PIXELS
            components = lower_bound_components(
                a_values[start:stop],
                b_values[start:stop],
                z_values[start:stop],
            )
            step_decision = components.identity_pass and (
                not midpoint_required or components.midpoint_reaches_bound
            )
            record = _base_record(
                group,
                suite=resolved_suite,
                mechanism=mechanism,
                record_type="pair_lower_bound",
                scope="step",
            )
            record.update(
                {
                    "member_ids": f"{members[0].sample_id}|{members[1].sample_id}",
                    "method": method,
                    "method_class": PAIR_METHOD_CLASSES[method],
                    "prediction_step": step + 1,
                    "target_time": step + 1,
                    "error": components.avg_error,
                    "mse_z_a": components.mse_z_a,
                    "mse_z_b": components.mse_z_b,
                    "mse_a_b": components.mse_a_b,
                    "mse_z_m": components.mse_z_m,
                    "avg_error": components.avg_error,
                    "lower_bound": components.lower_bound,
                    "rhs": components.rhs,
                    "residual": components.residual,
                    "identity_pass": components.identity_pass,
                    "common_prediction": True,
                    "midpoint_reaches_bound": components.midpoint_reaches_bound,
                    "lower_bound_positive": components.lower_bound > 0.0,
                    "decision": "pass" if step_decision else "fail",
                    "source_sha256_a": hashes_a["source_sha256"],
                    "protected_tail_sha256_a": hashes_a["protected_tail_sha256"],
                    "target_sha256_a": hashes_a["target_sha256"],
                    "source_sha256_b": hashes_b["source_sha256"],
                    "protected_tail_sha256_b": hashes_b["protected_tail_sha256"],
                    "target_sha256_b": hashes_b["target_sha256"],
                    "note": (
                        "posthoc midpoint uses both targets and is a reference, not a model"
                        if midpoint_required
                        else "common prediction uses only shared observed history"
                    ),
                }
            )
            steps.append(record)
        summary = _base_record(
            group,
            suite=resolved_suite,
            mechanism=mechanism,
            record_type="pair_lower_bound",
            scope="whole",
        )
        summary.update(
            {
                "member_ids": f"{members[0].sample_id}|{members[1].sample_id}",
                "method": method,
                "method_class": PAIR_METHOD_CLASSES[method],
                "prediction_step": "all",
                "target_time": "all",
                "error": whole.avg_error,
                "mse_z_a": whole.mse_z_a,
                "mse_z_b": whole.mse_z_b,
                "mse_a_b": whole.mse_a_b,
                "mse_z_m": whole.mse_z_m,
                "avg_error": whole.avg_error,
                "lower_bound": whole.lower_bound,
                "rhs": whole.rhs,
                "residual": whole.residual,
                "identity_pass": whole.identity_pass,
                "common_prediction": True,
                "midpoint_reaches_bound": whole.midpoint_reaches_bound,
                "lower_bound_positive": whole_lower_positive,
                "decision": "pass" if whole_decision else "fail",
                "source_sha256_a": hashes_a["source_sha256"],
                "protected_tail_sha256_a": hashes_a["protected_tail_sha256"],
                "target_sha256_a": hashes_a["target_sha256"],
                "source_sha256_b": hashes_b["source_sha256"],
                "protected_tail_sha256_b": hashes_b["protected_tail_sha256"],
                "target_sha256_b": hashes_b["target_sha256"],
                "note": (
                    "posthoc midpoint uses both targets and is a reference, not a model"
                    if midpoint_required
                    else "common prediction uses only shared observed history"
                ),
            }
        )
        summaries.append(summary)
    return steps, summaries


def pair_lower_bound_records(
    group: Any,
    *,
    suite: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return step and whole records for one SYN-02/SYN-03 pair.

    Group/member identities, the dev split, frame shape/finiteness, and pair
    conditions are validated before any record is produced.  When ``suite`` is
    omitted it is inferred from ``group.fixed_example``; an explicit conflict or
    unsupported suite name raises ``CalibrationError``.
    """

    return _pair_method_records(group, suite=suite)


def member_analytic_records(
    group: Any,
    *,
    suite: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return step and whole records for SYN-01/SYN-02 member controls.

    Group/member identities, the dev split, and observed frame shape/finiteness
    are validated before any record is produced.  When ``suite`` is omitted it
    is inferred from ``group.fixed_example``; an explicit conflict or
    unsupported suite name raises ``CalibrationError``.
    """

    return _member_analytic_records(group, suite=suite)


def _fixed_groups() -> list[tuple[str, Any]]:
    return [
        ("SYN-01", b1.generate_fixed_group("SYN-01")),
        ("SYN-02", b1.generate_fixed_group("SYN-02")),
        ("SYN-03", b2.generate_fixed_group()),
    ]


def _dev_groups(limit: int) -> Iterable[tuple[str, Any]]:
    if limit <= 0:
        return
    for mechanism in ("SYN-01", "SYN-02"):
        for group in b1.iter_groups(mechanism, "dev", limit=limit):
            yield mechanism, group
    for group in b2.iter_groups("dev", limit=limit):
        yield "SYN-03", group


def resolve_dev_limit(dev_limit: int, *, all_dev: bool = False) -> int:
    if all_dev:
        return ALL_DEV_LIMIT
    if type(dev_limit) is not int:
        raise CalibrationError("dev_limit", "must be a strict integer")
    if not 0 <= dev_limit <= ALL_DEV_LIMIT:
        raise CalibrationError("dev_limit", "must be in 0..128")
    return dev_limit


def run_calibration(
    *,
    dev_limit: int = DEFAULT_DEV_LIMIT,
    all_dev: bool = False,
) -> dict[str, Any]:
    """Run fixed-example and dev E1 calibration, loading one group at a time."""

    effective_limit = resolve_dev_limit(dev_limit, all_dev=all_dev)
    step_records: list[dict[str, Any]] = []
    summary_records: list[dict[str, Any]] = []
    fixed_counts: Counter[str] = Counter()
    dev_counts: Counter[str] = Counter()

    def process(group: Any, *, suite: str, mechanism: str) -> None:
        if suite == "fixed":
            fixed_counts[mechanism] += 1
        elif suite == "dev":
            dev_counts[mechanism] += 1
        else:
            raise CalibrationError("suite", "must be fixed or dev")
        if mechanism in MEMBER_METHODS:
            member_steps, member_summaries = _member_analytic_records(
                group,
                suite=suite,
            )
            step_records.extend(member_steps)
            summary_records.extend(member_summaries)
        if mechanism in PAIR_MECHANISMS:
            pair_steps, pair_summaries = _pair_method_records(
                group,
                suite=suite,
            )
            step_records.extend(pair_steps)
            summary_records.extend(pair_summaries)

    for mechanism, group in _fixed_groups():
        process(group, suite="fixed", mechanism=mechanism)
    for mechanism, group in _dev_groups(effective_limit):
        process(group, suite="dev", mechanism=mechanism)

    failures = build_failure_examples()
    normal_all_pass = all(
        record["decision"] == "pass"
        for record in step_records + summary_records
    )
    failures_all_rejected = all(
        record["decision"] == "rejected"
        for record in failures
    )
    max_residual = max(
        (
            float(record["residual"])
            for record in summary_records
            if record["record_type"] == "pair_lower_bound"
        ),
        default=0.0,
    )
    max_position_error = max(
        (
            float(record["max_abs_position_error"])
            for record in summary_records
            if record["record_type"] == "member_analytic"
        ),
        default=0.0,
    )
    max_pixel_mse = max(
        (
            float(record["pixel_mse"])
            for record in summary_records
            if record["record_type"] == "member_analytic"
        ),
        default=0.0,
    )
    metadata = {
        "stage": CALIBRATION_STAGE,
        "identity_tolerance": IDENTITY_TOLERANCE,
        "position_tolerance": POSITION_TOLERANCE,
        "pixel_mse_tolerance": PIXEL_MSE_TOLERANCE,
        "dev_limit": effective_limit,
        "all_dev": bool(all_dev),
        "fixed_group_counts": {key: fixed_counts.get(key, 0) for key in CALIBRATION_MECHANISMS},
        "dev_group_counts": {key: dev_counts.get(key, 0) for key in CALIBRATION_MECHANISMS},
        "step_rows": len(step_records),
        "summary_rows": len(summary_records),
        "failure_rows": len(failures),
        "max_residual": max_residual,
        "max_abs_position_error": max_position_error,
        "max_pixel_mse": max_pixel_mse,
        "normal_all_pass": normal_all_pass,
        "failures_all_rejected": failures_all_rejected,
        "generator_versions": {
            "SYN-01": B1_GENERATOR_VERSION,
            "SYN-02": B1_GENERATOR_VERSION,
            "SYN-03": B2_GENERATOR_VERSION,
        },
        "scope": "fixed examples and dev only; no pilot_check and no model training",
    }
    return {
        "step_records": step_records,
        "summary_records": summary_records,
        "failure_records": failures,
        "metadata": metadata,
    }


def _group_replace(group: Any, **updates: Any) -> Any:
    return replace(group, **updates)


def _failure_record(
    *,
    case: str,
    mechanism: str,
    group_id: str,
    pair_id: str,
    expected_field: str,
    observed_field: str,
    decision: str,
    message: str,
    apparent_error_a: Any = "",
    apparent_error_b: Any = "",
    apparent_avg_error: Any = "",
    lower_bound: Any = "",
    max_abs_output_diff: Any = "",
    details: str = "",
) -> dict[str, Any]:
    return {
        "case": case,
        "suite": "fixed",
        "mechanism": mechanism,
        "group_id": group_id,
        "pair_id": pair_id,
        "expected_field": expected_field,
        "observed_field": observed_field,
        "decision": decision,
        "message": message,
        "apparent_error_a": apparent_error_a,
        "apparent_error_b": apparent_error_b,
        "apparent_avg_error": apparent_avg_error,
        "lower_bound": lower_bound,
        "max_abs_output_diff": max_abs_output_diff,
        "details": details,
    }


def _reject_failure(
    function,
    *args: Any,
    **kwargs: Any,
) -> tuple[str, str]:
    try:
        function(*args, **kwargs)
    except CalibrationError as error:
        return error.field, error.message
    raise CalibrationError(
        "failure_example",
        f"a required failure example was not rejected by {function.__name__}",
    )


def build_failure_examples() -> list[dict[str, Any]]:
    """Build explicit rejected controls, separate from normal calibration rows."""

    records: list[dict[str, Any]] = []
    fixed = {
        mechanism: group
        for mechanism, group in _fixed_groups()
    }
    for mechanism in PAIR_MECHANISMS:
        group = fixed[mechanism]
        validate_pair_group(group)
        members = tuple(group.members)
        a_values = _future_array(members[0], field_name="target_a")
        b_values = _future_array(members[1], field_name="target_b")
        try:
            evaluate_common_pair(a_values, b_values, a_values, b_values)
        except CalibrationError as error:
            message = error.message
            field_name = error.field
        else:
            raise CalibrationError(
                "failure_example",
                f"target-specific A/B outputs were not rejected for {mechanism}",
            )
        apparent_a = _mse_double(a_values, a_values)
        apparent_b = _mse_double(b_values, b_values)
        record = _failure_record(
            case=f"future_read_A_B_{mechanism.lower().replace('-', '')}",
            mechanism=mechanism,
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="common_prediction",
            observed_field=field_name,
            decision="rejected" if field_name == "common_prediction" else "not_rejected",
            message=message,
            apparent_error_a=apparent_a,
            apparent_error_b=apparent_b,
            apparent_avg_error=(apparent_a + apparent_b) / 2.0,
            lower_bound=_mse_double(a_values, b_values) / 4.0,
            max_abs_output_diff=max_abs_difference(a_values, b_values),
            details=(
                "target-specific predictions A and B have apparent zero errors but "
                "different outputs; common-prediction condition rejects them"
            ),
        )
        records.append(record)

    group = fixed["SYN-03"]
    members = tuple(group.members)
    tampered_frames = array("f", members[1].frames)
    tampered_frames[
        (HISTORY_FRAMES - 1) * FRAME_PIXELS : HISTORY_FRAMES * FRAME_PIXELS
    ] = array("f", [0.0]) * FRAME_PIXELS
    tampered = _group_replace(
        group,
        members=(members[0], replace(members[1], frames=tampered_frames)),
    )
    field_name, message = _reject_failure(validate_pair_group, tampered)
    records.append(
        _failure_record(
            case="last_frame_tamper",
            mechanism="SYN-03",
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="last_two_frames",
            observed_field=field_name,
            decision="rejected" if field_name == "last_two_frames" else "not_rejected",
            message=message,
            details="one member's final history frame was altered after rendering",
        )
    )

    same_target_frames = array("f", members[1].frames)
    same_target_frames[10 * FRAME_PIXELS :] = members[0].frames[10 * FRAME_PIXELS :]
    same_target = _group_replace(
        group,
        members=(members[0], replace(members[1], frames=same_target_frames)),
    )
    field_name, message = _reject_failure(validate_pair_group, same_target)
    records.append(
        _failure_record(
            case="same_target",
            mechanism="SYN-03",
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="future",
            observed_field=field_name,
            decision="rejected" if field_name == "future" else "not_rejected",
            message=message,
            lower_bound=0.0,
            details="both future sequences are identical; the full lower bound is zero",
        )
    )

    misaligned = _group_replace(
        group,
        members=(
            members[0],
            replace(members[1], group_id="syn03-dev-misaligned"),
        ),
    )
    field_name, message = _reject_failure(validate_pair_group, misaligned)
    records.append(
        _failure_record(
            case="pair_misalignment",
            mechanism="SYN-03",
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="group_id",
            observed_field=field_name,
            decision="rejected" if field_name == "group_id" else "not_rejected",
            message=message,
            details="one member was aligned to a different group",
        )
    )

    unequal = _group_replace(
        group,
        members=(
            replace(members[0], member_weight=0.6),
            replace(members[1], member_weight=0.4),
        ),
        member_weights=(0.6, 0.4),
    )
    field_name, message = _reject_failure(validate_pair_group, unequal)
    records.append(
        _failure_record(
            case="non_equal_weights",
            mechanism="SYN-03",
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="weights",
            observed_field=field_name,
            decision="rejected" if field_name == "weights" else "not_rejected",
            message=message,
            details="member weights are 0.6 and 0.4 instead of 0.5 and 0.5",
        )
    )

    missing = _group_replace(
        group,
        members=(members[0],),
        member_weights=(0.5,),
    )
    field_name, message = _reject_failure(validate_pair_group, missing)
    records.append(
        _failure_record(
            case="missing_member",
            mechanism="SYN-03",
            group_id=group.group_id,
            pair_id=group.pair_id,
            expected_field="pair",
            observed_field=field_name,
            decision="rejected" if field_name == "pair" else "not_rejected",
            message=message,
            details="the second member is missing",
        )
    )

    field_name, message = _reject_failure(
        lower_bound_components,
        [0.0, 1.0],
        [0.0, 1.0],
        [0.0],
    )
    records.append(
        _failure_record(
            case="wrong_shape",
            mechanism="",
            group_id="",
            pair_id="",
            expected_field="shape",
            observed_field=field_name,
            decision="rejected" if field_name == "shape" else "not_rejected",
            message=message,
            details="Z has a different shape from A and B",
        )
    )

    field_name, message = _reject_failure(
        lower_bound_components,
        [0.0, float("nan")],
        [0.0, 1.0],
        [0.0, 0.0],
    )
    records.append(
        _failure_record(
            case="nan_value",
            mechanism="",
            group_id="",
            pair_id="",
            expected_field="finite",
            observed_field=field_name,
            decision="rejected" if field_name == "finite" else "not_rejected",
            message=message,
            details="a target entry is NaN",
        )
    )
    return records


def _write_csv(path: Path, records: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fields})


def _max_residual(records: Iterable[Mapping[str, Any]]) -> float:
    return max(
        (
            float(record["residual"])
            for record in records
            if record["record_type"] == "pair_lower_bound" and record["scope"] == "whole"
        ),
        default=0.0,
    )


def _zero_bound_counts(
    pair_steps: Sequence[Mapping[str, Any]],
) -> tuple[int | None, int | None]:
    """Count zero lower bounds once per group-step and once per method row.

    Pair methods of a group-step share the same targets, so their lower bounds
    must agree.  The deduplicated count is the reporting unit; the method-row
    count is retained only as a separately labeled count of per-method CSV rows.
    """

    if not pair_steps:
        return None, None
    grouped: dict[tuple[str, str, str, int], dict[str, float]] = {}
    for record in pair_steps:
        prediction_step = record.get("prediction_step")
        if type(prediction_step) is not int:
            raise CalibrationError(
                "lower_bound_consistency",
                "pair lower-bound step records require an integer prediction_step",
            )
        key = (
            str(record.get("suite", "")),
            str(record.get("mechanism", "")),
            str(record.get("group_id", "")),
            prediction_step,
        )
        method = str(record.get("method", ""))
        methods = grouped.setdefault(key, {})
        if method in methods:
            raise CalibrationError(
                "lower_bound_consistency",
                f"duplicate pair method {method!r} for group-step {key!r}",
            )
        methods[method] = float(record["lower_bound"])
    zero_group_steps = 0
    zero_method_rows = 0
    expected_methods = set(PAIR_METHODS)
    for key, methods in grouped.items():
        if set(methods) != expected_methods:
            raise CalibrationError(
                "lower_bound_consistency",
                f"group-step {key!r} must contain all pair methods {PAIR_METHODS}",
            )
        values = tuple(methods[method] for method in PAIR_METHODS)
        if any(value != values[0] for value in values[1:]):
            raise CalibrationError(
                "lower_bound_consistency",
                f"same group-step {key!r} reports different lower bounds across "
                f"methods: {methods!r}",
            )
        if values[0] == 0.0:
            zero_group_steps += 1
            zero_method_rows += len(methods)
    return zero_group_steps, zero_method_rows


def _check_table(run: Mapping[str, Any]) -> str:
    summaries = list(run["summary_records"])
    step_records = list(run["step_records"])
    metadata = run["metadata"]
    lines = [
        "# E1 synthetic analytic calibration — check table",
        "",
        f"Stage: `{metadata['stage']}`.  Scope: fixed examples and dev only; "
        "no pilot_check, no training, no model.",
        "",
        f"Identity tolerance: `{metadata['identity_tolerance']:.1e}`; "
        f"position tolerance: `{metadata['position_tolerance']:.1e}`; "
        f"member pixel-MSE tolerance: `{metadata['pixel_mse_tolerance']:.1e}`.",
        "",
    ]
    for suite in ("fixed", "dev"):
        suite_summaries = [record for record in summaries if record["suite"] == suite]
        suite_steps = [record for record in step_records if record["suite"] == suite]
        lines.append(f"## {suite}")
        if not suite_summaries:
            lines.append("")
            lines.append("No records.")
            lines.append("")
            continue
        lines.append("")
        if suite == "dev":
            lines.append(
                f"Dev groups selected per mechanism: "
                f"`{metadata['dev_limit']}`"
                + (" (all dev)." if metadata["all_dev"] else ".")
            )
            lines.append("")
        lines.append(
            "| mechanism | groups | member controls | pair methods | max residual | "
            "member max position error | member max pixel MSE | zero-bound group-steps | "
            "zero-bound method rows | result |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"
        )
        for mechanism in CALIBRATION_MECHANISMS:
            selected = [
                record for record in suite_summaries if record["mechanism"] == mechanism
            ]
            selected_steps = [
                record for record in suite_steps if record["mechanism"] == mechanism
            ]
            groups = {record["group_id"] for record in selected}
            member_records = [
                record for record in selected if record["record_type"] == "member_analytic"
            ]
            pair_records = [
                record for record in selected if record["record_type"] == "pair_lower_bound"
            ]
            pair_steps = [
                record
                for record in selected_steps
                if record["record_type"] == "pair_lower_bound"
            ]
            max_residual = max(
                (
                    float(record["residual"])
                    for record in pair_records
                ),
                default=0.0,
            )
            max_position = max(
                (
                    float(record["max_abs_position_error"])
                    for record in member_records
                ),
                default=0.0,
            )
            max_pixel = max(
                (
                    float(record["pixel_mse"])
                    for record in member_records
                ),
                default=0.0,
            )
            zero_group_steps, zero_method_rows = _zero_bound_counts(pair_steps)
            zero_steps_text = "N/A" if zero_group_steps is None else str(zero_group_steps)
            zero_method_text = "N/A" if zero_method_rows is None else str(zero_method_rows)
            passed = all(record["decision"] == "pass" for record in selected)
            lines.append(
                f"| {mechanism} | {len(groups)} | {len(member_records)} | "
                f"{len(pair_records)} | {max_residual:.3e} | {max_position:.3e} | "
                f"{max_pixel:.3e} | {zero_steps_text} | {zero_method_text} | "
                f"{'pass' if passed else 'fail'} |"
            )
        lines.append("")
    lines.append(
        "Normal summaries are separated by suite in the CSV files.  Failure "
        "examples are listed separately in `e1_failures.csv`; they are not "
        "mixed into the normal table."
    )
    lines.append("")
    lines.append(
        "Count units: zero-bound group-steps deduplicate pair methods by "
        "(suite, mechanism, group_id, prediction_step) after confirming that the "
        "same group-step reports the same lower bound for all three methods.  "
        "Zero-bound method rows count the per-method CSV rows separately.  SYN-01 "
        "has no pair lower bounds, so both counts are N/A."
    )
    lines.append("")
    lines.append(
        "Figure note: the post-hoc midpoint is computed from both future targets; "
        "it is a post-hoc mathematical reference only and is not a common-input "
        "prediction.  Analytic member controls use the given appearance for "
        "repainting and are not trained models."
    )
    lines.append("")
    return "\n".join(lines)


def write_evidence(
    run: Mapping[str, Any],
    output_dir: str | Path,
) -> Path:
    """Write all E1 evidence to a new directory; never overwrite."""

    path = Path(output_dir)
    if path.exists():
        raise CalibrationError(
            "output",
            f"refusing to overwrite existing output path {str(path)!r}",
        )
    path.mkdir(parents=True, exist_ok=False)
    for suite in ("fixed", "dev"):
        step_records = [
            record for record in run["step_records"] if record["suite"] == suite
        ]
        summary_records = [
            record for record in run["summary_records"] if record["suite"] == suite
        ]
        if step_records:
            _write_csv(
                path / f"e1_steps_{suite}.csv",
                step_records,
                E1_FIELDS,
            )
        if summary_records:
            _write_csv(
                path / f"e1_summary_{suite}.csv",
                summary_records,
                E1_FIELDS,
            )
    _write_csv(
        path / "e1_failures.csv",
        run["failure_records"],
        FAILURE_FIELDS,
    )
    (path / "check_table.md").write_text(
        _check_table(run),
        encoding="utf-8",
        newline="\n",
    )
    (path / "run_metadata.json").write_text(
        json.dumps(run["metadata"], indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    from .plot_calibration import build_calibration_svg

    (path / "e1_calibration.svg").write_text(
        build_calibration_svg(
            run["summary_records"],
            run["failure_records"],
            run["metadata"],
        ),
        encoding="utf-8",
        newline="\n",
    )
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m temporal_review.calibration",
        description=(
            "E1 analytic calibration on fixed SYN-01/SYN-02/SYN-03 examples "
            "and dev groups.  Output is written only to a new explicit directory."
        ),
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new explicit evidence directory; existing paths are refused",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dev-limit",
        type=int,
        default=DEFAULT_DEV_LIMIT,
        help="dev groups per mechanism; default 2",
    )
    group.add_argument(
        "--all-dev",
        action="store_true",
        help="use all 128 dev groups per mechanism",
    )
    args = parser.parse_args(argv)
    try:
        run = run_calibration(
            dev_limit=args.dev_limit,
            all_dev=args.all_dev,
        )
        path = write_evidence(run, args.output)
    except (CalibrationError, OSError) as error:
        print(f"calibration_error: {error}", file=sys.stderr)
        return 2
    metadata = run["metadata"]
    print(
        "calibration_ok "
        f"output={path} stage={metadata['stage']} "
        f"fixed={metadata['fixed_group_counts']} dev={metadata['dev_group_counts']} "
        f"max_residual={metadata['max_residual']:.3e} "
        f"normal_all_pass={metadata['normal_all_pass']} "
        f"failures_all_rejected={metadata['failures_all_rejected']}"
    )
    return 0 if metadata["normal_all_pass"] and metadata["failures_all_rejected"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised through CLI tests
    sys.exit(main())
