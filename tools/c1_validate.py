#!/usr/bin/env python3
"""C1 synthetic engineering validation and per-step evidence writer.

This is deliberately not an A4 run, not a training run, and not a formal-test
evaluation. It evaluates only B1 fixed/dev synthetic fixtures. The prediction
APIs receive history only; targets are read by the independent scoring function.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from temporal_review.baselines import (
    DEFAULT_FLOW_CONFIG,
    LAST_FRAME_COPY_METHOD,
    LINEAR_REFERENCE_INFO,
    LINEAR_REFERENCE_METHOD,
    TWO_FRAME_FLOW_METHOD,
    BaselineError,
    estimate_horn_schunck_flow,
    predict_last_frame_copy,
    predict_linear_syn01_reference,
    predict_two_frame_horn_schunck,
    score_predictions,
    warp_frame_bilinear,
)
from temporal_review.synthetic import (
    GENERATOR_VERSION,
    generate_fixed_group,
    iter_groups,
)

DECLARED_BASE_COMMIT = "d956ee55f44494d8fe7832534f724246fcc93cab"
IMAGE_SIZE = 64
PIXEL_COUNT = IMAGE_SIZE * IMAGE_SIZE

CSV_FIELDS = (
    "record_category",
    "evaluation_scope",
    "mechanism",
    "suite",
    "split",
    "group_id",
    "sample_id",
    "source_id",
    "method",
    "method_class",
    "generic_pixel_method",
    "uses_extra_info",
    "context_length",
    "prediction_step",
    "target_frame_id",
    "mse",
    "mae",
    "exact_match_target",
    "source_sha256",
    "target_sha256",
    "last_two_sha256",
    "prediction_sha256",
    "generator_version",
    "appearance_json",
    "method_parameters_json",
    "extra_info_json",
    "reference_diagnostics_json",
    "sample_parameters_json",
)


def _array_from_sample(sample: Any) -> np.ndarray:
    return np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64)


def _context_batch(sample: Any, context_length: int) -> tuple[np.ndarray, np.ndarray]:
    frames = _array_from_sample(sample)
    history = frames[:context_length] if context_length == 10 else frames[8:10]
    target = frames[10:20]
    return history[None].copy(), target[None].copy()


def _prediction_sha256(prediction: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(prediction, dtype=np.dtype("<f4")).tobytes()
    ).hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _collect_cases(dev_limit: int) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    fixed_syn01 = generate_fixed_group("SYN-01")
    cases.append(
        {
            "mechanism": "SYN-01",
            "suite": "fixed",
            "split": fixed_syn01.split,
            "group": fixed_syn01,
            "sample": fixed_syn01.members[0],
        }
    )
    for group in iter_groups("SYN-01", "dev", limit=dev_limit):
        for sample in group.members:
            cases.append(
                {
                    "mechanism": "SYN-01",
                    "suite": "dev",
                    "split": sample.split,
                    "group": group,
                    "sample": sample,
                }
            )
    fixed_syn02 = generate_fixed_group("SYN-02")
    for sample in fixed_syn02.members:
        cases.append(
            {
                "mechanism": "SYN-02",
                "suite": "fixed",
                "split": sample.split,
                "group": fixed_syn02,
                "sample": sample,
            }
        )
    return cases


def _method_rows(
    *,
    case: Mapping[str, Any],
    context_length: int,
    prediction: np.ndarray,
    target: np.ndarray,
    method: str,
    method_class: str,
    generic_pixel_method: bool,
    uses_extra_info: bool,
    method_parameters: Mapping[str, Any],
    extra_info: Mapping[str, Any] | None,
    reference_diagnostics: Mapping[str, Any] | None,
    sample_hashes: Any,
) -> list[dict[str, Any]]:
    sample = case["sample"]
    group = case["group"]
    scores = score_predictions(prediction, target)
    rows: list[dict[str, Any]] = []
    appearance_json = _json_text(sample.appearance.as_dict())
    sample_parameters_json = _json_text(sample.parameters)
    extra_info_json = _json_text(extra_info) if extra_info is not None else ""
    reference_json = _json_text(reference_diagnostics) if reference_diagnostics is not None else ""
    method_parameters_json = _json_text(method_parameters)
    for step in range(10):
        rows.append(
            {
                "record_category": "c1_validation_not_a4",
                "evaluation_scope": "synthetic_fixture_engineering_validation",
                "mechanism": case["mechanism"],
                "suite": case["suite"],
                "split": case["split"],
                "group_id": group.group_id,
                "sample_id": sample.sample_id,
                "source_id": sample.source_id,
                "method": method,
                "method_class": method_class,
                "generic_pixel_method": generic_pixel_method,
                "uses_extra_info": uses_extra_info,
                "context_length": context_length,
                "prediction_step": step + 1,
                "target_frame_id": 10 + step,
                "mse": float(scores.mse[0, step]),
                "mae": float(scores.mae[0, step]),
                "exact_match_target": bool(np.array_equal(prediction[0, step], target[0, step])),
                "source_sha256": sample_hashes.source_sha256,
                "target_sha256": sample_hashes.target_sha256,
                "last_two_sha256": sample_hashes.protected_tail_sha256,
                "prediction_sha256": _prediction_sha256(prediction),
                "generator_version": GENERATOR_VERSION,
                "appearance_json": appearance_json,
                "method_parameters_json": method_parameters_json,
                "extra_info_json": extra_info_json,
                "reference_diagnostics_json": reference_json,
                "sample_parameters_json": sample_parameters_json,
            }
        )
    return rows


def _flow_diagnostics(case: Mapping[str, Any]) -> dict[str, Any]:
    sample = case["sample"]
    frames = _array_from_sample(sample)
    previous = frames[8, 0]
    current = frames[9, 0]
    u, v = estimate_horn_schunck_flow(previous, current)
    mask = current > 0.0
    object_u = float(u[mask].mean()) if bool(mask.any()) else 0.0
    object_v = float(v[mask].mean()) if bool(mask.any()) else 0.0
    return {
        "mechanism": case["mechanism"],
        "suite": case["suite"],
        "split": case["split"],
        "group_id": case["group"].group_id,
        "sample_id": sample.sample_id,
        "true_history_delta_x_from_generator_metadata": float(
            sample.history_positions[-1] - sample.history_positions[-2]
        ),
        "estimated_mean_u_on_current_object": object_u,
        "estimated_mean_v_on_current_object": object_v,
        "estimated_mean_u_all_pixels": float(u.mean()),
        "max_abs_v_all_pixels": float(np.abs(v).max()),
        "post_hoc_diagnostic_only": True,
        "prediction_used_generator_velocity": False,
    }


def _known_flow_sampling_check() -> dict[str, Any]:
    grid_y, grid_x = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float64)
    frame = np.exp(
        -(((grid_x - 30.0) ** 2 + (grid_y - 30.0) ** 2) / 8.0)
    ).astype(np.float32)
    zeros = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    checks = []
    for label, u_value, v_value, step, expected in (
        ("right", 2.0, 0.0, 1, (30, 32)),
        ("left", -2.0, 0.0, 1, (30, 28)),
        ("down", 0.0, 2.0, 1, (32, 30)),
        ("up", 0.0, -2.0, 1, (28, 30)),
        ("right_step2", 2.0, 0.0, 2, (30, 34)),
    ):
        u = np.full((IMAGE_SIZE, IMAGE_SIZE), u_value, dtype=np.float32)
        v = np.full((IMAGE_SIZE, IMAGE_SIZE), v_value, dtype=np.float32)
        warped = warp_frame_bilinear(frame, u, v, step=step)
        peak = np.unravel_index(np.argmax(warped), warped.shape)
        checks.append(
            {
                "label": label,
                "u_pixels_per_frame": u_value,
                "v_pixels_per_frame": v_value,
                "step": step,
                "expected_peak_xy": list(expected),
                "actual_peak_xy": [int(peak[0]), int(peak[1])],
                "matches": [int(peak[0]), int(peak[1])] == list(expected),
            }
        )
    return {
        "case": "known_flow_field_bilinear_sampling_direction",
        "sampling_rule": "output(x,y) samples source at (x-step*u, y-step*v)",
        "checks": checks,
    }


def _boundary_check() -> dict[str, Any]:
    frame = np.arange(PIXEL_COUNT, dtype=np.float32).reshape(IMAGE_SIZE, IMAGE_SIZE) / float(
        PIXEL_COUNT
    )
    zeros = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    u = np.full((IMAGE_SIZE, IMAGE_SIZE), 100.0, dtype=np.float32)
    warped = warp_frame_bilinear(frame, u, zeros, step=1)
    expected = np.repeat(frame[:, :1], IMAGE_SIZE, axis=1)
    return {
        "case": "known_large_flow_boundary",
        "flow_u": 100.0,
        "border_fill": "replicate/clamp",
        "matches_replicate_expected": bool(np.allclose(warped, expected, atol=1e-6)),
        "finite": bool(np.all(np.isfinite(warped))),
        "shape": list(warped.shape),
        "note": "No wrap or reflection; clipping is a limitation, not an invented in-plane motion.",
    }


def _static_check() -> dict[str, Any]:
    history = np.full((1, 2, 1, IMAGE_SIZE, IMAGE_SIZE), 0.5, dtype=np.float32)
    u, v = estimate_horn_schunck_flow(history[0, 0, 0], history[0, 1, 0])
    copy_prediction = predict_last_frame_copy(history)
    flow_prediction = predict_two_frame_horn_schunck(history)
    return {
        "case": "constant_static_two_frame",
        "estimated_max_abs_u": float(np.abs(u).max()),
        "estimated_max_abs_v": float(np.abs(v).max()),
        "copy_constant": bool(np.allclose(copy_prediction, 0.5, atol=0.0)),
        "flow_constant": bool(np.allclose(flow_prediction, 0.5, atol=0.0)),
    }


def _syn02_pair_invariance() -> dict[str, Any]:
    group = generate_fixed_group("SYN-02")
    first, second = group.members
    records = []
    for context_length in (10, 2):
        first_history, first_target = _context_batch(first, context_length)
        second_history, second_target = _context_batch(second, context_length)
        records.append(
            {
                "context_length": context_length,
                "same_last_two_frames": bool(
                    np.array_equal(first_history[:, -2:], second_history[:, -2:])
                ),
                "targets_differ": bool(not np.array_equal(first_target, second_target)),
                "copy_predictions_identical": bool(
                    np.array_equal(
                        predict_last_frame_copy(first_history),
                        predict_last_frame_copy(second_history),
                    )
                ),
                "flow_predictions_identical": bool(
                    np.array_equal(
                        predict_two_frame_horn_schunck(first_history),
                        predict_two_frame_horn_schunck(second_history),
                    )
                ),
            }
        )
    return {
        "case": "SYN-02_fixed_pair_two_frame_ambiguity",
        "group_id": group.group_id,
        "records": records,
        "note": (
            "Both members share the last two frames but have different futures. "
            "Both two-frame methods therefore produce the same predictions; this is an "
            "honest failure mode, not evidence of a general predictor."
        ),
    }


def _mean_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["method_class"] != "pixel_only":
            continue
        key = (str(row["method"]), int(row["context_length"]), str(row["mechanism"]))
        grouped.setdefault(key, []).append(row)
    table = []
    for (method, context_length, mechanism), entries in sorted(grouped.items()):
        mse = [float(item["mse"]) for item in entries]
        mae = [float(item["mae"]) for item in entries]
        table.append(
            {
                "method": method,
                "context_length": context_length,
                "mechanism": mechanism,
                "rows": len(entries),
                "mean_mse": float(sum(mse) / len(mse)),
                "mean_mae": float(sum(mae) / len(mae)),
            }
        )
    return table


def _linear_checks(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], list[Mapping[str, Any]]] = {}
    for row in rows:
        if row["method"] != LINEAR_REFERENCE_METHOD:
            continue
        key = (
            str(row["suite"]),
            str(row["mechanism"]),
            str(row["sample_id"]),
            int(row["context_length"]),
        )
        grouped.setdefault(key, []).append(row)
    checks = []
    for (suite, mechanism, sample_id, context_length), entries in sorted(grouped.items()):
        checks.append(
            {
                "suite": suite,
                "mechanism": mechanism,
                "sample_id": sample_id,
                "context_length": context_length,
                "exact_match_target": all(bool(item["exact_match_target"]) for item in entries),
                "uses_extra_info": all(bool(item["uses_extra_info"]) for item in entries),
            }
        )
    return checks


def _summary(metadata: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> str:
    pixel_table = _mean_table(rows)
    linear_checks = _linear_checks(rows)
    flow_by_sample = metadata["flow_diagnostics"]
    lines = [
        "# C1 v1 CPU baselines — synthetic engineering validation",
        "",
        "This is an engineering validation on B1 fixed/dev synthetic fixtures, not an A4 run, "
        "not training, not a model result, and not a formal-test or pilot_check result.",
        "",
        f"Declared task baseline: `{metadata['declared_base_commit']}`; Git was not used and the "
        "baseline commit was not independently verified by this validation.",
        "",
        "## Scope and methods",
        "",
        "- `last_frame_copy`: repeats the final history frame for steps 1..10; prediction uses history only.",
        "- `linear_syn01_analytic_reference`: SYN-01-only analytic reference using B1 luminance "
        "centroids on the last two history frames plus the known B1 Appearance for repainting. "
        "It is explicitly extra-information metadata and is not a general pixel-only baseline.",
        "- `horn_schunck_two_frame`: multi-scale Horn-Schunck flow from the last two history frames; "
        "direct non-recursive extrapolation; bilinear interpolation; replicate boundary fill.",
        "",
        "Linear-reference assumptions:",
        "",
    ]
    for item in LINEAR_REFERENCE_INFO["scene_assumptions"]:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            f"Linear-reference ranking note: {LINEAR_REFERENCE_INFO['ranking']}",
            "",
            "Flow contract:",
            "",
        ]
    )
    for key, value in DEFAULT_FLOW_CONFIG.as_dict().items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Samples and counts",
            "",
            f"- Mechanism/suite/sample set: {metadata['sample_count']} samples; "
            f"contexts {metadata['context_lengths']}; {metadata['row_count']} per-step rows.",
            "- Fixed samples: "
            + ", ".join(
                sorted(
                    item["sample_id"]
                    for item in metadata["samples"]
                    if item["suite"] == "fixed"
                )
            ),
            "- Dev SYN-01 groups: " + ", ".join(metadata["dev_group_ids"]),
            "- Only fixed and dev fixtures are used; no test or pilot_check rows.",
            "",
            "## Pixel-only method means (copy and flow; no linear reference)",
            "",
            "These are descriptive engineering-fixture means, not a paper ranking. Flow is not "
            "required to beat copy.",
            "",
            "| method | context | mechanism | rows | mean MSE | mean MAE |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in pixel_table:
        lines.append(
            f"| {item['method']} | {item['context_length']} | {item['mechanism']} | "
            f"{item['rows']} | {item['mean_mse']:.9g} | {item['mean_mae']:.9g} |"
        )
    lines.extend(
        [
            "",
            "## Analytic SYN-01 reference checks",
            "",
            "These rows are separated because they use the true B1 Appearance. They are not part "
            "of the pixel-only table or a general baseline ranking.",
            "",
        ]
    )
    for check in linear_checks:
        lines.append(
            f"- {check['suite']} / {check['sample_id']} / T={check['context_length']}: "
            f"exact_match_target={check['exact_match_target']}, uses_extra_info={check['uses_extra_info']}"
        )
    lines.extend(
        [
            "",
            "## Two-frame ambiguity and flow diagnostics",
            "",
            "Both fixed SYN-02 members share the last two frames but have different targets. "
            "Both two-frame methods therefore return identical predictions for the pair; "
            "this is a genuine failure mode.",
            "",
            "| suite | mechanism | sample | true history dx | estimated u on object | max abs(v) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in flow_by_sample:
        lines.append(
            f"| {item['suite']} | {item['mechanism']} | {item['sample_id']} | "
            f"{item['true_history_delta_x_from_generator_metadata']:.9g} | "
            f"{item['estimated_mean_u_on_current_object']:.9g} | "
            f"{item['max_abs_v_all_pixels']:.9g} |"
        )
    pair = metadata["pair_invariance"]
    lines.extend(
        [
            "",
            "SYN-02 fixed pair identical-prediction checks:",
        ]
    )
    for record in pair["records"]:
        lines.append(
            f"- T={record['context_length']}: same_last_two={record['same_last_two_frames']}, "
            f"targets_differ={record['targets_differ']}, "
            f"copy_identical={record['copy_predictions_identical']}, "
            f"flow_identical={record['flow_predictions_identical']}"
        )
    lines.extend(
        [
            "",
            "## Known-flow sampling, static, and boundary controls",
            "",
            f"- Known-field direction checks: {json.dumps(metadata['known_flow_sampling_check']['checks'], ensure_ascii=True)}",
            f"- Constant/static check: {json.dumps(metadata['static_check'], ensure_ascii=True)}",
            f"- Large-flow boundary check: {json.dumps(metadata['boundary_check'], ensure_ascii=True)}",
            "",
            "## Observations and limitations",
            "",
            "- Per-step errors are in `c1_baselines_per_step.csv`; long-horizon error is visible "
            "step by step. No claim is made that the flow baseline beats copy.",
            "- Horn-Schunck is a classical dense flow estimator; global smoothness and brightness "
            "constancy assumptions can under-estimate or distort motion (see diagnostic table), "
            "especially under acceleration ambiguity, occlusion, large motion, or boundaries.",
            "- The flow extrapolation samples the final history frame directly with k-scaled flow, "
            "so it is deliberately simple and can blur with longer horizon.",
            "- The linear reference uses true appearance and SYN-01-only assumptions; it must not be "
            "reported as a general pixel baseline or applied as if valid for SYN-02, occlusion, "
            "Moving MNIST, or KTH.",
            "- No model training, GPU, formal test, pilot_check, download, perturbation, A4 run_id, "
            "or formal metric record is produced. The only numpy dependency was already present "
            f"in the existing runtime (`numpy {metadata['environment']['numpy']}`); no install was run.",
            "",
            "## Reproduction",
            "",
            "```text",
            metadata["command"],
            "```",
            "",
            "Tests:",
            "",
            "```text",
            "python -B -m unittest tests.test_baselines -v",
            "```",
            "",
            "Dependent B1 generator smoke:",
            "",
            "```text",
            "python -B -m temporal_review.synthetic --split dev --limit 2",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_validation(*, output: Path, dev_limit: int) -> dict[str, Any]:
    if output.exists():
        raise BaselineError("output", "refusing to overwrite an existing evidence directory")
    cases = _collect_cases(dev_limit)
    rows: list[dict[str, Any]] = []
    sample_records: list[dict[str, Any]] = []
    flow_diagnostics: list[dict[str, Any]] = []
    linear_reference_checks: list[dict[str, Any]] = []
    for case in cases:
        sample = case["sample"]
        group = case["group"]
        sample_hashes = sample.pixel_hashes()
        sample_records.append(
            {
                "mechanism": case["mechanism"],
                "suite": case["suite"],
                "split": case["split"],
                "group_id": group.group_id,
                "sample_id": sample.sample_id,
                "source_id": sample.source_id,
                "fixed_example": bool(group.fixed_example),
                "appearance": sample.appearance.as_dict(),
                "generator_version": GENERATOR_VERSION,
                "source_sha256": sample_hashes.source_sha256,
                "target_sha256": sample_hashes.target_sha256,
                "last_two_sha256": sample_hashes.protected_tail_sha256,
                "sample_parameters": sample.parameters,
                "history_positions": list(sample.history_positions),
                "future_positions": list(sample.future_positions),
                "note": "generator metadata is post-hoc evidence only; prediction APIs do not receive it",
            }
        )
        flow_diagnostics.append(_flow_diagnostics(case))
        for context_length in (10, 2):
            history, target = _context_batch(sample, context_length)
            copy_prediction = predict_last_frame_copy(history)
            flow_prediction = predict_two_frame_horn_schunck(history)
            for method, prediction, method_class, generic, uses_extra, parameters, extra in (
                (
                    LAST_FRAME_COPY_METHOD,
                    copy_prediction,
                    "pixel_only",
                    True,
                    False,
                    {"history_usage": "final history frame only"},
                    None,
                ),
                (
                    TWO_FRAME_FLOW_METHOD,
                    flow_prediction,
                    "pixel_only",
                    True,
                    False,
                    DEFAULT_FLOW_CONFIG.as_dict(),
                    None,
                ),
            ):
                rows.extend(
                    _method_rows(
                        case=case,
                        context_length=context_length,
                        prediction=prediction,
                        target=target,
                        method=method,
                        method_class=method_class,
                        generic_pixel_method=generic,
                        uses_extra_info=uses_extra,
                        method_parameters=parameters,
                        extra_info=extra,
                        reference_diagnostics=None,
                        sample_hashes=sample_hashes,
                    )
                )
            if case["mechanism"] == "SYN-01":
                linear_prediction, diagnostics = predict_linear_syn01_reference(
                    history,
                    sample.appearance,
                    return_diagnostics=True,
                )
                rows.extend(
                    _method_rows(
                        case=case,
                        context_length=context_length,
                        prediction=linear_prediction,
                        target=target,
                        method=LINEAR_REFERENCE_METHOD,
                        method_class="analytic_reference",
                        generic_pixel_method=False,
                        uses_extra_info=True,
                        method_parameters=LINEAR_REFERENCE_INFO,
                        extra_info={
                            "appearance": sample.appearance.as_dict(),
                            "reference": LINEAR_REFERENCE_INFO,
                        },
                        reference_diagnostics=diagnostics[0],
                        sample_hashes=sample_hashes,
                    )
                )
                linear_reference_checks.append(
                    {
                        "suite": case["suite"],
                        "mechanism": case["mechanism"],
                        "sample_id": sample.sample_id,
                        "context_length": context_length,
                        "exact_match_target": bool(np.array_equal(linear_prediction, target)),
                        "uses_extra_info": True,
                        "diagnostic_velocity": diagnostics[0]["recovered_velocity_pixels_per_frame"],
                    }
                )
    # These are deliberately tiny, explicit contract controls, not dataset scores.
    known_flow = _known_flow_sampling_check()
    boundary = _boundary_check()
    static = _static_check()
    pair = _syn02_pair_invariance()
    if not all(item["matches"] for item in known_flow["checks"]):
        raise BaselineError("known_flow", "known-field sampling direction check failed")
    if not boundary["matches_replicate_expected"] or not boundary["finite"]:
        raise BaselineError("boundary", "known large-flow boundary check failed")
    if not static["copy_constant"] or not static["flow_constant"]:
        raise BaselineError("static", "constant static check failed")
    if not all(
        record["same_last_two_frames"]
        and record["targets_differ"]
        and record["copy_predictions_identical"]
        and record["flow_predictions_identical"]
        for record in pair["records"]
    ):
        raise BaselineError("pair_invariance", "SYN-02 two-frame ambiguity check failed")
    linear_checks = _linear_checks(rows)
    if not all(item["exact_match_target"] for item in linear_checks):
        raise BaselineError("linear_reference", "analytic SYN-01 fixed/dev target mismatch")

    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "c1_baselines_per_step.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    metadata = {
        "schema": "c1-baselines-evidence-v1",
        "stage": "C1-v1",
        "record_category": "c1_validation_not_a4",
        "declared_base_commit": DECLARED_BASE_COMMIT,
        "git_used": False,
        "source_repository_label": "upstream checkout copied into C1-v1; see README.md",
        "command": "python -B " + " ".join(sys.argv),
        "environment": {
            "python": platform.python_version(),
            "interpreter": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "dependency_install": "none; numpy was already present in the existing runtime",
            "requirements_baselines": "requirements-baselines.txt records numpy==2.3.5",
            "python_version_file": "3.12.16",
        },
        "methods": {
            LAST_FRAME_COPY_METHOD: {
                "method_class": "pixel_only",
                "uses_extra_info": False,
                "history_usage": "final history frame only",
                "future_usage": "none",
            },
            TWO_FRAME_FLOW_METHOD: {
                "method_class": "pixel_only",
                "uses_extra_info": False,
                "parameters": DEFAULT_FLOW_CONFIG.as_dict(),
                "future_usage": "none",
            },
            LINEAR_REFERENCE_METHOD: LINEAR_REFERENCE_INFO,
        },
        "sample_count": len(sample_records),
        "row_count": len(rows),
        "context_lengths": [2, 10],
        "dev_limit": dev_limit,
        "dev_group_ids": [
            group.group_id
            for group in iter_groups("SYN-01", "dev", limit=dev_limit)
        ],
        "samples": sample_records,
        "flow_diagnostics": flow_diagnostics,
        "pair_invariance": pair,
        "known_flow_sampling_check": known_flow,
        "boundary_check": boundary,
        "static_check": static,
        "linear_reference_checks": linear_reference_checks,
        "pixel_only_mean_table": _mean_table(rows),
        "b1_generator_version": GENERATOR_VERSION,
        "not_a4_record": True,
        "no_training": True,
        "no_formal_test": True,
        "no_pilot_check": True,
        "no_model_evaluation": True,
        "no_perturbation": True,
        "no_run_id": True,
        "limitations": [
            "fixed/dev B1 synthetic fixtures only",
            "linear reference uses true B1 Appearance and is not a general baseline",
            "two-frame methods cannot disambiguate SYN-02 acceleration signs",
            "Horn-Schunck can fail under large motion, occlusion, acceleration, or boundary clipping",
            "not a paper result, formal test, model result, training run, or A4 record",
        ],
        "per_step_csv": "c1_baselines_per_step.csv",
        "test_command": "python -B -m unittest tests.test_baselines -v",
        "generator_smoke_command": "python -B -m temporal_review.synthetic --split dev --limit 2",
    }
    (output / "c1_validation_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "c1_summary.md").write_text(
        _summary(metadata, rows),
        encoding="utf-8",
        newline="\n",
    )
    return metadata


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C1 synthetic baseline validation")
    parser.add_argument("--output", required=True, help="new evidence directory")
    parser.add_argument("--dev-limit", type=int, default=4, help="SYN-01 dev groups; fixed examples always included")
    args = parser.parse_args(argv)
    if args.dev_limit < 1:
        print("error: --dev-limit must be >= 1", file=sys.stderr)
        return 2
    try:
        metadata = run_validation(output=Path(args.output), dev_limit=args.dev_limit)
    except BaselineError as error:
        print(f"error: {error.field}: {error.problem}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(Path(args.output)),
                "rows": metadata["row_count"],
                "samples": metadata["sample_count"],
                "contexts": metadata["context_lengths"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
