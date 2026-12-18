#!/usr/bin/env python3
"""C3 v2 synthetic-fixture perturbation, scoring and paired-summary validation.

Not a training run, not a formal or pilot_check evaluation, and not a C4
experiment. The tool uses deterministic test predictors only (no C2 weights),
writes A4 main/extended fixture roots, and marks every fixture row
``synthetic_fixture``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import tracemalloc
from array import array
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from temporal_review import evaluation, perturbations, records
from temporal_review.perturbations import (
    DEFAULT_BASE_SEED,
    DEDUP_RULE,
    FILL_RULE,
    PERMUTATION_RULE,
    REVERSE_RULE,
    SEED_RULE,
    SampleIdentity,
)
from temporal_review.synthetic import (
    GENERATOR_VERSION,
    generate_fixed_group,
    iter_groups,
    pixel_hashes,
    split_row_for_sample,
)

DECLARED_BASELINE_COMMIT = "3026193149fc0bf9e7573a8642a16241f8da8fbd"
FIXTURE_MODEL = "c3_prefix_order_probe_fixture"
SHORT_RUN_ID = "c3-fixture-short-dev"
LONG_RUN_ID = "c3-fixture-long-dev"
EXPECTED_SPLIT = "dev"
EXPECTED_DATASET = "synthetic_fixture"
EXPECTED_CONFIG = ROOT / "configs" / "pilot.toml"
FIXTURE_SEED = 2024


class C3ValidationError(RuntimeError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    labeled = dict(payload)
    labeled.setdefault("record_type", "synthetic_fixture")
    path.write_text(
        json.dumps(labeled, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    fields_with_type = list(fields)
    if "record_type" not in fields_with_type:
        fields_with_type = ["record_type"] + fields_with_type
    labeled_rows = []
    for row in rows:
        if "record_type" in row:
            if row["record_type"] != "synthetic_fixture":
                raise C3ValidationError("custom evidence rows must be synthetic_fixture")
            labeled_rows.append(row)
        else:
            labeled_rows.append({"record_type": "synthetic_fixture", **row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields_with_type, extrasaction="raise")
        writer.writeheader()
        for row in labeled_rows:
            writer.writerow(row)


def _sample_list() -> list[Any]:
    fixed_syn01 = generate_fixed_group("SYN-01").members
    fixed_syn02 = generate_fixed_group("SYN-02").members
    dev_syn01 = [member for group in iter_groups("SYN-01", "dev", limit=1) for member in group.members]
    return [fixed_syn01[0], fixed_syn02[0], fixed_syn02[1], dev_syn01[0]]


def _frames(sample: Any) -> np.ndarray:
    return np.frombuffer(sample.frames, dtype=np.float32).reshape(20, 1, 64, 64)


def _source_map(samples: Sequence[Any], split_rows: Sequence[Mapping[str, Any]]) -> dict[tuple[Any, ...], np.ndarray]:
    if len(samples) != len(split_rows):
        raise C3ValidationError("source map requires one split row per sample")
    return {
        evaluation.sample_identity_key(split_row): _frames(sample)
        for sample, split_row in zip(samples, split_rows)
    }


def _identity(sample: Any) -> SampleIdentity:
    return SampleIdentity(
        dataset=sample.dataset,
        split=sample.split,
        mechanism=sample.mechanism,
        group_id=sample.group_id,
        sample_id=sample.sample_id,
        origin=sample.origin,
    )


def _full_hashes(history: np.ndarray, target: np.ndarray):
    full = np.concatenate((history[0], target[0]), axis=0)
    values = array("f", full.reshape(-1).tolist())
    return pixel_hashes(values)


def _make_clean_and_shuffle(
    *,
    output: Path,
    sample: Any,
    split_row: Mapping[str, Any],
) -> dict[str, Any]:
    frames = _frames(sample)
    short_history = frames[8:10][None].copy()
    long_history = frames[0:10][None].copy()
    target = frames[10:20][None].copy()
    original_hashes = sample.pixel_hashes()
    identity = _identity(sample)
    plans = perturbations.shuffle_plans_for_sample(identity, base_seed=DEFAULT_BASE_SEED)

    short_prediction = evaluation.last_frame_copy_predictor(short_history)
    long_clean_prediction = evaluation.prefix_order_probe_predictor(long_history)
    short_rows = evaluation.metric_rows_for_prediction(
        split_row,
        short_prediction,
        target,
        run_id=SHORT_RUN_ID,
        model=FIXTURE_MODEL,
        seed=FIXTURE_SEED,
        context=2,
        perturbation="clean",
        repeat=0,
        mechanism=sample.mechanism,
        history=short_history,
    )
    long_clean_rows = evaluation.metric_rows_for_prediction(
        split_row,
        long_clean_prediction,
        target,
        run_id=LONG_RUN_ID,
        model=FIXTURE_MODEL,
        seed=FIXTURE_SEED,
        context=10,
        perturbation="clean",
        repeat=0,
        mechanism=sample.mechanism,
        history=long_history,
    )
    perturbation_rows: list[dict[str, Any]] = []
    perturbed_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    probe_rows: list[dict[str, Any]] = []
    for plan in plans:
        permuted = perturbations.apply_permutation(long_history, plan.permutation)
        changed = perturbations.changed_pixel_count(long_history, permuted)
        hashes = _full_hashes(permuted, target)
        perturbation_rows.append(
            {
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "split": sample.split,
                "mechanism": sample.mechanism,
                "group_id": sample.group_id,
                "origin": sample.origin,
                "perturbation": "shuffle",
                "repeat": plan.repeat,
                "base_seed": DEFAULT_BASE_SEED,
                "seed": plan.seed,
                "permutation": list(plan.permutation),
                "attempts": plan.attempts,
                "pixels_changed": changed,
                "prediction_steps": 10,
                "source_sha256": original_hashes.source_sha256,
                "perturbed_source_sha256": hashes.source_sha256,
                "protected_tail_unchanged": hashes.protected_tail_sha256 == original_hashes.protected_tail_sha256,
                "target_unchanged": hashes.target_sha256 == original_hashes.target_sha256,
            }
        )
        prediction = evaluation.prefix_order_probe_predictor(permuted)
        perturbed_rows_for_plan = evaluation.metric_rows_for_prediction(
            split_row,
            prediction,
            target,
            run_id=LONG_RUN_ID,
            model=FIXTURE_MODEL,
            seed=FIXTURE_SEED,
            context=10,
            perturbation="shuffle",
            repeat=plan.repeat,
            perturbation_seed=plan.seed,
            permutation=plan.permutation,
            pixels_changed=changed,
            mechanism=sample.mechanism,
            history=permuted,
        )
        perturbed_rows.extend(perturbed_rows_for_plan)
        clean_control = evaluation.last_frame_copy_predictor(long_history)
        perturbed_control = evaluation.last_frame_copy_predictor(permuted)
        control_rows.append(
            {
                "sample_id": sample.sample_id,
                "perturbation": "shuffle",
                "repeat": plan.repeat,
                "last_frame_copy_identical": bool(np.array_equal(clean_control, perturbed_control)),
            }
        )
        probe_rows.append(
            {
                "sample_id": sample.sample_id,
                "perturbation": "shuffle",
                "repeat": plan.repeat,
                "prefix_probe_changed": bool(not np.array_equal(long_clean_prediction, prediction)),
            }
        )
    extra_rows: list[dict[str, Any]] = []
    for name, function, rule in (
        ("reverse", perturbations.reverse_prefix, REVERSE_RULE),
        ("fill", perturbations.fill_prefix, FILL_RULE),
    ):
        changed = perturbations.changed_pixel_count(long_history, function(long_history))
        transformed = function(long_history)
        hashes = _full_hashes(transformed, target)
        prediction = evaluation.prefix_order_probe_predictor(transformed)
        rows = evaluation.metric_rows_for_prediction(
            split_row,
            prediction,
            target,
            run_id=LONG_RUN_ID,
            model=FIXTURE_MODEL,
            seed=FIXTURE_SEED,
            context=10,
            perturbation=name,
            repeat=0,
            pixels_changed=changed,
            mechanism=sample.mechanism,
            history=transformed,
        )
        extra_rows.extend(rows)
        perturbation_rows.append(
            {
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "split": sample.split,
                "mechanism": sample.mechanism,
                "group_id": sample.group_id,
                "origin": sample.origin,
                "perturbation": name,
                "repeat": 0,
                "base_seed": DEFAULT_BASE_SEED,
                "seed": None,
                "permutation": None,
                "attempts": 0,
                "pixels_changed": changed,
                "prediction_steps": 10,
                "source_sha256": original_hashes.source_sha256,
                "perturbed_source_sha256": hashes.source_sha256,
                "protected_tail_unchanged": hashes.protected_tail_sha256 == original_hashes.protected_tail_sha256,
                "target_unchanged": hashes.target_sha256 == original_hashes.target_sha256,
                "rule": rule,
            }
        )
        clean_control = evaluation.last_frame_copy_predictor(long_history)
        transformed_control = evaluation.last_frame_copy_predictor(transformed)
        control_rows.append(
            {
                "sample_id": sample.sample_id,
                "perturbation": name,
                "repeat": 0,
                "last_frame_copy_identical": bool(np.array_equal(clean_control, transformed_control)),
            }
        )
        probe_rows.append(
            {
                "sample_id": sample.sample_id,
                "perturbation": name,
                "repeat": 0,
                "prefix_probe_changed": bool(not np.array_equal(long_clean_prediction, prediction)),
            }
        )
    perturbation_rows.append(
        {
            "sample_id": sample.sample_id,
            "dataset": sample.dataset,
            "split": sample.split,
            "mechanism": sample.mechanism,
            "group_id": sample.group_id,
            "origin": sample.origin,
            "perturbation": "clean",
            "repeat": 0,
            "base_seed": DEFAULT_BASE_SEED,
            "seed": None,
            "permutation": None,
            "attempts": 0,
            "pixels_changed": 0,
            "prediction_steps": 10,
            "source_sha256": original_hashes.source_sha256,
            "perturbed_source_sha256": original_hashes.source_sha256,
            "protected_tail_unchanged": True,
            "target_unchanged": True,
        }
    )
    full_rows = short_rows + long_clean_rows + perturbed_rows + extra_rows
    main_rows = short_rows + long_clean_rows + perturbed_rows
    return {
        "sample": sample,
        "split_row": split_row,
        "plans": plans,
        "perturbation_rows": perturbation_rows,
        "short_rows": short_rows,
        "long_clean_rows": long_clean_rows,
        "shuffle_rows": perturbed_rows,
        "extra_rows": extra_rows,
        "main_rows": main_rows,
        "full_rows": full_rows,
        "control_rows": control_rows,
        "probe_rows": probe_rows,
        "short_peak_bytes": None,
    }


def _static_perturbation_fixture() -> dict[str, Any]:
    """All-static sequence: permutations stay distinct but pixels never change."""

    history = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
    target = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
    identity = SampleIdentity(
        dataset=EXPECTED_DATASET,
        split=EXPECTED_SPLIT,
        mechanism="STATIC",
        group_id="c3-static-fixture",
        sample_id="c3-static-fixture-s1",
        origin=9,
    )
    plans = perturbations.shuffle_plans_for_sample(identity, base_seed=DEFAULT_BASE_SEED)
    original_hashes = _full_hashes(history, target)
    rows: list[dict[str, Any]] = []
    for plan in plans:
        transformed = perturbations.apply_permutation(history, plan.permutation)
        changed = perturbations.changed_pixel_count(history, transformed)
        hashes = _full_hashes(transformed, target)
        rows.append(
            {
                "sample_id": identity.sample_id,
                "dataset": identity.dataset,
                "split": identity.split,
                "mechanism": identity.mechanism,
                "group_id": identity.group_id,
                "origin": identity.origin,
                "perturbation": "shuffle",
                "repeat": plan.repeat,
                "base_seed": DEFAULT_BASE_SEED,
                "seed": plan.seed,
                "permutation": list(plan.permutation),
                "attempts": plan.attempts,
                "pixels_changed": changed,
                "prediction_steps": 10,
                "source_sha256": original_hashes.source_sha256,
                "perturbed_source_sha256": hashes.source_sha256,
                "protected_tail_unchanged": hashes.protected_tail_sha256 == original_hashes.protected_tail_sha256,
                "target_unchanged": hashes.target_sha256 == original_hashes.target_sha256,
            }
        )
    for name, function, rule in (
        ("reverse", perturbations.reverse_prefix, REVERSE_RULE),
        ("fill", perturbations.fill_prefix, FILL_RULE),
    ):
        transformed = function(history)
        hashes = _full_hashes(transformed, target)
        rows.append(
            {
                "sample_id": identity.sample_id,
                "dataset": identity.dataset,
                "split": identity.split,
                "mechanism": identity.mechanism,
                "group_id": identity.group_id,
                "origin": identity.origin,
                "perturbation": name,
                "repeat": 0,
                "base_seed": DEFAULT_BASE_SEED,
                "seed": None,
                "permutation": None,
                "attempts": 0,
                "pixels_changed": perturbations.changed_pixel_count(history, transformed),
                "prediction_steps": 10,
                "source_sha256": original_hashes.source_sha256,
                "perturbed_source_sha256": hashes.source_sha256,
                "protected_tail_unchanged": hashes.protected_tail_sha256 == original_hashes.protected_tail_sha256,
                "target_unchanged": hashes.target_sha256 == original_hashes.target_sha256,
                "rule": rule,
            }
        )
    rows.append(
        {
            "sample_id": identity.sample_id,
            "dataset": identity.dataset,
            "split": identity.split,
            "mechanism": identity.mechanism,
            "group_id": identity.group_id,
            "origin": identity.origin,
            "perturbation": "clean",
            "repeat": 0,
            "base_seed": DEFAULT_BASE_SEED,
            "seed": None,
            "permutation": None,
            "attempts": 0,
            "pixels_changed": 0,
            "prediction_steps": 10,
            "source_sha256": original_hashes.source_sha256,
            "perturbed_source_sha256": original_hashes.source_sha256,
            "protected_tail_unchanged": True,
            "target_unchanged": True,
        }
    )
    zero_rows = [row for row in rows if row["pixels_changed"] == 0]
    return {
        "identity": identity,
        "plans": plans,
        "rows": rows,
        "summary": {
            "sample_id": identity.sample_id,
            "mechanism": identity.mechanism,
            "group_id": identity.group_id,
            "shuffle_plans": len(plans),
            "distinct_permutations": len({plan.permutation for plan in plans}),
            "rows_by_perturbation": {
                name: sum(1 for row in rows if row["perturbation"] == name)
                for name in ("clean", "shuffle", "reverse", "fill")
            },
            "zero_change_rows": len(zero_rows),
            "zero_change_shuffle_rows": sum(1 for row in zero_rows if row["perturbation"] == "shuffle"),
            "pixels_changed_all_zero": all(row["pixels_changed"] == 0 for row in rows),
            "pixels_identical_permutations_retained": True,
            "note": "all-static fixture; five distinct non-identity permutations retained",
        },
    }


class _StaticSample:
    """All-zero 20-frame sample used only by the separate static control."""

    dataset = EXPECTED_DATASET
    split = EXPECTED_SPLIT
    mechanism = "STATIC"
    group_id = "c3-static-fixture"
    sample_id = "c3-static-fixture-s1"
    source_id = "c3-static-fixture-src"
    subject_id = None
    origin = 9
    fps = 1.0
    pair_id = None
    generator_seed = 0
    generator_version = "c3-static-fixture-v1"
    frame_ids = tuple(range(10))
    target_ids = tuple(range(10, 20))
    parameters = {"mechanism": "STATIC", "fixture": "all_zero"}

    def __init__(self) -> None:
        zeros = np.zeros((20, 1, 64, 64), dtype=np.float32)
        self.frames = array("f", zeros.reshape(-1).tolist())

    def pixel_hashes(self):
        return pixel_hashes(self.frames)


def _static_split_row(sample: _StaticSample) -> dict[str, Any]:
    hashes = sample.pixel_hashes()
    return {
        "dataset": sample.dataset,
        "split": sample.split,
        "source_id": sample.source_id,
        "subject_id": sample.subject_id,
        "group_id": sample.group_id,
        "sample_id": sample.sample_id,
        "origin": sample.origin,
        "frame_ids": list(sample.frame_ids),
        "target_ids": list(sample.target_ids),
        "source_sha256": hashes.source_sha256,
        "fps": sample.fps,
        "preprocessing_version": "c3-static-fixture-v1",
        "pair_id": sample.pair_id,
        "generator_seed": sample.generator_seed,
        "generator_version": sample.generator_version,
        "parameters": dict(sample.parameters),
        "protected_tail_sha256": hashes.protected_tail_sha256,
        "target_sha256": hashes.target_sha256,
    }


def _static_a4_control(config_path: Path) -> dict[str, Any]:
    """Full separate A4 main-table positive control for an all-zero sample."""

    sample = _StaticSample()
    split_row = _static_split_row(sample)
    source_provider = {
        evaluation.sample_identity_key(split_row): _frames(sample),
    }
    static_start = time.perf_counter()
    tracemalloc.start()
    case = _make_clean_and_shuffle(
        output=Path("."),
        sample=sample,
        split_row=split_row,
    )
    static_elapsed = time.perf_counter() - static_start
    _, static_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rows = case["main_rows"]
    with tempfile.TemporaryDirectory(prefix="c3-v2-static-") as directory:
        validation = _build_a4_root(
            root=Path(directory) / "static_a4",
            split_rows=[split_row],
            rows=rows,
            config_path=config_path,
            include_optional=False,
            expected_rows=70,
            elapsed_seconds=static_elapsed,
            peak_memory_bytes=static_peak,
            source_provider=source_provider,
        )
        checked = validation["checked"]
        effect = checked.samples[0]
        group = checked.groups[0]
        stratum = checked.strata[0]
        summary = {
            "record_type": "synthetic_fixture",
            "scope": "separate_static_control_not_mixed_with_four_sample_strata",
            "sample_count": len(checked.samples),
            "main_rows": len(checked.metric_rows),
            "clean_rows": validation["summary"]["clean_rows"],
            "shuffle_rows": validation["summary"]["shuffle_rows"],
            "optional_rows": validation["summary"]["optional_rows"],
            "run_count": validation["summary"]["run_count"],
            "group_count": len(checked.groups),
            "stratum_count": len(checked.strata),
            "shuffle_repeats": len(case["plans"]),
            "shuffle_permutations_distinct": len({plan.permutation for plan in case["plans"]}),
            "all_permutations_nonidentity": all(
                plan.permutation != tuple(range(8)) for plan in case["plans"]
            ),
            "shuffle_rows_with_zero_changed_pixels": sum(
                1 for row in rows if row["perturbation"] == "shuffle" and row["pixels_changed"] == 0
            ),
            "all_pixels_changed_zero": all(row["pixels_changed"] == 0 for row in rows),
            "a4_summary": validation["summary"],
            "checked": _validation_payload(validation)["checked_entry"],
            "source_checks": len(checked.source_checks),
            "metric_checks": len(checked.metric_checks),
            "e2": effect.e2,
            "e10": effect.e10,
            "ep": effect.ep,
            "s": effect.s,
            "g": effect.g,
            "d": effect.d,
            "group_s": group.s,
            "group_g": group.g,
            "group_d": group.d,
            "stratum_s": stratum.s,
            "stratum_g": stratum.g,
            "stratum_d": stratum.d,
            "zero_effect": all(
                value == 0.0 for value in (effect.e2, effect.e10, effect.ep, effect.s, effect.g, effect.d)
            ),
            "single_permutation": [list(plan.permutation) for plan in case["plans"]],
        }
    return summary


def _a4_run_manifest(
    *,
    run_id: str,
    context: int,
    config_sha: str,
    data_sha: str,
    dev_metric: float,
    elapsed: float,
    peak_bytes: int,
) -> dict[str, Any]:
    return {
        "schema_version": records.SCHEMA_VERSION,
        "run_id": run_id,
        "record_type": "synthetic_fixture",
        "dataset": EXPECTED_DATASET,
        "model": FIXTURE_MODEL,
        "seed": FIXTURE_SEED,
        "context": context,
        "prediction_length": 10,
        "config_sha256": config_sha,
        "data_sha256": data_sha,
        "git_sha": DECLARED_BASELINE_COMMIT,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "fixture": "c3_synthetic_fixture",
            "torch_used": False,
        },
        "device": "cpu",
        "updates": 0,
        "selection_rule": "fixed deterministic fixture predictor; no training or model selection",
        "dev_metric": float(dev_metric),
        "elapsed_seconds": float(elapsed),
        "peak_memory_bytes": int(peak_bytes),
        "status": "success",
        "failure_reason": None,
        "fixture_only": True,
        "training": False,
        "training_updates": 0,
        "short_interface": "last_frame_copy",
        "long_interface": "prefix_order_probe",
        "dev_metric_definition": "mean clean full-image MSE over this fixture dev window",
        "peak_memory_kind": "tracemalloc peak during fixture metric construction",
    }


def _build_a4_root(
    *,
    root: Path,
    split_rows: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    config_path: Path,
    include_optional: bool,
    expected_rows: int,
    elapsed_seconds: float,
    peak_memory_bytes: int,
    source_provider: Mapping[tuple[Any, ...], np.ndarray],
) -> dict[str, Any]:
    records.write_split_manifest(split_rows, config_path, root)
    config_sha = _sha256_file(config_path)
    data_sha = _sha256_file(root / "data" / "derived" / "split.jsonl")
    short_clean = [row["mse"] for row in rows if row["context"] == 2 and row["perturbation"] == "clean"]
    long_clean = [row["mse"] for row in rows if row["context"] == 10 and row["perturbation"] == "clean"]
    short_manifest = _a4_run_manifest(
        run_id=SHORT_RUN_ID,
        context=2,
        config_sha=config_sha,
        data_sha=data_sha,
        dev_metric=float(np.mean(short_clean)),
        elapsed=elapsed_seconds,
        peak_bytes=peak_memory_bytes,
    )
    long_manifest = _a4_run_manifest(
        run_id=LONG_RUN_ID,
        context=10,
        config_sha=config_sha,
        data_sha=data_sha,
        dev_metric=float(np.mean(long_clean)),
        elapsed=elapsed_seconds,
        peak_bytes=peak_memory_bytes,
    )
    records.write_run_manifest(short_manifest, config_path, root)
    records.write_run_manifest(long_manifest, config_path, root)
    # Pre-write independent gate: source pixels, target/tail digests, complete
    # five-repeat plans, seeds, permutations, changed pixels and mechanism.
    prewrite_checks = evaluation.verify_metric_rows_against_sources(
        split_rows,
        rows,
        source_provider,
        base_seed=DEFAULT_BASE_SEED,
    )
    metrics_path = records.write_metrics(rows, config_path, root)
    # Post-read checked entry: A4 structure/pairing first, then the independent
    # C3 source and plan basis, then split-authoritative effects.
    checked = evaluation.load_checked_evaluation(
        str(config_path),
        str(root),
        [SHORT_RUN_ID, LONG_RUN_ID],
        source_provider,
        expected_split=EXPECTED_SPLIT,
        expected_config_sha256=config_sha,
        expected_data_sha256=data_sha,
        expected_dataset=EXPECTED_DATASET,
        include_optional=include_optional,
        base_seed=DEFAULT_BASE_SEED,
    )
    if len(checked.metric_rows) != expected_rows:
        raise C3ValidationError(f"expected {expected_rows} fixture rows, got {len(checked.metric_rows)}")
    if len(prewrite_checks) != expected_rows:
        raise C3ValidationError("pre-write source check must cover every fixture row")
    summary = checked.a4_summary
    return {
        "root": str(root.relative_to(root.parents[1])),
        "metrics_path": str(metrics_path),
        "config_sha256": config_sha,
        "data_sha256": data_sha,
        "run_ids": [SHORT_RUN_ID, LONG_RUN_ID],
        "read_counts": {
            "samples": len(checked.split_rows),
            "metrics": len(checked.metric_rows),
            "run_manifests": len(checked.run_manifests),
        },
        "summary": {
            "sample_count": summary.sample_count,
            "row_count": summary.row_count,
            "clean_rows": summary.clean_rows,
            "shuffle_rows": summary.shuffle_rows,
            "optional_rows": summary.optional_rows,
            "run_count": summary.run_count,
            "dataset_count": summary.dataset_count,
        },
        "expected_rows": expected_rows,
        "include_optional": include_optional,
        "prewrite_checks": len(prewrite_checks),
        "postread_checks": len(checked.metric_checks),
        "source_checks": len(checked.source_checks),
        "readback_exact": True,
        "checked": checked,
    }


def _validation_payload(validation: Mapping[str, Any]) -> dict[str, Any]:
    checked = validation["checked"]
    payload = {key: value for key, value in validation.items() if key != "checked"}
    payload["checked_entry"] = {
        "prewrite_checks": validation["prewrite_checks"],
        "postread_checks": validation["postread_checks"],
        "source_checks": validation["source_checks"],
        "checked_samples": len(checked.samples),
        "checked_groups": len(checked.groups),
        "checked_strata": len(checked.strata),
        "a4_summary": {
            "sample_count": checked.a4_summary.sample_count,
            "row_count": checked.a4_summary.row_count,
            "clean_rows": checked.a4_summary.clean_rows,
            "shuffle_rows": checked.a4_summary.shuffle_rows,
            "optional_rows": checked.a4_summary.optional_rows,
            "run_count": checked.a4_summary.run_count,
            "dataset_count": checked.a4_summary.dataset_count,
        },
    }
    return payload


def _effect_row(effect: evaluation.SampleEffect) -> dict[str, Any]:
    return {
        "dataset": effect.dataset,
        "mechanism": effect.mechanism,
        "split": effect.split,
        "model": effect.model,
        "seed": effect.seed,
        "group_id": effect.group_id,
        "sample_id": effect.sample_id,
        "origin": effect.origin,
        "e2": effect.e2,
        "e10": effect.e10,
        "ep": effect.ep,
        "e_reverse": "" if effect.e_reverse is None else effect.e_reverse,
        "e_fill": "" if effect.e_fill is None else effect.e_fill,
        "s": effect.s,
        "g": effect.g,
        "d": effect.d,
        "member_count": 1,
    }


def _group_row(group: evaluation.GroupEffect) -> dict[str, Any]:
    return {
        "dataset": group.dataset,
        "mechanism": group.mechanism,
        "split": group.split,
        "model": group.model,
        "seed": group.seed,
        "group_id": group.group_id,
        "member_count": group.member_count,
        "members": ";".join(group.members),
        "e2": group.e2,
        "e10": group.e10,
        "ep": group.ep,
        "e_reverse": "" if group.e_reverse is None else group.e_reverse,
        "e_fill": "" if group.e_fill is None else group.e_fill,
        "s": group.s,
        "g": group.g,
        "d": group.d,
    }


def _stratum_row(stratum: evaluation.StratumEffect) -> dict[str, Any]:
    return {
        "dataset": stratum.dataset,
        "mechanism": stratum.mechanism,
        "split": stratum.split,
        "model": stratum.model,
        "seed": stratum.seed,
        "group_count": stratum.group_count,
        "sample_count": stratum.sample_count,
        "e2": stratum.e2,
        "e10": stratum.e10,
        "ep": stratum.ep,
        "e_reverse": "" if stratum.e_reverse is None else stratum.e_reverse,
        "e_fill": "" if stratum.e_fill is None else stratum.e_fill,
        "s": stratum.s,
        "g": stratum.g,
        "d": stratum.d,
    }


def _bootstrap_payload(result: evaluation.BootstrapResult) -> dict[str, Any]:
    return {
        "dataset": result.dataset,
        "mechanism": result.mechanism,
        "split": result.split,
        "model": result.model,
        "seed": result.seed,
        "group_ids": list(result.group_ids),
        "resamples": result.resamples,
        "bootstrap_seed": result.bootstrap_seed,
        "generator": result.generator,
        "quantile_method": result.quantile_method,
        "quantiles": list(result.quantiles),
        "group_s": list(result.group_s),
        "group_g": list(result.group_g),
        "group_d": list(result.group_d),
        "s_point": result.s_point,
        "g_point": result.g_point,
        "d_point": result.d_point,
        "s_interval": list(result.s_interval),
        "g_interval": list(result.g_interval),
        "d_interval": list(result.d_interval),
    }


def _make_sample_effect(
    *,
    mechanism: str,
    group_id: str,
    sample_id: str,
    e2: float,
    e10: float,
    ep: float,
) -> evaluation.SampleEffect:
    return evaluation.SampleEffect(
        dataset=EXPECTED_DATASET,
        mechanism=mechanism,
        split=EXPECTED_SPLIT,
        model=FIXTURE_MODEL,
        seed=FIXTURE_SEED,
        group_id=group_id,
        sample_id=sample_id,
        origin=9,
        e2=float(e2),
        e10=float(e10),
        ep=float(ep),
        e_reverse=None,
        e_fill=None,
        s=float(ep) - float(e10),
        g=float(e2) - float(e10),
        d=float(ep) - float(e2),
        short_step_mse=tuple([float(e2)] * 10),
        long_step_mse=tuple([float(e10)] * 10),
        shuffle_step_mse=tuple([float(ep)] * 10),
        shuffle_repeat_means=tuple([float(ep)] * 5),
        reverse_step_mse=None,
        fill_step_mse=None,
    )


def _make_group_effect(
    *,
    group_id: str,
    e2: float,
    e10: float,
    ep: float,
) -> evaluation.GroupEffect:
    return evaluation.GroupEffect(
        dataset=EXPECTED_DATASET,
        mechanism="SYN-01",
        split=EXPECTED_SPLIT,
        model=FIXTURE_MODEL,
        seed=FIXTURE_SEED,
        group_id=group_id,
        members=(group_id + "-sample",),
        member_count=1,
        e2=float(e2),
        e10=float(e10),
        ep=float(ep),
        e_reverse=None,
        e_fill=None,
        s=float(ep) - float(e10),
        g=float(e2) - float(e10),
        d=float(ep) - float(e2),
    )


def _independent_quantiles(values: Sequence[float], probabilities: Sequence[float]) -> list[float]:
    ordered = sorted(float(value) for value in values)
    results = []
    for probability in probabilities:
        position = float(probability) * (len(ordered) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            results.append(ordered[lower])
        else:
            fraction = position - lower
            results.append(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)
    return results


def _bootstrap_independent(result: evaluation.BootstrapResult) -> dict[str, Any]:
    group_s = list(result.group_s)
    group_g = list(result.group_g)
    group_d = list(result.group_d)
    s_draws = [float(np.mean([group_s[index] for index in indices])) for indices in result.indices]
    g_draws = [float(np.mean([group_g[index] for index in indices])) for indices in result.indices]
    d_draws = [float(np.mean([group_d[index] for index in indices])) for indices in result.indices]
    return {
        "s_interval": _independent_quantiles(s_draws, result.quantiles),
        "g_interval": _independent_quantiles(g_draws, result.quantiles),
        "d_interval": _independent_quantiles(d_draws, result.quantiles),
        "draws_match": bool(
            np.allclose(np.asarray(s_draws), np.asarray(result.s_bootstrap), atol=0.0, rtol=0.0)
            and np.allclose(np.asarray(g_draws), np.asarray(result.g_bootstrap), atol=0.0, rtol=0.0)
            and np.allclose(np.asarray(d_draws), np.asarray(result.d_bootstrap), atol=0.0, rtol=0.0)
        ),
    }


def _negative_checks(
    *,
    split_rows: Sequence[Mapping[str, Any]],
    main_rows: bool,
    rows: Sequence[Mapping[str, Any]],
    manifests: Sequence[Mapping[str, Any]],
    config_sha: str,
    data_sha: str,
    source_provider: Mapping[tuple[Any, ...], np.ndarray],
) -> list[dict[str, Any]]:
    rows_list = [dict(row) for row in rows]
    manifest_list = [dict(manifest) for manifest in manifests]
    split_list = [dict(row) for row in split_rows]
    scope = "main" if main_rows else "extended"

    def validate(candidate_rows, candidate_manifests):
        evaluation.checked_evaluation(
            split_list,
            candidate_rows,
            candidate_manifests,
            source_provider,
            expected_split=EXPECTED_SPLIT,
            expected_config_sha256=config_sha,
            expected_data_sha256=data_sha,
            expected_dataset=EXPECTED_DATASET,
            include_optional=not main_rows,
            base_seed=DEFAULT_BASE_SEED,
        )

    checks: list[tuple[str, Any]] = []
    checks.append(
        (
            "missing_long_clean",
            lambda: validate([row for row in rows_list if not (row["context"] == 10 and row["perturbation"] == "clean")], manifest_list),
        )
    )
    checks.append(
        (
            "missing_shuffle_repeat",
            lambda: validate([row for row in rows_list if not (row["perturbation"] == "shuffle" and row["repeat"] == 5)], manifest_list),
        )
    )
    checks.append(
        (
            "missing_prediction_step",
            lambda: validate([row for row in rows_list if not (row["sample_id"] == "syn01-dev-fixed-s1" and row["context"] == 10 and row["perturbation"] == "clean" and row["horizon"] == 10)], manifest_list),
        )
    )
    checks.append(
        (
            "both_windows_missing_tail",
            lambda: validate([row for row in rows_list if row["horizon"] != 10], manifest_list),
        )
    )
    duplicate = [dict(row) for row in rows_list]
    duplicate.append(dict(duplicate[0]))
    checks.append(("duplicate_row", lambda: validate(duplicate, manifest_list)))
    invalid_perm = [dict(row) for row in rows_list]
    for row in invalid_perm:
        if row["perturbation"] == "shuffle":
            row["permutation"] = list(range(8))
            break
    checks.append(("illegal_permutation", lambda: validate(invalid_perm, manifest_list)))
    wrong_pixels = [dict(row) for row in rows_list]
    for row in wrong_pixels:
        if row["perturbation"] == "shuffle":
            row["pixels_changed"] = int(row["pixels_changed"]) + 1
            break
    checks.append(("wrong_pixels_changed", lambda: validate(wrong_pixels, manifest_list)))
    wrong_target = [dict(row) for row in rows_list]
    wrong_target[0]["target_ids"] = [value + 1 for value in wrong_target[0]["target_ids"]]
    checks.append(("off_by_one_target_ids", lambda: validate(wrong_target, manifest_list)))
    nonfinite = [dict(row) for row in rows_list]
    nonfinite[0]["mse"] = float("nan")
    checks.append(("nonfinite_metric", lambda: validate(nonfinite, manifest_list)))
    wrong_run = [dict(row) for row in rows_list]
    wrong_run[0]["run_id"] = "unknown-run"
    checks.append(("wrong_run", lambda: validate(wrong_run, manifest_list)))
    checks.append(("missing_short_manifest", lambda: validate(rows_list, manifest_list[1:])))
    bad_config = [dict(manifest) for manifest in manifest_list]
    bad_config[0]["config_sha256"] = "0" * 64
    checks.append(("wrong_config_hash", lambda: validate(rows_list, bad_config)))
    bad_data = [dict(manifest) for manifest in manifest_list]
    bad_data[0]["data_sha256"] = "0" * 64
    checks.append(("wrong_data_hash", lambda: validate(rows_list, bad_data)))

    first_split = split_list[0]
    first_sid = first_split["sample_id"]
    first_one = [
        row for row in rows_list
        if row["sample_id"] == first_sid and row["perturbation"] == "shuffle" and row["repeat"] == 1
    ]
    # The six v1 missed classes: coherent ten-step perturbation errors on the
    # first fixed sample's shuffle repeat 1, plus reverse/fill actual counts.
    for case_name, field, value in (
        ("all_steps_wrong_pixels_zero", "pixels_changed", 0),
        ("all_steps_wrong_pixels_999999", "pixels_changed", 999999),
        ("all_steps_wrong_seed_plus_one", "perturbation_seed", None),
        ("all_steps_wrong_permutation_cyclic", "permutation", None),
    ):
        mutated = [dict(row) for row in rows_list]
        for row in mutated:
            if row in first_one:
                if case_name == "all_steps_wrong_seed_plus_one":
                    row["perturbation_seed"] = int(row["perturbation_seed"]) + 1
                elif case_name == "all_steps_wrong_permutation_cyclic":
                    permutation = list(row["permutation"])
                    row["permutation"] = permutation[1:] + permutation[:1]
                else:
                    row[field] = value
        checks.append((case_name, lambda candidate=mutated: validate(candidate, manifest_list)))
    if not main_rows:
        for case_name, perturbation in (
            ("reverse_wrong_pixels", "reverse"),
            ("fill_wrong_pixels", "fill"),
        ):
            mutated = [dict(row) for row in rows_list]
            for row in mutated:
                if row["sample_id"] == first_sid and row["perturbation"] == perturbation and row["repeat"] == 0:
                    row["pixels_changed"] = int(row["pixels_changed"]) + 1
            checks.append((case_name, lambda candidate=mutated: validate(candidate, manifest_list)))
    # Mechanism integrity is checked against parameters.mechanism and the
    # complete group member list, not a fixed two-member assumption.
    syn02_rows = [
        split for split in split_list
        if split["parameters"].get("mechanism") == "SYN-02"
    ]
    syn02_member = syn02_rows[0]["sample_id"]
    syn02_group_id = syn02_rows[0]["group_id"]
    syn02_group_members = {
        split["sample_id"] for split in split_list
        if split["group_id"] == syn02_group_id and split["split"] == syn02_rows[0]["split"]
    }
    one_member = [dict(row) for row in rows_list]
    for row in one_member:
        if row["sample_id"] == syn02_member:
            row["mechanism"] = "SYN-01"
    checks.append(("one_member_mechanism", lambda: validate(one_member, manifest_list)))
    whole_group = [dict(row) for row in rows_list]
    for row in whole_group:
        if row["sample_id"] in syn02_group_members:
            row["mechanism"] = "SYN-01"
    checks.append(("whole_group_mechanism", lambda: validate(whole_group, manifest_list)))
    results: list[dict[str, Any]] = []
    for name, function in checks:
        try:
            function()
        except Exception as error:  # noqa: BLE001 - explicit negative fixture
            results.append(
                {
                    "case": name,
                    "scope": scope,
                    "failed_as_expected": True,
                    "error_type": type(error).__name__,
                    "field": getattr(error, "field", ""),
                    "message": str(error)[:300],
                }
            )
        else:
            results.append(
                {
                    "case": name,
                    "scope": scope,
                    "failed_as_expected": False,
                    "error_type": "",
                    "field": "",
                    "message": "validation unexpectedly succeeded",
                }
            )
    # Prediction contract negatives.
    valid_prediction = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
    for name, prediction in (
        ("truncated_prediction", np.zeros((1, 9, 1, 64, 64), dtype=np.float32)),
        ("nonfinite_prediction", np.full((1, 10, 1, 64, 64), np.nan, dtype=np.float32)),
        ("out_of_range_prediction", np.full((1, 10, 1, 64, 64), 1.5, dtype=np.float32)),
    ):
        try:
            evaluation.score_predictions(prediction, valid_prediction)
        except Exception as error:  # noqa: BLE001
            results.append(
                {
                    "case": name,
                    "scope": scope,
                    "failed_as_expected": True,
                    "error_type": type(error).__name__,
                    "field": getattr(error, "field", ""),
                    "message": str(error)[:300],
                }
            )
        else:
            results.append(
                {
                    "case": name,
                    "scope": scope,
                    "failed_as_expected": False,
                    "error_type": "",
                    "field": "",
                    "message": "scoring unexpectedly succeeded",
                }
            )
    # Target-content and protected-tail generation gates. The metric row API
    # must reject shifted/mutated targets and changed last-two frames even when
    # split target_ids and split hashes are internally consistent.
    frames = source_provider[evaluation.sample_identity_key(first_split)]
    short_prediction = evaluation.last_frame_copy_predictor(frames[8:10][None])
    short_row = next(
        row for row in rows_list
        if row["sample_id"] == first_sid and row["context"] == 2 and row["perturbation"] == "clean"
    )
    target_original = frames[10:20][None].copy()
    target_shifted = frames[9:19][None].copy()
    target_single_pixel = target_original.copy()
    target_single_pixel[0, 0, 0, 0, 0] = float(
        1.0 if target_single_pixel[0, 0, 0, 0, 0] < 0.5 else 0.0
    )
    history_original = frames[:10][None].copy()
    history_last_two_changed = history_original.copy()
    history_last_two_changed[0, 8, 0, 0, 0] = float(
        1.0 if history_last_two_changed[0, 8, 0, 0, 0] < 0.5 else 0.0
    )
    for case_name, target_value, history_value in (
        ("target_shifted_one_frame", target_shifted, history_original),
        ("target_single_pixel_changed", target_single_pixel, history_original),
        ("protected_last_two_frames_changed", target_original, history_last_two_changed),
    ):
        try:
            evaluation.metric_rows_for_prediction(
                first_split,
                short_prediction,
                target_value,
                run_id=short_row["run_id"],
                model=short_row["model"],
                seed=short_row["seed"],
                context=2,
                perturbation="clean",
                repeat=0,
                mechanism=short_row["mechanism"],
                history=history_value,
            )
        except Exception as error:  # noqa: BLE001
            results.append(
                {
                    "case": case_name,
                    "scope": scope,
                    "failed_as_expected": True,
                    "error_type": type(error).__name__,
                    "field": getattr(error, "field", ""),
                    "message": str(error)[:300],
                }
            )
        else:
            results.append(
                {
                    "case": case_name,
                    "scope": scope,
                    "failed_as_expected": False,
                    "error_type": "",
                    "field": "",
                    "message": "metric row generation unexpectedly accepted wrong target/tail content",
                }
            )
    return results


def _cross_process_payload() -> dict[str, Any]:
    samples = _sample_list()
    payload = []
    for sample in samples:
        frames = _frames(sample)
        long_history = frames[:10][None].copy()
        identity = _identity(sample)
        plans = perturbations.shuffle_plans_for_sample(identity, base_seed=DEFAULT_BASE_SEED)
        short_history = frames[8:10][None].copy()
        clean_prediction = evaluation.prefix_order_probe_predictor(long_history)
        last_frame = evaluation.last_frame_copy_predictor(long_history)
        records_for_sample = []
        for plan in plans:
            permuted = perturbations.apply_permutation(long_history, plan.permutation)
            changed = perturbations.changed_pixel_count(long_history, permuted)
            records_for_sample.append(
                {
                    "repeat": plan.repeat,
                    "seed": plan.seed,
                    "permutation": list(plan.permutation),
                    "attempts": plan.attempts,
                    "pixels_changed": changed,
                    "prefix_prediction_changed": bool(
                        not np.array_equal(
                            clean_prediction,
                            evaluation.prefix_order_probe_predictor(permuted),
                        )
                    ),
                    "last_frame_unchanged": bool(
                        np.array_equal(last_frame, evaluation.last_frame_copy_predictor(permuted))
                    ),
                }
            )
        payload.append(
            {
                "sample_id": sample.sample_id,
                "group_id": sample.group_id,
                "origin": sample.origin,
                "plans": records_for_sample,
            }
        )
    return {"samples": payload}


def _cross_process_evidence() -> dict[str, Any]:
    code = (
        "import json; from tools.c3_validate import _cross_process_payload; "
        "print(json.dumps(_cross_process_payload(), sort_keys=True, separators=(',', ':')))"
    )
    environment = dict(os.environ)
    environment["PYTHONHASHSEED"] = "20241218"
    process = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
    )
    local = _cross_process_payload()
    independent = json.loads(process.stdout) if process.returncode == 0 else None
    return {
        "command": f"{sys.executable} -B -c <cross-process perturbation probe>",
        "pythonhashseed": environment["PYTHONHASHSEED"],
        "exit_code": process.returncode,
        "stderr": process.stderr,
        "match": process.returncode == 0 and independent == local,
        "local": local,
        "independent": independent,
    }


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _keyed(rows: Sequence[Mapping[str, str]], fields: Sequence[str]) -> dict[tuple[str, ...], Mapping[str, str]]:
    return {tuple(str(row[field]) for field in fields): row for row in rows}


def _compare_csv_values(
    v1_rows: Sequence[Mapping[str, str]],
    v2_rows: Sequence[Mapping[str, str]],
    *,
    key_fields: Sequence[str],
    numeric_fields: Sequence[str],
) -> dict[str, Any]:
    first = _keyed(v1_rows, key_fields)
    second = _keyed(v2_rows, key_fields)
    missing = sorted(set(first) - set(second))
    extra = sorted(set(second) - set(first))
    max_diff = {field: 0.0 for field in numeric_fields}
    mismatches = 0
    for key in sorted(set(first) & set(second)):
        for field in numeric_fields:
            left_raw = first[key][field]
            right_raw = second[key][field]
            if left_raw in ("", None) or right_raw in ("", None):
                if left_raw != right_raw:
                    mismatches += 1
                continue
            left = float(left_raw)
            right = float(right_raw)
            difference = abs(left - right)
            max_diff[field] = max(max_diff[field], difference)
            if difference != 0.0:
                mismatches += 1
    return {
        "v1_rows": len(v1_rows),
        "v2_rows": len(v2_rows),
        "v1_unique_keys": len(first),
        "v2_unique_keys": len(second),
        "missing_keys": [list(key) for key in missing[:10]],
        "extra_keys": [list(key) for key in extra[:10]],
        "missing_count": len(missing),
        "extra_count": len(extra),
        "max_abs_diff": max_diff,
        "numeric_mismatches": mismatches,
        "identical_common_numeric": not missing and not extra and mismatches == 0,
    }


def _compare_bootstrap_payloads(
    v1_payload: Mapping[str, Any],
    v2_payload: Mapping[str, Any],
) -> dict[str, Any]:
    fields = (
        "s_point",
        "g_point",
        "d_point",
        "s_interval",
        "g_interval",
        "d_interval",
        "group_s",
        "group_g",
        "group_d",
        "group_ids",
        "resamples",
        "bootstrap_seed",
        "generator",
        "quantile_method",
    )
    differences = {}
    for field in fields:
        left = v1_payload.get(field)
        right = v2_payload.get(field)
        if isinstance(left, (list, tuple)) and left and isinstance(left[0], (int, float)):
            if isinstance(left[0], (list, tuple)):
                left = [list(item) for item in left]
                right = [list(item) for item in right]
                equal = left == right
            else:
                equal = len(left) == len(right) and max(
                    (abs(float(a) - float(b)) for a, b in zip(left, right)),
                    default=0.0,
                ) == 0.0
        else:
            equal = left == right
        if not equal:
            differences[field] = {"v1": left, "v2": right}
    return {
        "identical": not differences,
        "differences": differences,
        "v1_fields": {field: v1_payload.get(field) for field in fields},
        "v2_fields": {field: v2_payload.get(field) for field in fields},
    }


def write_v1_v2_comparison(v1_evidence: Path, v2_evidence: Path) -> dict[str, Any]:
    """Compare common C3-v1/v2 fixture data; never changes either evidence tree."""

    v1_main = _csv_rows(v1_evidence / "c3_main_metrics.csv")
    v2_main = _csv_rows(v2_evidence / "c3_main_metrics.csv")
    v1_extended = _csv_rows(v1_evidence / "c3_extended_metrics.csv")
    v2_extended = _csv_rows(v2_evidence / "c3_extended_metrics.csv")
    metric_keys = (
        "sample_id", "origin", "target_ids", "seed", "model", "context", "horizon",
        "perturbation", "repeat", "run_id", "group_id", "source_id", "split", "dataset",
    )
    effect_keys = ("dataset", "mechanism", "split", "model", "seed", "group_id", "sample_id", "origin")
    group_keys = ("dataset", "mechanism", "split", "model", "seed", "group_id")
    stratum_keys = ("dataset", "mechanism", "split", "model", "seed")
    comparison: dict[str, Any] = {
        "schema": "c3-v1-v2-comparison-v1",
        "record_type": "synthetic_fixture",
        "scope": "common synthetic fixture data only; no research conclusion",
        "main_metrics": _compare_csv_values(
            v1_main, v2_main, key_fields=metric_keys, numeric_fields=("mse", "mae")
        ),
        "extended_metrics": _compare_csv_values(
            v1_extended, v2_extended, key_fields=metric_keys, numeric_fields=("mse", "mae")
        ),
        "per_sample_effects": _compare_csv_values(
            _csv_rows(v1_evidence / "c3_per_sample_effects.csv"),
            _csv_rows(v2_evidence / "c3_per_sample_effects.csv"),
            key_fields=effect_keys,
            numeric_fields=("e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d"),
        ),
        "group_effects": _compare_csv_values(
            _csv_rows(v1_evidence / "c3_group_effects.csv"),
            _csv_rows(v2_evidence / "c3_group_effects.csv"),
            key_fields=group_keys,
            numeric_fields=("e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d"),
        ),
        "stratum_effects": _compare_csv_values(
            _csv_rows(v1_evidence / "c3_stratum_effects.csv"),
            _csv_rows(v2_evidence / "c3_stratum_effects.csv"),
            key_fields=stratum_keys,
            numeric_fields=("e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d"),
        ),
        "perturbations": _compare_csv_values(
            _csv_rows(v1_evidence / "c3_perturbations.csv"),
            _csv_rows(v2_evidence / "c3_perturbations.csv"),
            key_fields=("sample_id", "dataset", "split", "mechanism", "group_id", "origin", "perturbation", "repeat"),
            numeric_fields=("seed", "attempts", "pixels_changed", "prediction_steps"),
        ),
    }
    v1_indices = _csv_rows(v1_evidence / "c3_bootstrap_indices.csv")
    v2_indices = _csv_rows(v2_evidence / "c3_bootstrap_indices.csv")
    comparison["bootstrap_indices"] = {
        "v1_rows": len(v1_indices),
        "v2_rows": len(v2_indices),
        "identical": v1_indices == v2_indices,
    }
    v1_draws = _csv_rows(v1_evidence / "c3_bootstrap_draws.csv")
    v2_draws = _csv_rows(v2_evidence / "c3_bootstrap_draws.csv")
    comparison["bootstrap_draws"] = _compare_csv_values(
        v1_draws,
        v2_draws,
        key_fields=("draw",),
        numeric_fields=("s", "g", "d"),
    )
    v1_bootstrap_main = json.loads((v1_evidence / "c3_bootstrap_main.json").read_text(encoding="utf-8"))
    v2_bootstrap_main = json.loads((v2_evidence / "c3_bootstrap_main.json").read_text(encoding="utf-8"))
    v1_main_by_mechanism = {row["mechanism"]: row for row in v1_bootstrap_main["results"]}
    v2_main_by_mechanism = {row["mechanism"]: row for row in v2_bootstrap_main["results"]}
    comparison["bootstrap_main"] = {
        mechanism: _compare_bootstrap_payloads(
            v1_main_by_mechanism[mechanism], v2_main_by_mechanism[mechanism]
        )
        for mechanism in sorted(set(v1_main_by_mechanism) & set(v2_main_by_mechanism))
    }
    v1_fixture = json.loads((v1_evidence / "c3_bootstrap_fixture.json").read_text(encoding="utf-8"))["bootstrap"]
    v2_fixture = json.loads((v2_evidence / "c3_bootstrap_fixture.json").read_text(encoding="utf-8"))["bootstrap"]
    comparison["bootstrap_fixture"] = _compare_bootstrap_payloads(v1_fixture, v2_fixture)
    v1_hand = json.loads((v1_evidence / "c3_hand_checks.json").read_text(encoding="utf-8"))
    v2_hand = json.loads((v2_evidence / "c3_hand_checks.json").read_text(encoding="utf-8"))
    comparison["hand_checks"] = {
        "v1_single_group_example": v1_hand["single_group_example"],
        "v2_single_group_example": v2_hand["single_group_example"],
        "identical_single_group_example": v1_hand["single_group_example"] == v2_hand["single_group_example"],
        "v1_group_weighting_fixture": v1_hand["group_weighting_fixture"],
        "v2_group_weighting_fixture": v2_hand["group_weighting_fixture"],
        "identical_group_weighting_fixture": v1_hand["group_weighting_fixture"] == v2_hand["group_weighting_fixture"],
    }
    numeric_sections = (
        comparison["main_metrics"],
        comparison["extended_metrics"],
        comparison["per_sample_effects"],
        comparison["group_effects"],
        comparison["stratum_effects"],
        comparison["perturbations"],
        comparison["bootstrap_draws"],
    )
    common_numeric_identical = all(section.get("identical_common_numeric", True) for section in numeric_sections)
    common_bootstrap_identical = (
        comparison["bootstrap_fixture"]["identical"]
        and all(row["identical"] for row in comparison["bootstrap_main"].values())
    )
    comparison["summary"] = {
        "common_numeric_identical": common_numeric_identical,
        "bootstrap_indices_identical": comparison["bootstrap_indices"]["identical"],
        "bootstrap_intervals_and_draws_identical": common_bootstrap_identical,
        "hand_checks_identical": comparison["hand_checks"]["identical_single_group_example"]
        and comparison["hand_checks"]["identical_group_weighting_fixture"],
    }
    comparison["notes"] = [
        "Common fixture MSE/MAE, per-sample/group/stratum S/G/D, perturbation plans and bootstrap values are unchanged by C3-v2.",
        "C3-v2 adds independent split/source recomputation, target and last-two-frame content gates, full-plan perturbation checks, split-authoritative mechanism membership, a separate static A4 positive control and additional negative evidence.",
        "The four-sample 280-row main and 360-row extended tables are preserved; the static control is separate and is not included in those strata.",
        "New-only C3-v2 evidence has no v1 counterpart and is intentionally not part of the common-data comparison.",
    ]
    output = v2_evidence / "c3_v1_v2_comparison.json"
    _write_json(output, comparison)
    return comparison


def run_validation(*, output: Path) -> dict[str, Any]:
    if output.exists():
        raise C3ValidationError(f"refusing to overwrite existing C3 evidence directory: {output}")
    output.mkdir(parents=True)
    config_path = EXPECTED_CONFIG
    config_sha = _sha256_file(config_path)
    samples = _sample_list()
    split_rows = [split_row_for_sample(sample) for sample in samples]
    source_provider = _source_map(samples, split_rows)
    build_start = time.perf_counter()
    tracemalloc.start()
    cases = []
    for sample, split_row in zip(samples, split_rows):
        case = _make_clean_and_shuffle(
            output=output,
            sample=sample,
            split_row=split_row,
        )
        cases.append(case)
    build_elapsed = time.perf_counter() - build_start
    _, build_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    extended_rows = [row for case in cases for row in case["full_rows"]]
    main_rows = [row for case in cases for row in case["main_rows"]]
    static_fixture = _static_perturbation_fixture()
    _write_csv(output / "c3_perturbations.csv", [
        "sample_id", "dataset", "split", "mechanism", "group_id", "origin",
        "perturbation", "repeat", "base_seed", "seed", "permutation", "attempts",
        "pixels_changed", "prediction_steps", "source_sha256", "perturbed_source_sha256",
        "protected_tail_unchanged", "target_unchanged", "rule",
    ], [row for case in cases for row in case["perturbation_rows"]] + static_fixture["rows"])
    _write_json(output / "c3_zero_change_summary.json", static_fixture["summary"])
    _write_json(
        output / "c3_perturbation_plans.json",
        {
            "base_seed": DEFAULT_BASE_SEED,
            "seed_rule": SEED_RULE,
            "dedup_rule": DEDUP_RULE,
            "permutation_rule": PERMUTATION_RULE,
            "reverse_rule": REVERSE_RULE,
            "fill_rule": FILL_RULE,
            "samples": [
                {
                    "identity": {
                        "dataset": case["sample"].dataset,
                        "split": case["sample"].split,
                        "mechanism": case["sample"].mechanism,
                        "group_id": case["sample"].group_id,
                        "sample_id": case["sample"].sample_id,
                        "origin": case["sample"].origin,
                    },
                    "plans": [
                        {
                            "repeat": plan.repeat,
                            "seed": plan.seed,
                            "permutation": list(plan.permutation),
                            "attempts": plan.attempts,
                        }
                        for plan in case["plans"]
                    ],
                }
                for case in cases
            ]
            + [
                {
                    "identity": {
                        "dataset": static_fixture["identity"].dataset,
                        "split": static_fixture["identity"].split,
                        "mechanism": static_fixture["identity"].mechanism,
                        "group_id": static_fixture["identity"].group_id,
                        "sample_id": static_fixture["identity"].sample_id,
                        "origin": static_fixture["identity"].origin,
                    },
                    "plans": [
                        {
                            "repeat": plan.repeat,
                            "seed": plan.seed,
                            "permutation": list(plan.permutation),
                            "attempts": plan.attempts,
                        }
                        for plan in static_fixture["plans"]
                    ],
                    "record_type": "synthetic_fixture",
                }
            ],
        },
    )
    _write_csv(
        output / "c3_lastframe_control.csv",
        ["sample_id", "perturbation", "repeat", "last_frame_copy_identical"],
        [row for case in cases for row in case["control_rows"]],
    )
    _write_csv(
        output / "c3_prefix_probe.csv",
        ["sample_id", "perturbation", "repeat", "prefix_probe_changed"],
        [row for case in cases for row in case["probe_rows"]],
    )
    # A4 main and extended fixture roots.
    main_root = output / "a4_fixture_main"
    extended_root = output / "a4_fixture_extended"
    main_validation = _build_a4_root(
        root=main_root,
        split_rows=split_rows,
        rows=main_rows,
        config_path=config_path,
        include_optional=False,
        expected_rows=len(samples) * 70,
        elapsed_seconds=build_elapsed,
        peak_memory_bytes=build_peak,
        source_provider=source_provider,
    )
    extended_validation = _build_a4_root(
        root=extended_root,
        split_rows=split_rows,
        rows=extended_rows,
        config_path=config_path,
        include_optional=True,
        expected_rows=len(samples) * 90,
        elapsed_seconds=build_elapsed,
        peak_memory_bytes=build_peak,
        source_provider=source_provider,
    )
    shutil.copyfile(Path(main_validation["metrics_path"]), output / "c3_main_metrics.csv")
    shutil.copyfile(Path(extended_validation["metrics_path"]), output / "c3_extended_metrics.csv")
    read_extended = records.read_metrics(config_path, extended_root)
    read_main = records.read_metrics(config_path, main_root)
    main_checked = main_validation["checked"]
    extended_checked = extended_validation["checked"]
    sample_effects = list(extended_checked.samples)
    groups = list(extended_checked.groups)
    strata = list(extended_checked.strata)
    _write_csv(
        output / "c3_per_sample_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_id", "sample_id",
            "origin", "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d", "member_count",
        ],
        [_effect_row(effect) for effect in sample_effects],
    )
    _write_csv(
        output / "c3_group_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_id", "member_count",
            "members", "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d",
        ],
        [_group_row(group) for group in groups],
    )
    _write_csv(
        output / "c3_stratum_effects.csv",
        [
            "dataset", "mechanism", "split", "model", "seed", "group_count", "sample_count",
            "e2", "e10", "ep", "e_reverse", "e_fill", "s", "g", "d",
        ],
        [_stratum_row(stratum) for stratum in strata],
    )
    step_rows: list[dict[str, Any]] = []
    for effect in sample_effects:
        for step in range(10):
            step_rows.append(
                {
                    "sample_id": effect.sample_id,
                    "group_id": effect.group_id,
                    "mechanism": effect.mechanism,
                    "step": step + 1,
                    "short_clean_mse": effect.short_step_mse[step],
                    "long_clean_mse": effect.long_step_mse[step],
                    "long_shuffle_mean_mse": effect.shuffle_step_mse[step],
                    "reverse_mse": "" if effect.reverse_step_mse is None else effect.reverse_step_mse[step],
                    "fill_mse": "" if effect.fill_step_mse is None else effect.fill_step_mse[step],
                }
            )
    _write_csv(
        output / "c3_sample_step_scores.csv",
        [
            "sample_id", "group_id", "mechanism", "step", "short_clean_mse",
            "long_clean_mse", "long_shuffle_mean_mse", "reverse_mse", "fill_mse",
        ],
        step_rows,
    )

    bootstrap_main: list[dict[str, Any]] = []
    for stratum in strata:
        stratum_groups = [
            group for group in groups
            if (
                group.dataset, group.mechanism, group.split, group.model, group.seed
            ) == (
                stratum.dataset, stratum.mechanism, stratum.split, stratum.model, stratum.seed
            )
        ]
        result = evaluation.paired_group_bootstrap(stratum_groups)
        bootstrap_main.append(_bootstrap_payload(result))
    _write_json(output / "c3_bootstrap_main.json", {"results": bootstrap_main})

    # Hand checks and group-size-2/1 fixture.
    hand_e2 = Decimal("0.012")
    hand_e10 = Decimal("0.010")
    hand_ep = Decimal("0.019")
    hand = {
        "e2": float(hand_e2),
        "e10": float(hand_e10),
        "ep": float(hand_ep),
        "s": float(hand_ep - hand_e10),
        "g": float(hand_e2 - hand_e10),
        "d": float(hand_ep - hand_e2),
    }
    weighted_samples = [
        _make_sample_effect(mechanism="SYN-01", group_id="synthetic-g1", sample_id="g1-a", e2=0.010, e10=0.005, ep=0.020),
        _make_sample_effect(mechanism="SYN-01", group_id="synthetic-g1", sample_id="g1-b", e2=0.010, e10=0.005, ep=0.020),
        _make_sample_effect(mechanism="SYN-01", group_id="synthetic-g2", sample_id="g2-a", e2=0.100, e10=0.050, ep=0.200),
    ]
    weighted_groups = evaluation.group_effects(weighted_samples)
    weighted_strata = evaluation.stratum_effects(weighted_groups)
    _write_csv(
        output / "c3_group_weighting_fixture.csv",
        [
            "scope", "group_id", "member_count", "e2", "e10", "ep", "s", "g", "d",
        ],
        [
            {"scope": "group", "group_id": group.group_id, "member_count": group.member_count, "e2": group.e2, "e10": group.e10, "ep": group.ep, "s": group.s, "g": group.g, "d": group.d}
            for group in weighted_groups
        ]
        + [
            {"scope": "stratum", "group_id": "all", "member_count": sum(group.member_count for group in weighted_groups), "e2": strata[0].e2, "e10": strata[0].e10, "ep": strata[0].ep, "s": strata[0].s, "g": strata[0].g, "d": strata[0].d}
            for strata in [weighted_strata]
        ],
    )

    bootstrap_fixture_groups = [
        _make_group_effect(group_id="synthetic-g1", e2=0.010, e10=0.008, ep=0.015),
        _make_group_effect(group_id="synthetic-g2", e2=0.020, e10=0.010, ep=0.020),
        _make_group_effect(group_id="synthetic-g3", e2=0.012, e10=0.013, ep=0.010),
        _make_group_effect(group_id="synthetic-g4", e2=0.008, e10=0.009, ep=0.009),
        _make_group_effect(group_id="synthetic-g5", e2=0.015, e10=0.011, ep=0.018),
        _make_group_effect(group_id="synthetic-g6", e2=0.011, e10=0.011, ep=0.011),
    ]
    bootstrap_fixture = evaluation.paired_group_bootstrap(bootstrap_fixture_groups)
    independent_bootstrap = _bootstrap_independent(bootstrap_fixture)
    _write_json(
        output / "c3_bootstrap_fixture.json",
        {
            "bootstrap": _bootstrap_payload(bootstrap_fixture),
            "independent_recompute": independent_bootstrap,
        },
    )
    with (output / "c3_bootstrap_draws.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["record_type", "draw", "s", "g", "d"],
        )
        writer.writeheader()
        for index in range(bootstrap_fixture.resamples):
            writer.writerow(
                {
                    "record_type": "synthetic_fixture",
                    "draw": index + 1,
                    "s": bootstrap_fixture.s_bootstrap[index],
                    "g": bootstrap_fixture.g_bootstrap[index],
                    "d": bootstrap_fixture.d_bootstrap[index],
                }
            )
    with (output / "c3_bootstrap_indices.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["record_type", "draw"] + [f"group_{index + 1}" for index in range(len(bootstrap_fixture.group_ids))])
        for index, selection in enumerate(bootstrap_fixture.indices, start=1):
            writer.writerow(["synthetic_fixture", index] + list(selection))
    bootstrap_main_draws = []
    for payload in bootstrap_main:
        bootstrap_main_draws.append(
            {
                "mechanism": payload["mechanism"],
                "group_ids": payload["group_ids"],
                "s_interval": payload["s_interval"],
                "g_interval": payload["g_interval"],
                "d_interval": payload["d_interval"],
            }
        )
    _write_json(output / "c3_bootstrap_main_summary.json", {"results": bootstrap_main_draws})
    _write_json(
        output / "c3_hand_checks.json",
        {
            "single_group_example": hand,
            "expected": {"s": 0.009, "g": 0.002, "d": 0.007},
            "hand_matches": hand["s"] == 0.009 and hand["g"] == 0.002 and hand["d"] == 0.007,
            "group_weighting_fixture": {
                "group_count": len(weighted_groups),
                "member_counts": [group.member_count for group in weighted_groups],
                "member_e2_mean": float(np.mean([sample.e2 for sample in weighted_samples])),
                "group_equal_e2": weighted_strata[0].e2,
                "group_equal": weighted_strata[0].e2 == 0.055,
                "expected_group_equal_e2": 0.055,
                "not_member_weighted_e2": float(np.mean([sample.e2 for sample in weighted_samples])),
            },
            "bootstrap_fixture": _bootstrap_payload(bootstrap_fixture),
            "bootstrap_independent_recompute": independent_bootstrap,
            "limits": {
                "thresholds": False,
                "significance": False,
                "g1_decision": False,
                "scope": "synthetic fixture hand checks only",
            },
        },
    )
    # Negative failure evidence.
    main_manifests = [
        records.read_run_manifest(config_path, main_root, SHORT_RUN_ID),
        records.read_run_manifest(config_path, main_root, LONG_RUN_ID),
    ]
    extended_manifests = [
        records.read_run_manifest(config_path, extended_root, SHORT_RUN_ID),
        records.read_run_manifest(config_path, extended_root, LONG_RUN_ID),
    ]
    negative_rows = _negative_checks(
        split_rows=split_rows,
        main_rows=True,
        rows=read_main,
        manifests=main_manifests,
        config_sha=config_sha,
        data_sha=main_validation["data_sha256"],
        source_provider=source_provider,
    ) + _negative_checks(
        split_rows=split_rows,
        main_rows=False,
        rows=read_extended,
        manifests=extended_manifests,
        config_sha=config_sha,
        data_sha=extended_validation["data_sha256"],
        source_provider=source_provider,
    )
    _write_csv(
        output / "c3_negative_checks.csv",
        ["case", "scope", "failed_as_expected", "error_type", "field", "message"],
        negative_rows,
    )
    # Positive row-order check (A4 metrics are order-independent).
    shuffled_rows = list(reversed(read_main))
    row_order_ok = True
    try:
        evaluation.checked_evaluation(
            main_checked.split_rows,
            shuffled_rows,
            main_manifests,
            source_provider,
            expected_split=EXPECTED_SPLIT,
            expected_config_sha256=config_sha,
            expected_data_sha256=main_validation["data_sha256"],
            expected_dataset=EXPECTED_DATASET,
            include_optional=False,
            base_seed=DEFAULT_BASE_SEED,
        )
    except Exception:
        row_order_ok = False
    # Separate static A4 positive control. Its temporary A4 root is not kept
    # and its records are never mixed into the four-sample research strata.
    static_control = _static_a4_control(config_path)
    _write_json(output / "c3_static_control.json", static_control)
    (output / "c3_static_control_log.txt").write_text(
        "\n".join(
            [
                "C3-v2 separate static A4 positive control",
                "record_type=synthetic_fixture",
                f"sample_count={static_control['sample_count']}",
                f"main_rows={static_control['main_rows']}",
                f"clean_rows={static_control['clean_rows']}",
                f"shuffle_rows={static_control['shuffle_rows']}",
                f"permutations_distinct={static_control['shuffle_permutations_distinct']}",
                f"all_pixels_changed_zero={static_control['all_pixels_changed_zero']}",
                f"e2={static_control['e2']}",
                f"e10={static_control['e10']}",
                f"ep={static_control['ep']}",
                f"s={static_control['s']}",
                f"g={static_control['g']}",
                f"d={static_control['d']}",
                f"source_checks={static_control['source_checks']}",
                f"metric_checks={static_control['metric_checks']}",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    # Cross-process deterministic perturbation check.
    cross_process = _cross_process_evidence()
    _write_json(output / "c3_cross_process.json", cross_process)
    _write_json(
        output / "c3_a4_validation.json",
        {
            "config_sha256": config_sha,
            "main": _validation_payload(main_validation),
            "extended": _validation_payload(extended_validation),
            "row_order_validation_ok": row_order_ok,
            "run_manifests": main_manifests,
            "readback_note": "A4 split, run manifests and metrics were written, read back, and validated.",
        },
    )
    environment = {
        "python": sys.version,
        "executable": sys.executable,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "torch_required": False,
        "torch_imported": "torch" in sys.modules,
        "scope": "C3_v2_CPU_synthetic_fixture",
    }
    _write_json(output / "c3_environment.json", environment)
    (output / "c3_environment.txt").write_text(
        "\n".join(
            [
                f"python: {sys.version.splitlines()[0]}",
                f"interpreter: {sys.executable}",
                f"numpy: {np.__version__}",
                f"platform: {platform.platform()}",
                "torch_required: false",
                "record_type: synthetic_fixture",
                "scope: C3-v2 CPU synthetic fixture",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "stage": "C3-v2",
        "schema": "c3-validation-evidence-v2",
        "record_category": "synthetic_fixture_engineering_validation_not_a4",
        "epoch_utc": datetime.now(timezone.utc).isoformat(),
        "samples": len(samples),
        "main_rows": len(read_main),
        "extended_rows": len(read_extended),
        "main_rows_expected": len(samples) * 70,
        "extended_rows_expected": len(samples) * 90,
        "sample_effects": len(sample_effects),
        "groups": len(groups),
        "strata": len(strata),
        "group_weights": Counter(group.mechanism for group in groups),
        "run_ids": {"short": SHORT_RUN_ID, "long": LONG_RUN_ID},
        "config_sha256": config_sha,
        "data_sha256": main_validation["data_sha256"],
        "negative_checks_all_expected": all(row["failed_as_expected"] for row in negative_rows),
        "cross_process_match": cross_process["match"],
        "row_order_validation_ok": row_order_ok,
        "build_elapsed_seconds": build_elapsed,
        "build_peak_bytes": build_peak,
        "checked_entry": {
            "main_prewrite_checks": main_validation["prewrite_checks"],
            "main_postread_checks": main_validation["postread_checks"],
            "main_source_checks": main_validation["source_checks"],
            "extended_prewrite_checks": extended_validation["prewrite_checks"],
            "extended_postread_checks": extended_validation["postread_checks"],
            "extended_source_checks": extended_validation["source_checks"],
            "check_order": [
                "A4 complete pairing/run/version/duplicate validation",
                "C3 independent split source/tail/target recomputation",
                "C3 per-row target/plan/seed/permutation/pixels/protected/mechanism checks",
                "C3 split-authoritative per-sample/group/stratum effects",
            ],
        },
        "static_control": static_control,
        "static_control_separate": True,
        "a4_main_summary": main_validation["summary"],
        "a4_extended_summary": extended_validation["summary"],
        "bootstrap_main": bootstrap_main_draws,
        "zero_change_fixture": static_fixture["summary"],
        "flags": {
            "not_a4_formal_run": True,
            "synthetic_fixture": True,
            "no_training": True,
            "no_c2_weights": True,
            "no_torch_required": True,
            "no_gpu": True,
            "no_real_data": True,
            "no_pilot_check": True,
            "no_c4": True,
            "no_threshold_or_g1_decision": True,
        },
        "limits": [
            "C3 deterministic synthetic fixture engineering evidence only",
            "no thresholds, significance tests or G1 decision",
            "short interface is last-frame copy; long interface is a prefix-order test probe",
            "no C2 training weights and no C4 pilot run",
            "A4 fixture root is synthetic_fixture, not a trained or formal run",
        ],
    }
    _write_json(output / "c3_validation_metadata.json", summary)
    (output / "c3_summary.md").write_text(
        _summary_markdown(summary, sample_effects, groups, bootstrap_main, negative_rows, cross_process),
        encoding="utf-8",
        newline="\n",
    )
    return summary


def _summary_markdown(
    summary: Mapping[str, Any],
    sample_effects: Sequence[evaluation.SampleEffect],
    groups: Sequence[evaluation.GroupEffect],
    bootstrap_main: Sequence[Mapping[str, Any]],
    negative_rows: Sequence[Mapping[str, Any]],
    cross_process: Mapping[str, Any],
) -> str:
    lines = [
        "# C3 v2 targeted repair: checked source basis for perturbations and summaries",
        "",
        "This is CPU synthetic-fixture engineering evidence only. It is not an A4 formal run, "
        "not a training run, not a pilot_check or formal-test evaluation, and not a C4 pilot. "
        "Every A4 fixture row is `synthetic_fixture`; no C2 weights are loaded. C3-v2 keeps "
        "the C3-v1 samples, scoring formulas, fixed seeds, permutation rule and bootstrap rule.",
        "",
        "## C3-v2 checked entry and independent source basis",
        "",
        f"- Check order: {json.dumps(summary['checked_entry']['check_order'], ensure_ascii=True)}",
        f"- Main: {summary['checked_entry']['main_source_checks']} split source checks, "
        f"{summary['checked_entry']['main_prewrite_checks']} pre-write rows, "
        f"{summary['checked_entry']['main_postread_checks']} post-read rows.",
        f"- Extended: {summary['checked_entry']['extended_source_checks']} split source checks, "
        f"{summary['checked_entry']['extended_prewrite_checks']} pre-write rows, "
        f"{summary['checked_entry']['extended_postread_checks']} post-read rows.",
        "- Source pixels are recomputed as contiguous little-endian float32 T/C/H/W bytes; "
        "split source, protected-tail and target digests and row target/tail content are checked.",
        "- Perturbation seeds/permutations are rebuilt from complete identity, base seed 2024 and "
        "the full five-repeat dedup order; row seeds are never used as truth. Reverse/fill counts "
        "and cross-mechanism group membership are checked from split metadata.",
        "- The pure algebraic functions remain available for hand fixtures; production summaries "
        "in this file use the checked entry and split-authoritative samples/groups/strata.",
        "",
        "## Perturbations",
        "",
        f"- Base seed: {DEFAULT_BASE_SEED}; seed rule: {SEED_RULE}",
        f"- Dedup rule: {DEDUP_RULE}",
        f"- Permutation: {PERMUTATION_RULE}",
        f"- Reverse: {REVERSE_RULE}",
        f"- Fill: {FILL_RULE}",
        "- Only history indices 0..7 are changed; frames 8..9 and targets 10..19 are preserved.",
        f"- All-static zero-change fixture: {json.dumps(summary['zero_change_fixture'], ensure_ascii=True)}",
        "",
        "## A4 fixture tables",
        "",
        f"- Main table: {summary['main_rows']} rows (expected {summary['main_rows_expected']}); "
        f"{summary['samples']} samples. Extended: {summary['extended_rows']} rows "
        f"(expected {summary['extended_rows_expected']}).",
        f"- A4 main summary: {json.dumps(summary['a4_main_summary'], ensure_ascii=True)}",
        f"- A4 extended summary: {json.dumps(summary['a4_extended_summary'], ensure_ascii=True)}",
        f"- Run ids: short `{SHORT_RUN_ID}`, long `{LONG_RUN_ID}` (distinct cross-window run ids).",
        f"- Config SHA-256: `{summary['config_sha256']}`",
        f"- Data SHA-256: `{summary['data_sha256']}`",
        f"- Row-order validation: {summary['row_order_validation_ok']}",
        f"- Separate static A4 positive control: {json.dumps(summary['static_control'], ensure_ascii=True)}",
        "",
        "## Per-sample and group effects",
        "",
        "| mechanism | group | sample | E2 | E10 | Ep | S | G | D | reverse | fill |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for effect in sample_effects:
        lines.append(
            f"| {effect.mechanism} | {effect.group_id} | {effect.sample_id} | "
            f"{effect.e2:.9g} | {effect.e10:.9g} | {effect.ep:.9g} | "
            f"{effect.s:.9g} | {effect.g:.9g} | {effect.d:.9g} | "
            f"{'' if effect.e_reverse is None else format(effect.e_reverse, '.9g')} | "
            f"{'' if effect.e_fill is None else format(effect.e_fill, '.9g')} |"
        )
    lines.extend(
        [
            "",
            "Group-equal effects (members equal inside each group):",
            "",
            "| mechanism | group | members | E2 | E10 | Ep | S | G | D |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for group in groups:
        lines.append(
            f"| {group.mechanism} | {group.group_id} | {group.member_count} | "
            f"{group.e2:.9g} | {group.e10:.9g} | {group.ep:.9g} | "
            f"{group.s:.9g} | {group.g:.9g} | {group.d:.9g} |"
        )
    lines.extend(
        [
            "",
            "The short-window interface is last-frame copy; the long-window interface is the "
            "prefix-order probe. The short window is never passed to the long predictor.",
            "",
            "## Bootstrap",
            "",
            f"- Resamples: {bootstrap_main[0]['resamples'] if bootstrap_main else 2000}; "
            f"seed: {bootstrap_main[0]['bootstrap_seed'] if bootstrap_main else 731}; "
            "sorted complete group_ids; same group indices for S/G/D; D resampled directly.",
            "- Generator: python random.Random (Mersenne Twister); quantile rule: numpy.quantile(method='linear').",
            f"- Main bootstrap results: {json.dumps(summary['bootstrap_main'], ensure_ascii=True)}",
            "- Hand checks and independent bootstrap recompute are in `c3_hand_checks.json`.",
            "- No thresholds, significance tests, or G1 decision are produced.",
            "",
            "## Negative evidence and cross-process",
            "",
            f"- Negative checks expected-failure count: {sum(1 for row in negative_rows if row['failed_as_expected'])}/{len(negative_rows)} "
            f"(main {sum(1 for row in negative_rows if row['scope'] == 'main')}, "
            f"extended {sum(1 for row in negative_rows if row['scope'] == 'extended')}).",
            f"- Cross-process deterministic perturbation/prediction match: {cross_process['match']}",
            "- Failure rows are retained in `c3_negative_checks.csv`; no incomplete pairing is silently intersected.",
            "- Replayed v1 misses include target-shift/single-pixel/last-two-tail gates, ten-step "
            "pixels/seed/permutation forgeries, reverse/fill counts and split-authoritative mechanism membership.",
            "- The separate static control is a full 70-row A4 main fixture (50 shuffle rows, five "
            "distinct non-identity permutations, zero changed pixels, one sample, S/G/D all zero) and "
            "is not mixed into the four-sample strata.",
            "- Common-data v1/v2 comparison is written by the comparison helper as "
            "`c3_v1_v2_comparison.json`; C3-v1 first-failure records remain in the acceptance "
            "archive and are preserved separately.",
            "",
            "## Environment",
            "",
            f"- Python {sys.version.splitlines()[0]}; numpy {np.__version__}; torch required: false; torch imported: {'torch' in sys.modules}.",
            "- CPU synthetic fixture construction and scoring only; no GPU, downloads, training, or C2 weights.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C3 synthetic-fixture validation")
    parser.add_argument("--output", required=True, help="new C3 evidence directory")
    args = parser.parse_args(argv)
    try:
        summary = run_validation(output=Path(args.output))
    except Exception as error:  # noqa: BLE001
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "output": str(Path(args.output)),
                "samples": summary["samples"],
                "main_rows": summary["main_rows"],
                "extended_rows": summary["extended_rows"],
                "bootstrap_matches": summary["bootstrap_main"][0]["group_ids"] if summary["bootstrap_main"] else [],
                "negative_all_expected": summary["negative_checks_all_expected"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
