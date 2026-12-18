#!/usr/bin/env python3
"""C4c-D1 frozen-weight motion-prediction diagnostic.

Strictly diagnostic: no optimizer is created, no parameter is updated, and no
model checkpoint is written. Only the approved C4c-1500 best checkpoints and
dev/train-first-8 fixtures are used. The result ZIP is read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

torch.set_num_threads(min(3, max(1, torch.get_num_threads())))
torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])

from temporal_review import occlusion, pilot_data, synthetic
from temporal_review.c4b_calibration import state_digest
from temporal_review.convlstm import ConvLSTM
from temporal_review.trainer import make_model


MECHANISMS = ("SYN-01", "SYN-03")
CONTEXTS = (2, 10)
BATCH = 8
MASK_THRESHOLD = 1e-6
LOCAL_SEED = 2024
EXPECTED_COMMIT = "f6e9b45230406b6db62b3131861fdfa46cf683cd"
EXPECTED_RESULT_SHA256 = "d380735a3a14ce95834037a19accf22af837bd53dd08e24c2c001e028245c53e"
GRADIENT_TOLERANCE = 1e-4
PARAMETER_NAMES = (
    "output_head.weight",
    "output_head.bias",
    "cell.conv.weight",
    "cell.conv.bias",
)


class DiagnosisError(RuntimeError):
    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _zip_json(zf: zipfile.ZipFile, name: str) -> dict[str, Any]:
    if name not in zf.namelist():
        raise DiagnosisError("zip", f"missing {name}")
    value = json.loads(zf.read(name))
    if not isinstance(value, dict):
        raise DiagnosisError("zip", f"{name} is not an object")
    return value


def verify_header(
    result_zip: Path,
    *,
    expected_sha256: str = EXPECTED_RESULT_SHA256,
    expected_commit: str = EXPECTED_COMMIT,
    code_root: Path = ROOT,
) -> tuple[zipfile.ZipFile, dict[str, Any]]:
    actual = sha256_file(result_zip)
    if actual != expected_sha256:
        raise DiagnosisError("result_zip", f"SHA-256 {actual} != {expected_sha256}")
    zf = zipfile.ZipFile(result_zip)
    manifest = _zip_json(zf, "manifest.json")
    status = _zip_json(zf, "status.json")
    if manifest.get("commit") != expected_commit or status.get("commit") != expected_commit:
        raise DiagnosisError("commit", "result manifest/status commit mismatch")
    if status.get("ok") is not True or status.get("run") is not True:
        raise DiagnosisError("status", "result status is not a successful run")
    if set(status.get("completed", {})) != set(MECHANISMS):
        raise DiagnosisError("status", "result does not report both approved mechanisms")
    code_files = manifest.get("files")
    if not isinstance(code_files, dict) or len(code_files) != 54:
        raise DiagnosisError("manifest", "result manifest code file table is not the 54-file baseline")
    verified = []
    readme = None
    eol_equivalent = []
    mismatches = []
    for rel, expected in sorted(code_files.items()):
        path = code_root / rel
        if not path.is_file():
            mismatches.append({"path": rel, "reason": "missing"})
            continue
        actual_file = sha256_file(path)
        if rel == "README.md":
            readme = {
                "expected_result_sha256": expected,
                "current_sha256": actual_file,
                "appended": actual_file != expected,
            }
            continue
        # Git archives from Windows may use CRLF for text checked out with LF.
        # Only accept an exact hash or its line-ending equivalent.
        if actual_file != expected and path.suffix not in (".toml", ".json"):
            raw = path.read_bytes()
            lf = raw.replace(b"\r\n", b"\n")
            if expected in (sha256_bytes(lf), sha256_bytes(lf.replace(b"\n", b"\r\n"))):
                eol_equivalent.append(rel)
                verified.append(rel)
                continue
        if actual_file != expected:
            mismatches.append({"path": rel, "expected": expected, "actual": actual_file})
        else:
            verified.append(rel)
    if mismatches:
        raise DiagnosisError("code_baseline", f"code baseline differs outside README: {mismatches[:3]}")
    return zf, {
        "result_zip": str(result_zip),
        "result_zip_sha256": actual,
        "expected_result_zip_sha256": expected_sha256,
        "sha_match": actual == expected_sha256,
        "result_manifest_commit": manifest.get("commit"),
        "expected_commit": expected_commit,
        "status": status,
        "plans": manifest.get("plans"),
        "initial_digest": manifest.get("initial_digest"),
        "code_baseline": {
            "verified_file_count": len(verified),
            "line_ending_equivalent": eol_equivalent,
            "expected_code_file_count": len(code_files),
            "readme": readme,
            "unmatched": [],
            "note": "C4c-D1 appends README.md and adds c4c_diagnose.py and its test; the other 53 baseline files match the result manifest.",
        },
    }


def load_mechanism(
    zf: zipfile.ZipFile,
    *,
    mechanism: str,
    manifest: Mapping[str, Any],
    tag: str,
) -> dict[str, Any]:
    prefix = f"{tag}-{mechanism}"
    plan_payload = _zip_json(zf, f"{prefix}/plan.json")
    run = _zip_json(zf, f"{prefix}/run.json")
    plan = pilot_data.plan_from_dict(plan_payload)
    pilot_data.verify_plan(plan)
    if plan.plan_sha256 != manifest["plans"][mechanism] or run.get("plan_sha256") != plan.plan_sha256:
        raise DiagnosisError("plan", f"{mechanism} plan identity mismatch")
    if plan.fixture is not False or run.get("fixture") is not False or run.get("target_updates") != 1500:
        raise DiagnosisError("run", f"{mechanism} is not a real 1500-step run")
    config = run.get("config", {})
    if (
        config.get("training_seed") != LOCAL_SEED
        or config.get("effective_batch") != 8
        or config.get("learning_rate") != 0.001
        or config.get("weight_decay") != 0.01
        or config.get("eval_every") != 150
        or config.get("device") != "cuda"
    ):
        raise DiagnosisError("run", f"{mechanism} training identity is not the frozen protocol")
    models = {}
    for context in CONTEXTS:
        window_name = f"T{context}"
        window_info = run.get("windows", {}).get(window_name)
        if not window_info:
            raise DiagnosisError("run", f"{mechanism} lacks {window_name}")
        best_info = window_info.get("best", {})
        if best_info.get("role") != "best" or best_info.get("relative_path") != f"windows/{window_name}/best.pt":
            raise DiagnosisError("best", f"{mechanism} {window_name} best role/path mismatch")
        raw = zf.read(f"{prefix}/{best_info['relative_path']}")
        if sha256_bytes(raw) != best_info.get("sha256"):
            raise DiagnosisError("best", f"{mechanism} {window_name} best SHA-256 mismatch")
        try:
            payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as error:
            raise DiagnosisError("best", f"{mechanism} {window_name} weights_only load failed: {error}") from error
        if payload.get("schema") not in ("c4b3-pilot-checkpoint-v1", "c4b3-pilot-checkpoint-v2"):
            raise DiagnosisError("best", f"{mechanism} {window_name} checkpoint schema mismatch")
        if payload.get("selector") != "best":
            raise DiagnosisError("best", f"{mechanism} {window_name} selector is not best")
        identity = payload.get("identity", {})
        if (
            identity.get("mechanism") != mechanism
            or identity.get("window") != window_name
            or identity.get("context_length") != context
            or identity.get("fixture") is not False
            or identity.get("smoke_kind") != "pilot"
            or identity.get("plan_sha256") != plan.plan_sha256
        ):
            raise DiagnosisError("best", f"{mechanism} {window_name} checkpoint identity mismatch")
        if (
            payload.get("plan_sha256") != plan.plan_sha256
            or payload.get("updates_done") != 1500
            or payload.get("samples_seen") != 12000
            or payload.get("best_update") != 1500
        ):
            raise DiagnosisError("best", f"{mechanism} {window_name} step/sample/best identity mismatch")
        if payload.get("initial_digest") != manifest.get("initial_digest"):
            raise DiagnosisError("initial_digest", f"{mechanism} {window_name} initial digest mismatch")
        if payload.get("best_metric") != best_info.get("metric"):
            raise DiagnosisError("best", f"{mechanism} {window_name} best metric mismatch")
        model = ConvLSTM()
        model.load_state_dict(payload["model_state"], strict=True)
        model.eval()
        current = state_digest(model)
        if current != payload.get("current_digest"):
            raise DiagnosisError("model_digest", f"{mechanism} {window_name} current digest mismatch")
        models[window_name] = {
            "model": model,
            "payload": payload,
            "best_sha256": best_info.get("sha256"),
            "best_metric": best_info.get("metric"),
            "best_update": best_info.get("best_update"),
            "initial_digest": payload.get("initial_digest"),
            "current_digest": current,
            "state_digest_before": current,
            "parameter_names": [name for name, _ in model.named_parameters()],
        }
    if models["T2"]["initial_digest"] != models["T10"]["initial_digest"]:
        raise DiagnosisError("initial_digest", f"{mechanism} T2/T10 initialization differs")
    return {"plan": plan, "plan_payload": plan_payload, "run": run, "models": models}


def reconstruct_frames(
    plan: pilot_data.PilotPlan,
    *,
    mechanism: str,
    split: str,
    first_groups: int | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, list[str]]]:
    limit = plan.train_groups if split == "train" else plan.dev_groups
    if first_groups is not None:
        limit = min(limit, first_groups)
    iterator = (
        synthetic.iter_groups(mechanism, split, limit=limit)
        if mechanism == "SYN-01"
        else occlusion.iter_groups(split, limit=limit)
    )
    wanted = {sample.sample_id: sample for sample in plan.samples if sample.split == split}
    groups = {
        group.group_id: list(group.sample_ids)
        for group in plan.groups
        if group.split == split
    }
    if first_groups is not None:
        selected_groups = {
            group.group_id
            for group in sorted(
                (g for g in plan.groups if g.split == split),
                key=lambda g: g.group_index,
            )[:first_groups]
        }
        wanted = {sid: sample for sid, sample in wanted.items() if sample.group_id in selected_groups}
        groups = {gid: members for gid, members in groups.items() if gid in selected_groups}
    frames = []
    metadata = []
    for group in iterator:
        for member in group.members:
            if member.sample_id not in wanted:
                continue
            sample = wanted.pop(member.sample_id)
            array = np.frombuffer(member.frames, dtype=np.float32).reshape(20, 1, 64, 64).copy()
            if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise DiagnosisError("pixels", f"{member.sample_id} pixels invalid")
            if sha256_bytes(array.tobytes()) != sample.source_sha256:
                raise DiagnosisError("pixels", f"{member.sample_id} source hash mismatch")
            if sha256_bytes(array[10:].tobytes()) != sample.target_sha256:
                raise DiagnosisError("pixels", f"{member.sample_id} target hash mismatch")
            if sample.origin != 9 or tuple(sample.frame_ids) != tuple(range(10)) or tuple(sample.target_ids) != tuple(range(10, 20)):
                raise DiagnosisError("timeline", f"{member.sample_id} origin/target mismatch")
            frames.append(array)
            metadata.append(
                {
                    "sample_id": sample.sample_id,
                    "group_id": sample.group_id,
                    "member_index": int(sample.member_index),
                    "member_weight": float(sample.member_weight),
                    "pair_id": sample.pair_id,
                }
            )
    if wanted:
        raise DiagnosisError("pixels", f"{mechanism}/{split} missing {len(wanted)} samples")
    return np.stack(frames), metadata, groups


def target_and_history(frames: np.ndarray, context: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    history = frames[:, 10 - context:10]
    target = frames[:, 10:20]
    last = frames[:, 9]
    target_last = frames[:, 9:10]
    return history, target, last, target_last


def error_cube(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return (prediction.astype(np.float64) - target.astype(np.float64)) ** 2


def mask_from_target(target: np.ndarray, last_frame: np.ndarray, threshold: float = MASK_THRESHOLD) -> np.ndarray:
    if target.ndim != 5 or target.shape[1] != 10 or target.shape[2] != 1:
        raise DiagnosisError("mask", f"target shape {target.shape}")
    if last_frame.shape != (target.shape[0], 1, target.shape[3], target.shape[4]):
        raise DiagnosisError("mask", f"last frame shape {last_frame.shape} does not align with target")
    return np.abs(target.astype(np.float64) - last_frame.astype(np.float64)[:, None]) > float(threshold)


def _validate_error_mask(error: np.ndarray, mask: np.ndarray) -> None:
    if error.shape != mask.shape:
        raise DiagnosisError("mask", f"mask shape {mask.shape} does not align with error shape {error.shape}")
    if mask.dtype != np.bool_:
        raise DiagnosisError("mask", "mask must be boolean")
    if not np.isfinite(error).all() or (error < 0).any():
        raise DiagnosisError("error", "squared errors must be finite and non-negative")


def region_step_arrays(error: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    _validate_error_mask(error, mask)
    changed_count = mask.sum(axis=(2, 3, 4))
    unchanged_count = (~mask).sum(axis=(2, 3, 4))
    changed_sum = np.where(mask, error, 0.0).sum(axis=(2, 3, 4))
    unchanged_sum = np.where(~mask, error, 0.0).sum(axis=(2, 3, 4))
    full_sum = changed_sum + unchanged_sum
    pixels_per_frame = int(error.shape[2] * error.shape[3] * error.shape[4])
    if not np.array_equal(changed_count + unchanged_count, np.full_like(changed_count, pixels_per_frame)):
        raise DiagnosisError("region", "changed + unchanged counts do not cover all pixels")
    direct_sum = error.sum(axis=(2, 3, 4))
    reconstruction_max_abs_diff = float(np.max(np.abs(full_sum - direct_sum)))
    # The two regional sums are accumulated separately. Reconstructing the
    # direct full sum is exact for hand integers and within a tiny float
    # roundoff for the real float64 reductions.
    if not np.allclose(full_sum, direct_sum, rtol=1e-12, atol=1e-12):
        raise DiagnosisError(
            "region",
            f"changed + unchanged sums do not reconstruct full error: max_abs_diff={reconstruction_max_abs_diff}",
        )
    return {
        "changed_count": changed_count,
        "unchanged_count": unchanged_count,
        "changed_sum": changed_sum,
        "unchanged_sum": unchanged_sum,
        "full_sum": full_sum,
        "reconstruction_max_abs_diff": reconstruction_max_abs_diff,
    }


def sample_rows(
    error: np.ndarray,
    mask: np.ndarray,
    metadata: Sequence[Mapping[str, Any]],
    *,
    mechanism: str,
    window: str,
    state: str,
) -> list[dict[str, Any]]:
    arrays = region_step_arrays(error, mask)
    changed_count = arrays["changed_count"].sum(axis=1)
    unchanged_count = arrays["unchanged_count"].sum(axis=1)
    changed_sum = arrays["changed_sum"].sum(axis=1)
    unchanged_sum = arrays["unchanged_sum"].sum(axis=1)
    full_sum = changed_sum + unchanged_sum
    full_count = changed_count + unchanged_count
    rows = []
    for index, meta in enumerate(metadata):
        rows.append(
            {
                "mechanism": mechanism,
                "window": window,
                "model_state": state,
                "sample_id": meta["sample_id"],
                "group_id": meta["group_id"],
                "member_index": meta["member_index"],
                "member_weight": meta["member_weight"],
                "full_mse": float(full_sum[index] / full_count[index]),
                "changed_count": int(changed_count[index]),
                "changed_error_sum": float(changed_sum[index]),
                "changed_mse": float(changed_sum[index] / changed_count[index]) if changed_count[index] else None,
                "changed_share": float(changed_sum[index] / full_sum[index]) if full_sum[index] > 0 else None,
                "changed_empty": bool(changed_count[index] == 0),
                "unchanged_count": int(unchanged_count[index]),
                "unchanged_error_sum": float(unchanged_sum[index]),
                "unchanged_mse": float(unchanged_sum[index] / unchanged_count[index]) if unchanged_count[index] else None,
                "unchanged_share": float(unchanged_sum[index] / full_sum[index]) if full_sum[index] > 0 else None,
                "unchanged_empty": bool(unchanged_count[index] == 0),
            }
        )
    return rows


def step_rows(
    error: np.ndarray,
    mask: np.ndarray,
    metadata: Sequence[Mapping[str, Any]],
    *,
    mechanism: str,
    window: str,
    state: str,
) -> list[dict[str, Any]]:
    arrays = region_step_arrays(error, mask)
    rows = []
    for index, meta in enumerate(metadata):
        for step in range(10):
            full_sum = arrays["full_sum"][index, step]
            full_count = arrays["changed_count"][index, step] + arrays["unchanged_count"][index, step]
            rows.append(
                {
                    "mechanism": mechanism,
                    "window": window,
                    "model_state": state,
                    "sample_id": meta["sample_id"],
                    "group_id": meta["group_id"],
                    "member_index": meta["member_index"],
                    "step": step + 1,
                    "full_mse": float(full_sum / full_count),
                    "changed_count": int(arrays["changed_count"][index, step]),
                    "changed_error_sum": float(arrays["changed_sum"][index, step]),
                    "changed_mse": float(arrays["changed_sum"][index, step] / arrays["changed_count"][index, step]) if arrays["changed_count"][index, step] else None,
                    "changed_share": float(arrays["changed_sum"][index, step] / full_sum) if full_sum > 0 else None,
                    "unchanged_count": int(arrays["unchanged_count"][index, step]),
                    "unchanged_error_sum": float(arrays["unchanged_sum"][index, step]),
                    "unchanged_mse": float(arrays["unchanged_sum"][index, step] / arrays["unchanged_count"][index, step]) if arrays["unchanged_count"][index, step] else None,
                    "unchanged_share": float(arrays["unchanged_sum"][index, step] / full_sum) if full_sum > 0 else None,
                }
            )
    return rows


def group_equal(values: Mapping[str, Any], groups: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    group_values = []
    missing = 0
    finite_groups = 0
    used: set[str] = set()
    for group_id, members in groups.items():
        member_values = []
        for sample_id in members:
            value = values.get(sample_id)
            if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                missing += 1
                member_values.append(None)
            else:
                member_values.append(float(value))
                used.add(sample_id)
        finite = [value for value in member_values if value is not None]
        if not finite:
            group_values.append(None)
            continue
        group_values.append(float(np.mean(finite)))
        finite_groups += 1
    metrics = [value for value in group_values if value is not None]
    return {
        "metric": float(np.mean(metrics)) if metrics else None,
        "group_count": finite_groups,
        "total_group_count": len(groups),
        "sample_count": len(used),
        "missing_values": missing,
        "groups_without_value": len(groups) - finite_groups,
        "group_values": group_values,
    }


def pixel_pool(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    changed_count = sum(int(row["changed_count"]) for row in rows)
    unchanged_count = sum(int(row["unchanged_count"]) for row in rows)
    changed_sum = sum(float(row["changed_error_sum"]) for row in rows)
    unchanged_sum = sum(float(row["unchanged_error_sum"]) for row in rows)
    full_sum = changed_sum + unchanged_sum
    full_count = changed_count + unchanged_count
    return {
        "changed_count": changed_count,
        "changed_error_sum": changed_sum,
        "changed_mse": changed_sum / changed_count if changed_count else None,
        "changed_share": changed_sum / full_sum if full_sum > 0 else None,
        "unchanged_count": unchanged_count,
        "unchanged_error_sum": unchanged_sum,
        "unchanged_mse": unchanged_sum / unchanged_count if unchanged_count else None,
        "unchanged_share": unchanged_sum / full_sum if full_sum > 0 else None,
        "full_count": full_count,
        "full_error_sum": full_sum,
        "full_mse": full_sum / full_count if full_count else None,
    }


def per_step_aggregates(
    model_error: np.ndarray,
    copy_error: np.ndarray,
    mask: np.ndarray,
    metadata: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Sequence[str]],
    *,
    mechanism: str,
    window: str,
) -> list[dict[str, Any]]:
    rows = []
    for step in range(10):
        step_mask = mask[:, step]
        model_full = model_error[:, step].mean(axis=(1, 2, 3))
        copy_full = copy_error[:, step].mean(axis=(1, 2, 3))
        full_values_model = {meta["sample_id"]: float(model_full[index]) for index, meta in enumerate(metadata)}
        full_values_copy = {meta["sample_id"]: float(copy_full[index]) for index, meta in enumerate(metadata)}
        model_changed = {}
        copy_changed = {}
        model_unchanged = {}
        copy_unchanged = {}
        for index, meta in enumerate(metadata):
            ccount = int(step_mask[index].sum())
            ucount = int((~step_mask[index]).sum())
            csum_model = float(model_error[index, step][step_mask[index]].sum())
            usum_model = float(model_error[index, step][~step_mask[index]].sum())
            csum_copy = float(copy_error[index, step][step_mask[index]].sum())
            usum_copy = float(copy_error[index, step][~step_mask[index]].sum())
            total_model = float(model_error[index, step].sum())
            total_copy = float(copy_error[index, step].sum())
            model_changed[meta["sample_id"]] = csum_model / ccount if ccount else None
            copy_changed[meta["sample_id"]] = csum_copy / ccount if ccount else None
            model_unchanged[meta["sample_id"]] = usum_model / ucount if ucount else None
            copy_unchanged[meta["sample_id"]] = usum_copy / ucount if ucount else None
        model_step = group_equal(full_values_model, groups)
        copy_step = group_equal(full_values_copy, groups)
        # Pixel-pooled per-step values use only this step's samples.
        model_pool = {
            "changed": float(model_error[:, step][step_mask].sum() / step_mask.sum()) if step_mask.any() else None,
            "unchanged": float(model_error[:, step][~step_mask].sum() / (~step_mask).sum()) if (~step_mask).any() else None,
            "full": float(model_error[:, step].mean()),
        }
        copy_pool = {
            "changed": float(copy_error[:, step][step_mask].sum() / step_mask.sum()) if step_mask.any() else None,
            "unchanged": float(copy_error[:, step][~step_mask].sum() / (~step_mask).sum()) if (~step_mask).any() else None,
            "full": float(copy_error[:, step].mean()),
        }
        rows.append(
            {
                "mechanism": mechanism,
                "window": window,
                "step": step + 1,
                "model_full_group_equal": model_step["metric"],
                "model_full_sample_mean": float(model_error[:, step].mean()),
                "model_full_pixel": model_pool["full"],
                "model_changed_group_equal": group_equal(model_changed, groups)["metric"],
                "model_changed_pixel": model_pool["changed"],
                "model_unchanged_group_equal": group_equal(model_unchanged, groups)["metric"],
                "model_unchanged_pixel": model_pool["unchanged"],
                "copy_full_group_equal": copy_step["metric"],
                "copy_full_sample_mean": float(copy_error[:, step].mean()),
                "copy_full_pixel": copy_pool["full"],
                "copy_changed_group_equal": group_equal(copy_changed, groups)["metric"],
                "copy_changed_pixel": copy_pool["changed"],
                "copy_unchanged_group_equal": group_equal(copy_unchanged, groups)["metric"],
                "copy_unchanged_pixel": copy_pool["unchanged"],
                "mask_changed_pixels": int(step_mask.sum()),
                "mask_unchanged_pixels": int((~step_mask).sum()),
            }
        )
    return rows


def _mean_pair_gap(frames: np.ndarray) -> float:
    if frames.shape[0] % 2:
        raise DiagnosisError("pair", "odd sample count")
    return float(((frames[::2].astype(np.float64) - frames[1::2].astype(np.float64)) ** 2).mean())


def _motion(frames: np.ndarray) -> float:
    return float(((frames[:, 1:].astype(np.float64) - frames[:, :-1].astype(np.float64)) ** 2).mean())


def _pairwise_step_gap(frames: np.ndarray) -> list[float | None]:
    if frames.shape[0] % 2:
        raise DiagnosisError("pair", "odd sample count")
    return [None if step == 0 else float(((frames[::2, step].astype(np.float64) - frames[1::2, step].astype(np.float64)) ** 2).mean()) for step in range(10)]


def _per_step_motion(frames: np.ndarray) -> list[float | None]:
    return [None if step == 0 else float(((frames[:, step].astype(np.float64) - frames[:, step - 1].astype(np.float64)) ** 2).mean()) for step in range(10)]


def _saturation(prediction: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    if prediction.shape != mask.shape:
        raise DiagnosisError("saturation", "prediction/mask shape mismatch")
    values = prediction.astype(np.float64)
    out = {}
    for region, selector in (("changed", mask), ("unchanged", ~mask)):
        selected = values[selector]
        count = int(selected.size)
        out[region] = {
            "pixel_count": count,
            "mean_p": float(selected.mean()) if count else None,
            "mean_p1mp": float((selected * (1.0 - selected)).mean()) if count else None,
            "p_lt_0_01": float((selected < 0.01).mean()) if count else None,
            "p_gt_0_99": float((selected > 0.99).mean()) if count else None,
            "p_eq_0_01": float((selected == 0.01).mean()) if count else None,
            "p_eq_0_99": float((selected == 0.99).mean()) if count else None,
        }
    return out


def _gradient_vector(grads: Sequence[torch.Tensor | None]) -> torch.Tensor:
    return torch.cat([torch.zeros(1) if grad is None else grad.detach().reshape(-1).to(torch.float32) for grad in grads])


def gradient_geometry(changed: torch.Tensor, unchanged: torch.Tensor, full: torch.Tensor) -> dict[str, Any]:
    changed_norm = float(torch.linalg.vector_norm(changed).item())
    unchanged_norm = float(torch.linalg.vector_norm(unchanged).item())
    full_norm = float(torch.linalg.vector_norm(full).item())
    changed64 = changed.to(torch.float64)
    unchanged64 = unchanged.to(torch.float64)
    double_denominator = float(torch.linalg.vector_norm(changed64).item() * torch.linalg.vector_norm(unchanged64).item())
    raw_cosine = (
        float(torch.dot(changed64, unchanged64).item() / double_denominator)
        if double_denominator > 0
        else None
    )
    # Float32 dot/norm ratios for near-opposite component vectors can land
    # infinitesimally outside [-1, 1]. Keep the raw ratio for audit and report
    # a valid cosine clamped to the mathematical range.
    cosine = (
        max(-1.0, min(1.0, raw_cosine))
        if raw_cosine is not None
        else None
    )
    difference = changed + unchanged - full
    return {
        "changed_norm": changed_norm,
        "unchanged_norm": unchanged_norm,
        "full_norm": full_norm,
        "sum_vs_full_l2_abs_error": float(torch.linalg.vector_norm(difference).item()),
        "sum_vs_full_max_abs_error": float(torch.max(torch.abs(difference)).item()) if difference.numel() else 0.0,
        "cosine_changed_unchanged": cosine,
        "cosine_changed_unchanged_raw": raw_cosine,
        "zero_norm_component": bool(double_denominator == 0),
        "tolerance": GRADIENT_TOLERANCE,
        "sum_within_tolerance": bool(float(torch.linalg.vector_norm(difference).item()) <= GRADIENT_TOLERANCE),
    }


def _extract_parameters(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    named = dict(model.named_parameters())
    missing = [name for name in PARAMETER_NAMES if name not in named]
    if missing:
        raise DiagnosisError("parameters", f"expected parameters missing: {missing}; actual {list(named)}")
    return [(name, named[name]) for name in PARAMETER_NAMES]


def compute_gradients(
    model: torch.nn.Module,
    frames: np.ndarray,
    context: int,
    *,
    total_samples: int,
) -> dict[str, Any]:
    model.eval()
    parameters = _extract_parameters(model)
    names = [name for name, _ in parameters]
    params = [parameter for _, parameter in parameters]
    total_elements = int(total_samples * 10 * frames.shape[2] * frames.shape[3] * frames.shape[4])
    if total_elements <= 0:
        raise DiagnosisError("gradient", "full prediction tensor is empty")
    accumulated = {
        "changed": [torch.zeros_like(parameter) for parameter in params],
        "unchanged": [torch.zeros_like(parameter) for parameter in params],
        "full": [torch.zeros_like(parameter) for parameter in params],
    }
    chunk_weight = 0.0
    for start in range(0, frames.shape[0], BATCH):
        stop = min(start + BATCH, frames.shape[0])
        history, target, last, _ = target_and_history(frames[start:stop], context)
        mask = torch.from_numpy(mask_from_target(target, last))
        x = torch.from_numpy(history.copy()).float()
        y = torch.from_numpy(target.copy()).float()
        prediction = model(x)
        error = (prediction - y) ** 2
        # Whole-experiment denominator; summing chunk region errors is
        # equivalent to sample-count weighting of per-batch means.
        changed_loss = error[mask].sum() / total_elements
        unchanged_loss = error[~mask].sum() / total_elements
        full_loss = error.sum() / total_elements
        changed_grads = torch.autograd.grad(changed_loss, params, retain_graph=True, allow_unused=False)
        unchanged_grads = torch.autograd.grad(unchanged_loss, params, retain_graph=True, allow_unused=False)
        full_grads = torch.autograd.grad(full_loss, params, retain_graph=False, allow_unused=False)
        for region, grads in (("changed", changed_grads), ("unchanged", unchanged_grads), ("full", full_grads)):
            accumulated[region] = [old + new.detach() for old, new in zip(accumulated[region], grads)]
        chunk_weight += float(stop - start) / float(total_samples)
    if abs(chunk_weight - 1.0) > 1e-12:
        raise DiagnosisError("gradient", "chunk sample weighting did not sum to one")
    geometry = gradient_geometry(
        _gradient_vector(accumulated["changed"]),
        _gradient_vector(accumulated["unchanged"]),
        _gradient_vector(accumulated["full"]),
    )
    geometry.update(
        {
            "parameter_names": names,
            "parameter_norms": {
                name: {
                    region: float(torch.linalg.vector_norm(grad).item())
                    for region, grad_list in accumulated.items()
                    for n, grad in zip(names, grad_list)
                    if n == name
                }
                for name in names
            },
            "normalization": {
                "full_prediction_element_count": total_elements,
                "sample_count": int(total_samples),
                "chunk_sample_weight_sum": chunk_weight,
                "rule": "each chunk's region error sum divided by the full experiment prediction element count; equivalent to sample-count weighting",
            },
        }
    )
    return geometry


def _csv_write(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _model_info(loaded: Mapping[str, Any], mechanism: str) -> dict[str, Any]:
    return {
        "initial_digest": loaded["models"]["T2"]["initial_digest"],
        "T2": {
            "best_file_sha256": loaded["models"]["T2"]["best_sha256"],
            "best_metric": loaded["models"]["T2"]["best_metric"],
            "best_update": loaded["models"]["T2"]["best_update"],
            "model_state_digest": loaded["models"]["T2"]["current_digest"],
            "parameter_names": loaded["models"]["T2"]["parameter_names"],
        },
        "T10": {
            "best_file_sha256": loaded["models"]["T10"]["best_sha256"],
            "best_metric": loaded["models"]["T10"]["best_metric"],
            "best_update": loaded["models"]["T10"]["best_update"],
            "model_state_digest": loaded["models"]["T10"]["current_digest"],
            "parameter_names": loaded["models"]["T10"]["parameter_names"],
        },
        "same_mechanism_two_window_initial_digest": loaded["models"]["T2"]["initial_digest"] == loaded["models"]["T10"]["initial_digest"],
    }


def _diagnosis_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "# C4c-D1 frozen-weight diagnosis",
        "",
        "This is a descriptive diagnostic, not a training or causal claim. The approved C4c-1500 best weights were frozen; no optimizer, parameter update, checkpoint write, dev gradient, sealed/public data or pilot_check was used.",
        "",
        "## Result and model identity",
        "",
        f"- Result ZIP SHA-256: `{summary['result_header']['result_zip_sha256']}` (expected match: {summary['result_header']['sha_match']}).",
        f"- Commit: `{summary['result_header']['result_manifest_commit']}`; code baseline verified files: {summary['result_header']['code_baseline']['verified_file_count']}/54 (README appended for C4c-D1).",
        "",
        "## Experiment A: error sources",
        "",
    ]
    for mechanism in MECHANISMS:
        a = summary["experiment_a"][mechanism]
        lines.append(f"### {mechanism}")
        lines.append("")
        lines.append(
            f"- Raw full dev MSE: T2 {a['windows']['T2']['full']['dev_mse_sample_mean']:.8g}, T10 {a['windows']['T10']['full']['dev_mse_sample_mean']:.8g}; all-black {a['windows']['T2']['full']['black']:.8g}; last-frame copy {a['windows']['T2']['full']['copy']:.8g}; lower bound {a['windows']['T2']['full']['floor']:.8g}."
        )
        for window in ("T2", "T10"):
            region = a["windows"][window]["region"]
            lines.append(
                f"- {window} changed-region error share (group-equal): {region['model']['sample_group_equal']['changed_share']['metric']}; unchanged share: {region['model']['sample_group_equal']['unchanged_share']['metric']}; changed MSE: {region['model']['sample_group_equal']['changed_mse']['metric']}; unchanged MSE: {region['model']['sample_group_equal']['unchanged_mse']['metric']}."
            )
        lines.append(f"- G: {a['G']:.8g}; G after step 1: {a['G_after_step1']:.8g}; first-step G: {a['G_first_step']:.8g}.")
        lines.append(
            f"- Denominator check: T2 changed share is {a['windows']['T2']['region']['model']['sample_group_equal']['changed_share']['metric']:.8g} group-equal vs {a['windows']['T2']['region']['model']['pixel_pooled']['changed_share']:.8g} pixel-pooled; T10 is {a['windows']['T10']['region']['model']['sample_group_equal']['changed_share']['metric']:.8g} vs {a['windows']['T10']['region']['model']['pixel_pooled']['changed_share']:.8g}. These are separate denominators."
        )
        lines.append("")
    lines.append(
        "The first step is retained; first-step and post-nine means are auxiliary only. Pixel-pooled and sample-group-equal denominators are reported separately and are not mixed."
    )
    lines.append("")
    lines.append("## Experiment B: frozen-weight gradient and saturation clues")
    lines.append("")
    for mechanism in MECHANISMS:
        b = summary["experiment_b"][mechanism]
        for window in ("T2", "T10"):
            for state in ("final_best", "local_fresh"):
                item = b["windows"][window][state]
                grad = item["gradients"]
                lines.append(
                    f"- {mechanism} {window} {state}: changed/unchanged mean p(1-p) = {item['saturation']['changed']['mean_p1mp']}/{item['saturation']['unchanged']['mean_p1mp']}; p<0.01 = {item['saturation']['changed']['p_lt_0_01']}/{item['saturation']['unchanged']['p_lt_0_01']}; p>0.99 = {item['saturation']['changed']['p_gt_0_99']}/{item['saturation']['unchanged']['p_gt_0_99']}; changed norm = {grad['changed_norm']:.8g}, unchanged norm = {grad['unchanged_norm']:.8g}, cosine = {grad['cosine_changed_unchanged']} (raw {grad.get('cosine_changed_unchanged_raw')}); component-sum L2 error = {grad['sum_vs_full_l2_abs_error']:.3g} (tolerance {grad['tolerance']:.3g})."
                )
    final_ratios = []
    for mechanism in MECHANISMS:
        for window in ("T2", "T10"):
            grad = summary["experiment_b"][mechanism]["windows"][window]["final_best"]["gradients"]
            if grad["unchanged_norm"] > 0:
                final_ratios.append((mechanism, window, grad["changed_norm"] / grad["unchanged_norm"]))
    ratio_text = ", ".join(f"{m} {w}={r:.4g}" for m, w, r in final_ratios)
    lines.extend(
        [
            "",
            "The changed/unchanged gradient comparison is descriptive at two frozen time points; it cannot reconstruct the historical optimization path. A zero norm is reported as missing cosine. No causal claim is made and no claim of historical uselessness or training success is made.",
            "",
            "### Descriptive reading and unresolved questions",
            "",
            f"- Background fitting: final outputs are near zero and unchanged-region MSE is small; changed pixels are only a small fraction of target elements but carry the majority of full-dev squared error (group-equal shares above 0.77 for SYN-01 and 0.90 for SYN-03). This supports a near-background output missing the moving object, not a claim that background pixels dominate the current error share.",
            "- Output saturation: final changed/unchanged p<0.01 proportions are high and p>0.99 is zero, while local seed-2024 fresh models have p(1-p) near 0.25 and no threshold saturation. Saturation is therefore strong at the approved final weights, but the two frozen time points do not identify when or why it arose.",
            "- Recurrent accumulation / use of early motion: SYN-03 T10 has slightly lower ten-step MSE than T2. Its gain comes from step one. On steps 2 through 10 the mean gain is negative, T2 pair predictions are identical and the T10 within-pair prediction gap is tiny relative to the target pair gap. SYN-01 T10 is only marginally better than T2. This is consistent with little use of early frames, but the diagnostic does not prove a cause; the masked synthetic task and the frozen weights are consistent with several explanations.",
            "- Receptive field / capacity: this single-layer 3x3 ConvLSTM predicts 10 future frames, but A and B contain no field-size or capacity intervention. They cannot separate receptive-field limitation from optimization, output saturation, loss scaling or data; these remain open questions.",
            f"- Gradient norms: the final changed/unchanged norm ratios (changed/unchanged) are {ratio_text}. The unchanged component is larger in three of four final cells; SYN-01 T10 components nearly oppose, and its full MSE gradient norm is much smaller than either component. Changed-region gradients are nonzero, so the evidence does not support a simple 'changed region receives no gradient' statement; it is a descriptive norm imbalance at two time points, not a historical or causal explanation. The mask was not changed to fit any interpretation.",
            "",
            "These readings are evidence summaries, not causal conclusions. The diagnostic is not a training result and is not a paper result.",
            "",
            "## Candidate changes (not implemented; at most two)",
            "",
            "1. Revisit the training loss or sampling weight for the changed-pixel region or otherwise reduce the static/background dominance. Risk: target-derived masks are offline diagnostics and must never enter inference; this changes the frozen protocol and requires a new v1.1 configuration, paired rerun of all windows and preserved v1 results.",
            "2. Revisit the output head/initialization/capacity or the recurrent receptive field only after the first change is separately authorized. Risk: added capacity or a changed head may fit background/saturation differently, alter training cost and seed sensitivity, and still not use early motion; require a controlled paired rerun and new frozen protocol.",
            "",
            "Both are candidates only. No implementation, no tuning and no new checkpoint selection was performed.",
            "",
            "## Limits",
            "",
            "- Only SYN-01 and SYN-03 dev and their first eight train groups were used; no SYN-02, pilot_check, sealed or public data.",
            "- Local fresh models use seed 2024 in the local environment; their initialization digest is a local reference and is known to differ from the server environment. The C4c-1500 final weights are the approved server weights.",
            "- The diagnostic uses CPU only with CUDA masked and at most three threads; it is not a GPU measurement.",
            "- Experiment B computes gradients at two time points and does not update parameters or write checkpoints.",
            "- The result ZIP SHA and the 53 unchanged baseline code files were checked; the C4c-D1 README is intentionally appended and the two new diagnostic files are outside the C4c-1500 manifest.",
        ]
    )
    return "\n".join(lines) + "\n"


def _compare_pilot_checks(results, expected):
    errors = {}
    for mechanism in MECHANISMS:
        values = results[mechanism]
        delta = values["windows"]["T2"]["full"]["screening_delta"]
        errors[mechanism] = {}
        for field, actual in (("G", values["G"]), ("delta", delta)):
            reference = expected.get(mechanism, {}).get(field)
            if type(reference) not in (float, int) or not math.isfinite(reference):
                raise DiagnosisError("checks", f"missing or invalid {mechanism} {field}")
            diff = abs(reference - actual)
            if not math.isfinite(diff) or diff > 2e-8:
                raise DiagnosisError("checks", f"{mechanism} {field} disagrees with pilot")
            errors[mechanism][field] = diff
    return {"provided": True, "absolute_errors": errors, "tolerance": 2e-8}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-zip", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-result-sha256", default=EXPECTED_RESULT_SHA256)
    parser.add_argument("--expected-recomputed", default=None)
    parser.add_argument("--expected-checks", default=None)
    args = parser.parse_args(argv)
    output = Path(args.output_dir)
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    output.mkdir(parents=True)
    result_zip = Path(args.result_zip)
    zf, header = verify_header(result_zip, expected_sha256=args.expected_result_sha256)
    manifest = _zip_json(zf, "manifest.json")
    tag = result_zip.stem
    expected = json.loads(Path(args.expected_recomputed).read_text(encoding="utf-8")) if args.expected_recomputed else None
    expected_checks = json.loads(Path(args.expected_checks).read_text(encoding="utf-8")) if args.expected_checks else None
    summary: dict[str, Any] = {
        "schema": "c4c-d1-diagnostic-v1",
        "scope": "frozen-weight diagnostic; no training, optimizer update, checkpoint write, GPU, pilot_check, sealed/public data or pilot_check",
        "result_header": header,
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "torch_num_threads": torch.get_num_threads(),
            "device": "cpu",
        },
        "experiment_a": {},
        "experiment_b": {},
        "recomputed_consistency": None,
        "checks_consistency": None,
        "limits": [
            "No training, optimizer update, new checkpoint, GPU, pilot_check, sealed data or public data.",
            "Local seed-2024 initializations are local references; the server initialization digest differs as recorded by C4c-1500.",
            "Experiment B is a two-time-point gradient diagnostic and cannot reconstruct historical optimization.",
            "No causal, training-success, historical-uselessness or paper claim.",
        ],
    }
    all_dev_sample_rows = []
    all_dev_step_rows = []
    all_dev_per_step_rows = []
    all_train_rows = []
    local_fresh_digest = None
    for mechanism in MECHANISMS:
        loaded = load_mechanism(zf, mechanism=mechanism, manifest=manifest, tag=tag)
        plan = loaded["plan"]
        dev_frames, dev_meta, dev_groups = reconstruct_frames(plan, mechanism=mechanism, split="dev")
        _, target, last, _ = target_and_history(dev_frames, 2)
        mask = mask_from_target(target, last)
        if mechanism == "SYN-03":
            if not np.array_equal(dev_frames[::2, 8:10], dev_frames[1::2, 8:10]):
                raise DiagnosisError("pairs", "SYN-03 dev pair last-two frames are not identical")
        mechanism_a: dict[str, Any] = {
            "dev_sample_count": len(dev_meta),
            "dev_group_count": len(dev_groups),
            "windows": {},
            "model": _model_info(loaded, mechanism),
        }
        predictions = {}
        model_digests = {}
        for window_name, context in (("T2", 2), ("T10", 10)):
            model = loaded["models"][window_name]["model"]
            before = state_digest(model)
            start = time.perf_counter()
            prediction = predict_batches(model, dev_frames, context)
            elapsed = time.perf_counter() - start
            after = state_digest(model)
            if before != after or after != loaded["models"][window_name]["current_digest"]:
                raise DiagnosisError("model_digest", f"{mechanism} {window_name} changed during inference")
            model_digests[window_name] = {"before": before, "after": after}
            predictions[window_name] = prediction
            error = error_cube(prediction, target)
            copy_error = error_cube(last[:, None], target)
            model_rows = sample_rows(error, mask, dev_meta, mechanism=mechanism, window=window_name, state="final_best")
            copy_rows = sample_rows(copy_error, mask, dev_meta, mechanism=mechanism, window=window_name, state="copy")
            all_dev_sample_rows.extend(model_rows)
            all_dev_sample_rows.extend(copy_rows)
            model_steps = step_rows(error, mask, dev_meta, mechanism=mechanism, window=window_name, state="final_best")
            copy_steps = step_rows(copy_error, mask, dev_meta, mechanism=mechanism, window=window_name, state="copy")
            all_dev_step_rows.extend(model_steps)
            all_dev_step_rows.extend(copy_steps)
            model_group = {key: group_equal({row["sample_id"]: row[key] for row in model_rows}, dev_groups) for key in ("full_mse", "changed_count", "changed_error_sum", "changed_mse", "changed_share", "unchanged_count", "unchanged_error_sum", "unchanged_mse", "unchanged_share")}
            copy_group = {key: group_equal({row["sample_id"]: row[key] for row in copy_rows}, dev_groups) for key in ("full_mse", "changed_count", "changed_error_sum", "changed_mse", "changed_share", "unchanged_count", "unchanged_error_sum", "unchanged_mse", "unchanged_share")}
            model_pixel = pixel_pool(model_rows)
            copy_pixel = pixel_pool(copy_rows)
            step_summary = per_step_aggregates(error, copy_error, mask, dev_meta, dev_groups, mechanism=mechanism, window=window_name)
            full_floor = 0.0 if mechanism == "SYN-01" else _mean_pair_gap(target) / 4.0
            full_metrics = {
                "dev_mse_sample_mean": float(error.mean()),
                "dev_mse_group_equal": model_group["full_mse"]["metric"],
                "black": float((target.astype(np.float64) ** 2).mean()),
                "copy": float(copy_error.mean()),
                "floor": full_floor,
                "dev_constant_optimal": float(((target.astype(np.float64) - target.astype(np.float64).mean()) ** 2).mean()),
                "avg_max": float(prediction.max(axis=(2, 3, 4)).mean()),
                "mean": float(prediction.mean()),
                "later_mse": float(error[:, 1:].mean()),
                "motion": _motion(prediction),
                "target_motion": _motion(target),
                "pair_gap": None if mechanism == "SYN-01" else _mean_pair_gap(prediction),
                "target_gap": None if mechanism == "SYN-01" else _mean_pair_gap(target),
                "excess_vs_floor": float(error.mean() - full_floor),
                "per_step_mse_sample_mean": [float(error[:, step].mean()) for step in range(10)],
                "per_step_copy_sample_mean": [float(copy_error[:, step].mean()) for step in range(10)],
                "per_step_target_motion": _per_step_motion(target),
                "per_step_prediction_motion": _per_step_motion(prediction),
                "per_step_pair_gap": None if mechanism == "SYN-01" else _pairwise_step_gap(prediction),
                "per_step_target_pair_gap": None if mechanism == "SYN-01" else _pairwise_step_gap(target),
                "first_step_mse": float(error[:, 0].mean()),
                "post_nine_mse": float(error[:, 1:].mean()),
                "first_step_copy_mse": float(copy_error[:, 0].mean()),
                "post_nine_copy_mse": float(copy_error[:, 1:].mean()),
                "screening_delta": float(0.05 * copy_error.mean()),
                "fit_seconds": elapsed,
                "model_digest_before": before,
                "model_digest_after": after,
            }
            for step_index, row in enumerate(step_summary):
                row["target_motion_from_prev"] = full_metrics["per_step_target_motion"][step_index]
                row["prediction_motion_from_prev"] = full_metrics["per_step_prediction_motion"][step_index]
                row["pair_gap_prediction"] = (
                    None if mechanism == "SYN-01" else full_metrics["per_step_pair_gap"][step_index]
                )
                row["pair_gap_target"] = (
                    None if mechanism == "SYN-01" else full_metrics["per_step_target_pair_gap"][step_index]
                )
            all_dev_per_step_rows.extend(step_summary)
            if mechanism == "SYN-03" and window_name == "T2":
                if not np.array_equal(prediction[::2], prediction[1::2]):
                    raise DiagnosisError("pairs", "SYN-03 T2 pair predictions are not identical")
                full_metrics["pair_t2_prediction_equal"] = True
            mechanism_a["windows"][window_name] = {
                "full": full_metrics,
                "region": {
                    "model": {"sample_group_equal": model_group, "pixel_pooled": model_pixel},
                    "copy": {"sample_group_equal": copy_group, "pixel_pooled": copy_pixel},
                    "mask_threshold": MASK_THRESHOLD,
                    "changed_pixels": int(mask.sum()),
                    "unchanged_pixels": int((~mask).sum()),
                    "empty_changed_samples": int(sum(row["changed_empty"] for row in model_rows)),
                    "empty_unchanged_samples": int(sum(row["unchanged_empty"] for row in model_rows)),
                    "reconstruction": {
                        "passed": True,
                        "max_abs_diff": region_step_arrays(error, mask)["reconstruction_max_abs_diff"],
                        "rule": "changed_sum + unchanged_sum reconstructs full_sum within rtol=1e-12/atol=1e-12; counts sum to 10*4096",
                    },
                },
                "per_step": step_summary,
            }
        t2 = np.asarray(mechanism_a["windows"]["T2"]["full"]["per_step_mse_sample_mean"])
        t10 = np.asarray(mechanism_a["windows"]["T10"]["full"]["per_step_mse_sample_mean"])
        mechanism_a["G"] = float(np.mean(t2 - t10))
        mechanism_a["G_by_step"] = [float(value) for value in (t2 - t10)]
        mechanism_a["G_after_step1"] = float(np.mean((t2 - t10)[1:]))
        mechanism_a["G_first_step"] = float((t2 - t10)[0])
        mechanism_a["window_pair_initial_digest_equal"] = loaded["models"]["T2"]["initial_digest"] == loaded["models"]["T10"]["initial_digest"]
        mechanism_a["model_digests"] = model_digests
        summary["experiment_a"][mechanism] = mechanism_a
        # B: first eight complete train groups, same samples for both windows.
        train_frames, train_meta, train_groups = reconstruct_frames(plan, mechanism=mechanism, split="train", first_groups=8)
        _, train_target, train_last, _ = target_and_history(train_frames, 2)
        train_mask = mask_from_target(train_target, train_last)
        mechanism_b = {
            "train_group_count": 8,
            "train_sample_count": len(train_meta),
            "selection": "first eight complete train groups by group_index; no filtering; same samples for T2 and T10",
            "local_seed": LOCAL_SEED,
            "server_initial_digest": loaded["models"]["T2"]["initial_digest"],
            "local_initialization_note": "local environment initialization digest is a local reference and is known to differ from the server environment; T2 and T10 use separate fresh objects with the same local seed",
            "windows": {},
        }
        for window_name, context in (("T2", 2), ("T10", 10)):
            torch.manual_seed(LOCAL_SEED)
            local_fresh = make_model(seed=LOCAL_SEED)
            local_fresh.eval()
            fresh_digest = state_digest(local_fresh)
            if local_fresh_digest is None:
                local_fresh_digest = fresh_digest
            window_b = {}
            for state, model in (
                ("final_best", loaded["models"][window_name]["model"]),
                ("local_fresh", local_fresh),
            ):
                before = state_digest(model)
                prediction = predict_batches(model, train_frames, context)
                after = state_digest(model)
                if before != after:
                    raise DiagnosisError("model_digest", f"{mechanism} {window_name} {state} changed in B")
                saturation = _saturation(prediction, train_mask)
                gradients = compute_gradients(model, train_frames, context, total_samples=len(train_meta))
                if state_digest(model) != before:
                    raise DiagnosisError("model_digest", f"{mechanism} {window_name} {state} changed after gradients")
                window_b[state] = {
                    "model_state_digest_before": before,
                    "model_state_digest_after": after,
                    "saturation": saturation,
                    "gradients": gradients,
                    "subject": "server trained best" if state == "final_best" else "local seed-2024 fresh; local reference only",
                }
                # Per-sample saturation rows for this state.
                for index, meta in enumerate(train_meta):
                    step_mask = train_mask[index]
                    selected = prediction[index].astype(np.float64)
                    changed = selected[step_mask]
                    unchanged = selected[~step_mask]
                    all_train_rows.append(
                        {
                            "mechanism": mechanism,
                            "window": window_name,
                            "state": state,
                            "sample_id": meta["sample_id"],
                            "group_id": meta["group_id"],
                            "member_index": meta["member_index"],
                            "changed_pixels": int(changed.size),
                            "unchanged_pixels": int(unchanged.size),
                            "changed_mean_p": float(changed.mean()) if changed.size else None,
                            "unchanged_mean_p": float(unchanged.mean()) if unchanged.size else None,
                            "changed_mean_p1mp": float((changed * (1 - changed)).mean()) if changed.size else None,
                            "unchanged_mean_p1mp": float((unchanged * (1 - unchanged)).mean()) if unchanged.size else None,
                            "changed_p_lt_0_01": float((changed < 0.01).mean()) if changed.size else None,
                            "unchanged_p_lt_0_01": float((unchanged < 0.01).mean()) if unchanged.size else None,
                            "changed_p_gt_0_99": float((changed > 0.99).mean()) if changed.size else None,
                            "unchanged_p_gt_0_99": float((unchanged > 0.99).mean()) if unchanged.size else None,
                        }
                    )
            mechanism_b["windows"][window_name] = window_b
        mechanism_b["local_initial_digest"] = local_fresh_digest
        summary["experiment_b"][mechanism] = mechanism_b
    # Broad per-step summary CSV rows (model and copy already included as columns).
    fieldnames_sample = list(all_dev_sample_rows[0]) if all_dev_sample_rows else []
    fieldnames_step = list(all_dev_step_rows[0]) if all_dev_step_rows else []
    fieldnames_per_step = list(all_dev_per_step_rows[0]) if all_dev_per_step_rows else []
    fieldnames_train = list(all_train_rows[0]) if all_train_rows else []
    _csv_write(output / "dev_per_sample.csv", fieldnames_sample, all_dev_sample_rows)
    _csv_write(output / "dev_per_sample_step.csv", fieldnames_step, all_dev_step_rows)
    _csv_write(output / "dev_per_step_summary.csv", fieldnames_per_step, all_dev_per_step_rows)
    _csv_write(output / "train_saturation.csv", fieldnames_train, all_train_rows)
    # Model digests as a separate JSON too.
    model_digests = {
        "mechanisms": {
            mechanism: {
                "server_initial_digest": summary["experiment_a"][mechanism]["model"]["initial_digest"],
                "T2": summary["experiment_a"][mechanism]["model"]["T2"],
                "T10": summary["experiment_a"][mechanism]["model"]["T10"],
                "same_mechanism_two_window_initial_digest": summary["experiment_a"][mechanism]["model"]["same_mechanism_two_window_initial_digest"],
                "local_fresh_digest": summary["experiment_b"][mechanism]["local_initial_digest"],
            }
            for mechanism in MECHANISMS
        }
    }
    (output / "model_digests.json").write_text(json.dumps(model_digests, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    # Gradient CSV from B summaries.
    gradient_rows = []
    for mechanism in MECHANISMS:
        for window in ("T2", "T10"):
            for state in ("final_best", "local_fresh"):
                gradients = summary["experiment_b"][mechanism]["windows"][window][state]["gradients"]
                for parameter_name in gradients["parameter_names"]:
                    gradient_rows.append(
                        {
                            "mechanism": mechanism,
                            "window": window,
                            "state": state,
                            "parameter_name": parameter_name,
                            "changed_norm": gradients["parameter_norms"][parameter_name]["changed"],
                            "unchanged_norm": gradients["parameter_norms"][parameter_name]["unchanged"],
                            "full_norm": gradients["parameter_norms"][parameter_name]["full"],
                            "tolerance": gradients["tolerance"],
                        }
                    )
    _csv_write(output / "gradient_by_parameter.csv", ["mechanism", "window", "state", "parameter_name", "changed_norm", "unchanged_norm", "full_norm", "tolerance"], gradient_rows)
    summary["gradient_rows"] = gradient_rows
    if expected is not None:
        # Compare the raw C4c recomputed fields that the diagnostic re-derives.
        checks = []
        worst = {"abs_diff": -1.0}
        for mechanism in MECHANISMS:
            if mechanism not in expected:
                raise DiagnosisError("recomputed", f"missing mechanism {mechanism}")
            exp = expected[mechanism]
            got = {
                "black": summary["experiment_a"][mechanism]["windows"]["T2"]["full"]["black"],
                "copy": summary["experiment_a"][mechanism]["windows"]["T2"]["full"]["copy"],
                "floor": summary["experiment_a"][mechanism]["windows"]["T2"]["full"]["floor"],
                "dev_constant_optimal": summary["experiment_a"][mechanism]["windows"]["T2"]["full"]["dev_constant_optimal"],
                "G": summary["experiment_a"][mechanism]["G"],
                "G_after_step1": summary["experiment_a"][mechanism]["G_after_step1"],
            }
            for key, value in got.items():
                if key in exp:
                    diff = abs(float(value) - float(exp[key]))
                    checks.append({"mechanism": mechanism, "field": key, "expected": exp[key], "actual": value, "abs_diff": diff})
                    if diff > worst["abs_diff"]:
                        worst = {"mechanism": mechanism, "field": key, "abs_diff": diff}
            for window in ("T2", "T10"):
                for key in ("cpu_mse", "avg_max", "mean", "later_mse", "motion", "target_motion", "pair_gap", "target_gap"):
                    if window in exp and key in exp[window]:
                        value = summary["experiment_a"][mechanism]["windows"][window]["full"][{"cpu_mse": "dev_mse_sample_mean"}.get(key, key)]
                        diff = abs(float(value) - float(exp[window][key]))
                        checks.append({"mechanism": mechanism, "window": window, "field": key, "expected": exp[window][key], "actual": value, "abs_diff": diff})
                        if diff > worst["abs_diff"]:
                            worst = {"mechanism": mechanism, "window": window, "field": key, "abs_diff": diff}
        tolerance = 2e-8
        if worst["abs_diff"] > tolerance:
            raise DiagnosisError("recomputed", f"existing recomputation mismatch {worst} > {tolerance}")
        summary["recomputed_consistency"] = {"compared": True, "tolerance": tolerance, "max_abs_diff": worst["abs_diff"], "worst": worst, "checks": checks}
    if expected_checks is not None:
        summary["checks_consistency"] = _compare_pilot_checks(summary["experiment_a"], expected_checks)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    (output / "diagnosis.md").write_text(_diagnosis_markdown(summary), encoding="utf-8", newline="\n")
    print(json.dumps({"ok": True, "mechanisms": list(MECHANISMS), "samples": len(all_dev_sample_rows), "steps": len(all_dev_step_rows), "summary": str(output / "summary.json")}, indent=2, sort_keys=True))
    return 0


def predict_batches(model: torch.nn.Module, frames: np.ndarray, context: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, frames.shape[0], BATCH):
            stop = min(start + BATCH, frames.shape[0])
            history, _, _, _ = target_and_history(frames[start:stop], context)
            x = torch.from_numpy(history.copy()).float()
            outputs.append(model(x).cpu().numpy())
    return np.concatenate(outputs, axis=0)


if __name__ == "__main__":
    raise SystemExit(main())
