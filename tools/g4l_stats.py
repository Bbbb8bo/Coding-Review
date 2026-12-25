#!/usr/bin/env python3
"""Generate paired action-level bootstrap statistics and SVG figures for G4L.

The primary unit is an action class.  For each training seed, the 101 action
means from the 2-frame and 10-frame runs are paired before resampling.  The
three seed-level effects are then averaged in every bootstrap replicate.  This
keeps videos within an action from being treated as independent training
experiments and keeps seeds as the outer replication unit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


SEEDS = (2024, 2025, 2026)
WINDOWS = (2, 10)
KINDS = ("endpoint", "selection_best")
EXPECTED_ACTIONS = 101
EXPECTED_SAMPLES = 694
DEFAULT_BOOTSTRAPS = 20_000
DEFAULT_BOOTSTRAP_SEED = 20261225
METRIC_RE = re.compile(r"^metrics-seed(\d+)-window(\d+)-(endpoint|selection_best)\.json$")


class StatsError(ValueError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StatsError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise StatsError(f"metric file is not an object: {path}")
    return value


def discover_metrics(root: Path) -> dict[tuple[str, int, int], dict[str, Any]]:
    files = sorted(root.glob("metrics-seed*-window*-*.json"))
    metrics: dict[tuple[str, int, int], dict[str, Any]] = {}
    invariant_fields = (
        "dataset",
        "split",
        "schema",
        "config_sha256",
        "evaluation_manifest_sha256",
        "evaluation_cache_frames_sha256",
        "evaluation_cache_rows_sha256",
        "evaluation_cache_schema",
    )
    invariant_values: tuple[Any, ...] | None = None
    for path in files:
        match = METRIC_RE.match(path.name)
        if match is None:
            raise StatsError(f"unexpected metric filename: {path.name}")
        seed = int(match.group(1))
        window = int(match.group(2))
        kind = match.group(3)
        key = (kind, seed, window)
        if key in metrics:
            raise StatsError(f"duplicate metric: {path.name}")
        value = _read_json(path)
        if value.get("seed") != seed or value.get("window") != window:
            raise StatsError(f"filename and metric metadata disagree: {path.name}")
        if value.get("checkpoint_kind") != kind:
            raise StatsError(f"checkpoint kind mismatch: {path.name}")
        if value.get("sample_count") != EXPECTED_SAMPLES:
            raise StatsError(f"sample_count mismatch in {path.name}")
        if value.get("action_count") != EXPECTED_ACTIONS:
            raise StatsError(f"action_count mismatch in {path.name}")
        current_invariants = tuple(value.get(field) for field in invariant_fields)
        if invariant_values is None:
            invariant_values = current_invariants
        elif current_invariants != invariant_values:
            raise StatsError(f"shared evaluation metadata mismatch in {path.name}")
        actions = value.get("actions")
        if not isinstance(actions, list) or len(actions) != EXPECTED_ACTIONS:
            raise StatsError(f"actions mismatch in {path.name}")
        action_map: dict[str, float] = {}
        for row in actions:
            if not isinstance(row, dict) or not isinstance(row.get("action"), str):
                raise StatsError(f"invalid action row in {path.name}")
            action = row["action"]
            if action in action_map:
                raise StatsError(f"duplicate action {action} in {path.name}")
            mse = row.get("mse")
            if not isinstance(mse, (int, float)) or not math.isfinite(float(mse)):
                raise StatsError(f"invalid action MSE in {path.name}: {action}")
            action_map[action] = float(mse)
        value = dict(value)
        value["_path"] = str(path)
        value["_action_map"] = action_map
        metrics[key] = value
    expected = {(kind, seed, window) for kind in KINDS for seed in SEEDS for window in WINDOWS}
    if set(metrics) != expected:
        missing = sorted(expected - set(metrics))
        extra = sorted(set(metrics) - expected)
        raise StatsError(f"metric grid mismatch, missing={missing}, extra={extra}")
    action_sets = {tuple(sorted(value["_action_map"])) for value in metrics.values()}
    if len(action_sets) != 1:
        raise StatsError("metric files do not share one action roster")
    sample_sets = set()
    sample_action_sets = set()
    for value in metrics.values():
        samples = value.get("samples")
        if not isinstance(samples, list) or len(samples) != EXPECTED_SAMPLES:
            raise StatsError(f"samples mismatch in {value['_path']}")
        sample_map: dict[str, tuple[str, float]] = {}
        for row in samples:
            if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str) or not isinstance(row.get("action"), str):
                raise StatsError(f"invalid sample row in {value['_path']}")
            sample_id = row["sample_id"]
            mse = row.get("mse")
            if sample_id in sample_map or not isinstance(mse, (int, float)) or not math.isfinite(float(mse)):
                raise StatsError(f"invalid sample MSE in {value['_path']}: {sample_id}")
            sample_map[sample_id] = (row["action"], float(mse))
        value["_sample_map"] = sample_map
        sample_sets.add(tuple(sorted(sample_map)))
        sample_action_sets.add(tuple(sorted((sample_id, action) for sample_id, (action, _mse) in sample_map.items())))
    if len(sample_sets) != 1:
        raise StatsError("metric files do not share one sample roster")
    if len(sample_action_sets) != 1:
        raise StatsError("metric files do not share one sample-to-action mapping")
    return metrics


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_provenance(evidence_root: Path, metrics: dict[tuple[str, int, int], dict[str, Any]]) -> dict[str, Any]:
    """Load portable package, archive and decoder provenance when supplied."""
    first = metrics[(KINDS[0], SEEDS[0], WINDOWS[0])]
    provenance: dict[str, Any] = {
        "config_sha256": first.get("config_sha256"),
        "evaluation_manifest_sha256": first.get("evaluation_manifest_sha256"),
        "cache_frames_sha256": first.get("evaluation_cache_frames_sha256"),
        "cache_rows_sha256": first.get("evaluation_cache_rows_sha256"),
        "cache_schema": first.get("evaluation_cache_schema"),
    }
    reindex_path = evidence_root / "reindex" / "reindex.json"
    if reindex_path.is_file():
        reindex = _read_json(reindex_path)
        provenance["reindex_schema"] = reindex.get("schema")
        provenance["archive_sha256"] = reindex.get("archive_sha256")
        tools = reindex.get("tools")
        if isinstance(tools, dict):
            if tools.get("ffmpeg_version") is not None:
                provenance["decoder"] = tools["ffmpeg_version"]
            if tools.get("ffmpeg_sha256") is not None:
                provenance["decoder_sha256"] = tools["ffmpeg_sha256"]
    hash_path = evidence_root / "input-sha256.txt"
    if hash_path.is_file():
        hashes: dict[str, str] = {}
        for line in hash_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                hashes[Path(parts[1]).name] = parts[0].lower()
        for name in sorted(hashes):
            if name.lower().startswith("g4l-") and name.lower().endswith(".zip"):
                provenance["evaluation_package_sha256"] = hashes[name]
                break
        provenance.setdefault("archive_sha256", hashes.get("UCF101.rar"))
    return {key: value for key, value in provenance.items() if value is not None}


def _bootstrap_fixed_seed(
    short: np.ndarray,
    long: np.ndarray,
    count: int,
    seed: int,
    unit_count: int = EXPECTED_ACTIONS,
) -> dict[str, float]:
    if short.shape != long.shape or short.ndim != 2 or short.shape[0] != len(SEEDS) or short.shape[1] != unit_count:
        raise StatsError(f"bootstrap arrays must have shape (3, {unit_count})")
    rng = np.random.default_rng(seed)
    effects = np.empty(count, dtype=np.float64)
    relative = np.empty(count, dtype=np.float64)
    n_actions = short.shape[1]
    batch_size = 512
    offset = 0
    while offset < count:
        batch = min(batch_size, count - offset)
        indices = rng.integers(0, n_actions, size=(batch, n_actions))
        short_means = np.take(short, indices, axis=1).mean(axis=2).mean(axis=0)
        long_means = np.take(long, indices, axis=1).mean(axis=2).mean(axis=0)
        effects[offset : offset + batch] = long_means - short_means
        relative[offset : offset + batch] = (long_means - short_means) / short_means * 100.0
        offset += batch
    return {
        "delta_mean": float(np.mean(long) - np.mean(short)),
        "delta_ci_low": float(np.percentile(effects, 2.5)),
        "delta_ci_high": float(np.percentile(effects, 97.5)),
        "relative_mean_pct": float((np.mean(long) - np.mean(short)) / np.mean(short) * 100.0),
        "relative_ci_low_pct": float(np.percentile(relative, 2.5)),
        "relative_ci_high_pct": float(np.percentile(relative, 97.5)),
        "bootstrap_mass_nonpositive": float(np.mean(effects <= 0.0)),
        "bootstrap_count": int(count),
        "bootstrap_scope": "fixed_seed_action",
    }


def _bootstrap_seed_and_action(
    short: np.ndarray,
    long: np.ndarray,
    count: int,
    seed: int,
    unit_count: int = EXPECTED_ACTIONS,
) -> dict[str, float]:
    if short.shape != long.shape or short.ndim != 2 or short.shape[0] != len(SEEDS) or short.shape[1] != unit_count:
        raise StatsError(f"bootstrap arrays must have shape (3, {unit_count})")
    rng = np.random.default_rng(seed)
    effects = np.empty(count, dtype=np.float64)
    relative = np.empty(count, dtype=np.float64)
    n_seeds, n_actions = short.shape
    batch_size = 512
    offset = 0
    while offset < count:
        batch = min(batch_size, count - offset)
        seed_indices = rng.integers(0, n_seeds, size=(batch, n_seeds))
        action_indices = rng.integers(0, n_actions, size=(batch, n_seeds, n_actions))
        short_selected = short[seed_indices[:, :, None], action_indices]
        long_selected = long[seed_indices[:, :, None], action_indices]
        short_means = short_selected.mean(axis=2).mean(axis=1)
        long_means = long_selected.mean(axis=2).mean(axis=1)
        effects[offset : offset + batch] = long_means - short_means
        relative[offset : offset + batch] = (long_means - short_means) / short_means * 100.0
        offset += batch
    return {
        "delta_mean": float(np.mean(long) - np.mean(short)),
        "delta_ci_low": float(np.percentile(effects, 2.5)),
        "delta_ci_high": float(np.percentile(effects, 97.5)),
        "relative_mean_pct": float((np.mean(long) - np.mean(short)) / np.mean(short) * 100.0),
        "relative_ci_low_pct": float(np.percentile(relative, 2.5)),
        "relative_ci_high_pct": float(np.percentile(relative, 97.5)),
        "bootstrap_mass_nonpositive": float(np.mean(effects <= 0.0)),
        "bootstrap_count": int(count),
        "bootstrap_scope": "seed_and_action",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _svg_text(x: float, y: float, text: str, size: int = 13, anchor: str = "start", weight: str = "normal") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial, sans-serif" '
        f'font-size="{size}px" text-anchor="{anchor}" font-weight="{weight}">'
        f"{html.escape(text)}</text>"
    )


def _write_difference_svg(path: Path, rows: list[dict[str, Any]], ci_rows: list[dict[str, Any]]) -> None:
    width, height = 1120, 650
    left, right, top, bottom = 105, 45, 70, 115
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [float(row["delta_mse"]) for row in rows]
    for row in ci_rows:
        values.extend([float(row["delta_ci_low"]), float(row["delta_ci_high"])])
    lo = min(values + [0.0])
    hi = max(values + [0.0])
    pad = max((hi - lo) * 0.12, 0.00002)
    lo -= pad
    hi += pad
    scale_y = lambda value: top + (hi - value) / (hi - lo) * plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(_svg_text(width / 2, 30, "UCF101 window effect: long-context MSE minus short-context MSE", 18, "middle", "bold"))
    parts.append(_svg_text(width / 2, 52, "Action-balanced MSE, paired by action class and training seed", 12, "middle"))
    y0 = scale_y(0.0)
    parts.append(f'<line x1="{left}" y1="{y0:.2f}" x2="{width-right}" y2="{y0:.2f}" stroke="#555" stroke-dasharray="5,4"/>')
    for tick in np.linspace(lo, hi, 7):
        y = scale_y(float(tick))
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#e6e6e6"/>')
        parts.append(_svg_text(left - 10, y + 4, f"{tick:.5f}", 11, "end"))
    colors = {"endpoint": "#2166ac", "selection_best": "#1b9e77"}
    labels = {"endpoint": "endpoint", "selection_best": "selection_best"}
    groups = [("endpoint", "Seed effects")]
    group_rows = {kind: [row for row in rows if row["kind"] == kind] for kind in KINDS}
    group_width = plot_w / 2
    for group_index, kind in enumerate(KINDS):
        gx = left + group_width * group_index
        group = group_rows[kind]
        step = group_width / (len(group) + 1)
        parts.append(_svg_text(gx + group_width / 2, height - 83, labels[kind], 14, "middle", "bold"))
        for index, row in enumerate(group, start=1):
            x = gx + step * index
            y = scale_y(float(row["delta_mse"]))
            zero = scale_y(0.0)
            bar_y = min(y, zero)
            bar_h = abs(zero - y)
            parts.append(f'<rect x="{x-15:.2f}" y="{bar_y:.2f}" width="30" height="{max(bar_h,1):.2f}" fill="{colors[kind]}" opacity="0.85"/>')
            parts.append(_svg_text(x, height - 62, str(row["seed"]), 11, "middle"))
        aggregate = next(item for item in ci_rows if item["kind"] == kind and item["bootstrap_scope"] == "seed_and_action")
        x = gx + group_width - step * 0.45
        ay = scale_y(float(aggregate["delta_mean"]))
        low = scale_y(float(aggregate["delta_ci_low"]))
        high = scale_y(float(aggregate["delta_ci_high"]))
        parts.append(f'<line x1="{x:.2f}" y1="{low:.2f}" x2="{x:.2f}" y2="{high:.2f}" stroke="#111" stroke-width="3"/>')
        parts.append(f'<line x1="{x-8:.2f}" y1="{low:.2f}" x2="{x+8:.2f}" y2="{low:.2f}" stroke="#111" stroke-width="3"/>')
        parts.append(f'<line x1="{x-8:.2f}" y1="{high:.2f}" x2="{x+8:.2f}" y2="{high:.2f}" stroke="#111" stroke-width="3"/>')
        parts.append(f'<circle cx="{x:.2f}" cy="{ay:.2f}" r="6" fill="#111"/>')
        parts.append(_svg_text(x, height - 62, "mean", 11, "middle", "bold"))
    parts.append(_svg_text(24, top + plot_h / 2, "MSE difference", 12, "middle"))
    parts.append(f'<g transform="translate(24,{top + plot_h / 2}) rotate(-90)">{_svg_text(0, 0, "MSE difference", 12, "middle")}</g>')
    parts.append(_svg_text(width - 50, height - 25, "bars: 3 seed-specific effects; dot and whisker: mean with 95% seed-and-action interval", 11, "end"))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_distribution_svg(path: Path, action_rows: list[dict[str, Any]]) -> None:
    width, height = 1120, 620
    left, right, top, bottom = 90, 40, 70, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    panels = {kind: [float(row["delta_mse"]) for row in action_rows if row["kind"] == kind] for kind in KINDS}
    lo = min(min(values) for values in panels.values())
    hi = max(max(values) for values in panels.values())
    pad = max((hi - lo) * 0.08, 0.00002)
    lo -= pad
    hi += pad
    scale_x = lambda value: left + (value - lo) / (hi - lo) * plot_w
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append('<rect width="100%" height="100%" fill="white"/>')
    parts.append(_svg_text(width / 2, 30, "Distribution of action-level window differences", 18, "middle", "bold"))
    parts.append(_svg_text(width / 2, 52, "Positive values mean the 10-frame model has higher MSE", 12, "middle"))
    colors = {"endpoint": "#2166ac", "selection_best": "#1b9e77"}
    for index, kind in enumerate(KINDS):
        y = top + 110 + index * 190
        values = np.asarray(panels[kind], dtype=float)
        parts.append(_svg_text(left - 12, y - 45, kind, 14, "end", "bold"))
        parts.append(f'<line x1="{left}" y1="{y}" x2="{width-right}" y2="{y}" stroke="#777"/>')
        zero = scale_x(0.0)
        parts.append(f'<line x1="{zero:.2f}" y1="{y-65}" x2="{zero:.2f}" y2="{y+65}" stroke="#555" stroke-dasharray="5,4"/>')
        jitter = np.linspace(-48, 48, len(values))
        for value, offset in zip(values, jitter):
            parts.append(f'<circle cx="{scale_x(float(value)):.2f}" cy="{y+offset:.2f}" r="2.3" fill="{colors[kind]}" opacity="0.42"/>')
        parts.append(_svg_text(left, y + 88, f"n={len(values)} seed×action cells, not independent", 11, "start"))
        parts.append(_svg_text(width-right, y + 88, f"mean={np.mean(values):+.6f}", 11, "end"))
    for tick in np.linspace(lo, hi, 9):
        x = scale_x(float(tick))
        parts.append(f'<line x1="{x:.2f}" y1="{height-bottom+5}" x2="{x:.2f}" y2="{height-bottom+12}" stroke="#333"/>')
        parts.append(_svg_text(x, height-bottom+30, f"{tick:.4f}", 10, "middle"))
    parts.append(_svg_text(width / 2, height - 22, "Long-context MSE minus short-context MSE", 12, "middle"))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _write_markdown(
    path: Path,
    main_rows: list[dict[str, Any]],
    ci_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
    sample_ci_rows: list[dict[str, Any]],
) -> None:
    lines = [
        "# G4L UCF101 主表与配对 bootstrap 统计",
        "",
        "主评价单位是动作类别。每个 seed 内用 101 个动作的长窗减短窗差值做配对 bootstrap。结果同时报告固定训练 seed 条件下的区间，以及同时重采样 3 个训练 seed 和动作类别的 seed-aware 区间。",
        "",
        "## 主表",
        "",
        "| checkpoint | seed | 2-frame MSE | 10-frame MSE | delta | relative |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in main_rows:
        lines.append(
            f"| {row['kind']} | {row['seed']} | {float(row['short_mse']):.8f} | "
            f"{float(row['long_mse']):.8f} | {float(row['delta_mse']):+.8f} | "
            f"{float(row['relative_pct']):+.3f}% |"
        )
    lines.extend(["", "## 三种子均值与 95% 配对 bootstrap 区间", "", "| checkpoint | bootstrap scope | mean delta | 95% CI | mean relative | 95% CI | bootstrap mass delta <= 0 |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in ci_rows:
        lines.append(
            f"| {row['kind']} | {row['bootstrap_scope']} | {float(row['delta_mean']):+.8f} | "
            f"[{float(row['delta_ci_low']):+.8f}, {float(row['delta_ci_high']):+.8f}] | "
            f"{float(row['relative_mean_pct']):+.3f}% | "
            f"[{float(row['relative_ci_low_pct']):+.3f}%, {float(row['relative_ci_high_pct']):+.3f}%] | "
            f"{float(row['bootstrap_mass_nonpositive']):.4f} |"
        )
    lines.extend([
        "",
        "fixed_seed_action 区间把训练 seed 视为固定条件，适合描述当前三次训练的动作类别不确定性。seed_and_action 区间同时重采样 3 个训练 seed，得到 seed-aware descriptive interval。动作内视频均值按冻结评价清单处理，没有把视频误写成独立训练重复。三种 seed 的数量只有 3，所有区间都不应被解释成广泛泛化保证。",
        "selection_best 只作为条件性稳健性口径。当前清单记录了选择后的步数和哈希，但没有保存选择集分数或独立证明 evaluation 未参与选点，因此不能把它称为无偏估计。",
        "",
        "## sample-weighted 敏感性分析",
        "",
        "主表使用 action-balanced MSE。下面的 sample-weighted 结果只作为敏感性分析，不能替代主表，因为每个动作的视频数并不完全相同。",
        "",
        "| checkpoint | seed | sample-weighted 2-frame MSE | sample-weighted 10-frame MSE | delta |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in sample_rows:
        lines.append(
            f"| {row['kind']} | {row['seed']} | {float(row['short_mse']):.8f} | "
            f"{float(row['long_mse']):.8f} | {float(row['delta_mse']):+.8f} |"
        )
    lines.extend(["", "### sample-weighted bootstrap", "", "| checkpoint | scope | mean delta | 95% CI |", "|---|---|---:|---:|"])
    for row in sample_ci_rows:
        lines.append(
            f"| {row['kind']} | {row['bootstrap_scope']} | {float(row['delta_mean']):+.8f} | "
            f"[{float(row['delta_ci_low']):+.8f}, {float(row['delta_ci_high']):+.8f}] |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(evidence_root: Path, output: Path, bootstrap_count: int = DEFAULT_BOOTSTRAPS, bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED) -> dict[str, Any]:
    metrics = discover_metrics(evidence_root)
    output.mkdir(parents=True, exist_ok=True)
    action_names = sorted(next(iter(metrics.values()))["_action_map"])
    main_rows: list[dict[str, Any]] = []
    action_rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    sample_ci_rows: list[dict[str, Any]] = []
    sample_names = sorted(next(iter(metrics.values()))["_sample_map"])
    for kind_index, kind in enumerate(KINDS):
        short_matrix = np.asarray([[metrics[(kind, seed, 2)]["_action_map"][name] for name in action_names] for seed in SEEDS], dtype=float)
        long_matrix = np.asarray([[metrics[(kind, seed, 10)]["_action_map"][name] for name in action_names] for seed in SEEDS], dtype=float)
        deltas = long_matrix - short_matrix
        for seed_index, seed in enumerate(SEEDS):
            short_mean = float(np.mean(short_matrix[seed_index]))
            long_mean = float(np.mean(long_matrix[seed_index]))
            delta = long_mean - short_mean
            main_rows.append({
                "kind": kind,
                "seed": seed,
                "short_mse": short_mean,
                "long_mse": long_mean,
                "delta_mse": delta,
                "relative_pct": delta / short_mean * 100.0,
                "long_worse": bool(delta > 0.0),
            })
            for action_index, action in enumerate(action_names):
                delta_value = float(deltas[seed_index, action_index])
                action_rows.append({
                    "kind": kind,
                    "seed": seed,
                    "action": action,
                    "short_mse": float(short_matrix[seed_index, action_index]),
                    "long_mse": float(long_matrix[seed_index, action_index]),
                    "delta_mse": delta_value,
                    "relative_pct": delta_value / float(short_matrix[seed_index, action_index]) * 100.0,
                    "long_worse": bool(delta_value > 0.0),
                })
        fixed = _bootstrap_fixed_seed(short_matrix, long_matrix, bootstrap_count, bootstrap_seed + kind_index * 2)
        nested = _bootstrap_seed_and_action(short_matrix, long_matrix, bootstrap_count, bootstrap_seed + kind_index * 2 + 1)
        for ci in (fixed, nested):
            ci.update({
                "kind": kind,
                "seed_count": len(SEEDS),
                "action_count": len(action_names),
                "unit": "action_class",
                "bootstrap_seed": bootstrap_seed + kind_index * 2 + (0 if ci["bootstrap_scope"] == "fixed_seed_action" else 1),
            })
            ci_rows.append(ci)
        sample_short = np.asarray([[metrics[(kind, seed, 2)]["_sample_map"][name][1] for name in sample_names] for seed in SEEDS], dtype=float)
        sample_long = np.asarray([[metrics[(kind, seed, 10)]["_sample_map"][name][1] for name in sample_names] for seed in SEEDS], dtype=float)
        for seed_index, seed in enumerate(SEEDS):
            short_mean = float(np.mean(sample_short[seed_index]))
            long_mean = float(np.mean(sample_long[seed_index]))
            sample_rows.append({
                "kind": kind,
                "seed": seed,
                "short_mse": short_mean,
                "long_mse": long_mean,
                "delta_mse": long_mean - short_mean,
                "relative_pct": (long_mean - short_mean) / short_mean * 100.0,
            })
        sample_fixed = _bootstrap_fixed_seed(sample_short, sample_long, bootstrap_count, bootstrap_seed + 100 + kind_index * 2, len(sample_names))
        sample_nested = _bootstrap_seed_and_action(sample_short, sample_long, bootstrap_count, bootstrap_seed + 101 + kind_index * 2, len(sample_names))
        for ci in (sample_fixed, sample_nested):
            if ci["bootstrap_scope"] == "fixed_seed_action":
                ci["bootstrap_scope"] = "fixed_seed_sample"
            else:
                ci["bootstrap_scope"] = "seed_and_sample"
            ci.update({
                "kind": kind,
                "seed_count": len(SEEDS),
                "action_count": len(sample_names),
                "unit": "sample",
                "bootstrap_seed": bootstrap_seed + (100 if ci["bootstrap_scope"] == "fixed_seed_sample" else 101) + kind_index * 2,
            })
            sample_ci_rows.append(ci)
    main_fields = ["kind", "seed", "short_mse", "long_mse", "delta_mse", "relative_pct", "long_worse"]
    action_fields = ["kind", "seed", "action", "short_mse", "long_mse", "delta_mse", "relative_pct", "long_worse"]
    ci_fields = ["kind", "bootstrap_scope", "seed_count", "action_count", "unit", "bootstrap_seed", "bootstrap_count", "delta_mean", "delta_ci_low", "delta_ci_high", "relative_mean_pct", "relative_ci_low_pct", "relative_ci_high_pct", "bootstrap_mass_nonpositive"]
    _write_csv(output / "g4l_main_table.csv", main_rows, main_fields)
    _write_csv(output / "g4l_action_differences.csv", action_rows, action_fields)
    _write_csv(output / "g4l_bootstrap_ci.csv", ci_rows, ci_fields)
    _write_csv(output / "g4l_sample_weighted_sensitivity.csv", sample_rows, ["kind", "seed", "short_mse", "long_mse", "delta_mse", "relative_pct"])
    sample_ci_path = output / "g4l_sample_weighted_bootstrap_ci.csv"
    _write_csv(sample_ci_path, sample_ci_rows, ci_fields)
    _write_markdown(output / "g4l_main_table.md", main_rows, ci_rows, sample_rows, sample_ci_rows)
    _write_difference_svg(output / "g4l_window_difference.svg", main_rows, ci_rows)
    _write_distribution_svg(output / "g4l_action_delta_distribution.svg", action_rows)
    manifest = {
        "schema": "g4l_stats_manifest_v1",
        "evidence_root": evidence_root.name,
        "metric_count": len(metrics),
        "action_count": len(action_names),
        "sample_count": EXPECTED_SAMPLES,
        "seeds": list(SEEDS),
        "windows": list(WINDOWS),
        "checkpoint_kinds": list(KINDS),
        "shared_identities": {
            field: metrics[(KINDS[0], SEEDS[0], WINDOWS[0])].get(field)
            for field in (
                "dataset",
                "split",
                "schema",
                "config_sha256",
                "evaluation_manifest_sha256",
                "evaluation_cache_frames_sha256",
                "evaluation_cache_rows_sha256",
                "evaluation_cache_schema",
            )
        },
        "provenance": _load_provenance(evidence_root, metrics),
        "checkpoint_selection": {
            f"{kind}/seed{seed}/window{window}": {
                "checkpoint_kind": kind,
                "seed": seed,
                "window": window,
                "checkpoint_step": metrics[(kind, seed, window)].get("checkpoint_step"),
                "checkpoint_path": Path(str(metrics[(kind, seed, window)].get("checkpoint_path"))).name,
                "checkpoint_sha256": metrics[(kind, seed, window)].get("checkpoint_sha256"),
                "checkpoint_model_sha256": metrics[(kind, seed, window)].get("checkpoint_model_sha256"),
            }
            for kind in KINDS for seed in SEEDS for window in WINDOWS
        },
        "bootstrap_unit": "action_class",
        "bootstrap_count": bootstrap_count,
        "bootstrap_seed": bootstrap_seed,
        "inputs": {Path(value["_path"]).name: _hash_file(Path(value["_path"])) for value in metrics.values()},
        "outputs": {},
    }
    generated_names = (
        "g4l_main_table.csv",
        "g4l_action_differences.csv",
        "g4l_bootstrap_ci.csv",
        "g4l_sample_weighted_sensitivity.csv",
        "g4l_sample_weighted_bootstrap_ci.csv",
        "g4l_main_table.md",
        "g4l_window_difference.svg",
        "g4l_action_delta_distribution.svg",
    )
    for name in generated_names:
        path = output / name
        if not path.is_file():
            raise StatsError(f"generated output is missing: {name}")
        manifest["outputs"][name] = _hash_file(path)
    (output / "g4l_stats_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"main_rows": main_rows, "action_rows": action_rows, "ci_rows": ci_rows, "manifest": manifest}


def _self_test() -> None:
    short = np.ones((3, EXPECTED_ACTIONS), dtype=float)
    long = short + 0.001
    result = _bootstrap_fixed_seed(short, long, 2000, 7)
    assert abs(result["delta_mean"] - 0.001) < 1e-12
    assert result["delta_ci_low"] > 0.0009
    assert result["delta_ci_high"] < 0.0011
    assert result["bootstrap_mass_nonpositive"] == 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-count", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--bootstrap-seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
        print("g4l_stats self-test passed")
        return
    if args.evidence_root is None or args.output is None:
        parser.error("--evidence-root and --output are required unless --self-test is used")
    if args.bootstrap_count < 1000:
        parser.error("--bootstrap-count must be at least 1000")
    result = run(args.evidence_root, args.output, args.bootstrap_count, args.bootstrap_seed)
    print(json.dumps({"status": "ok", "main_rows": len(result["main_rows"]), "action_rows": len(result["action_rows"]), "ci_rows": len(result["ci_rows"]), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
