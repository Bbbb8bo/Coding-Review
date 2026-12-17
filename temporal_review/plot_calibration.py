"""Labeled self-contained SVG for the E1 pair lower-bound calibration."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

_WIDTH = 1180
_HEIGHT = 820
_BAR_X = 300
_BAR_WIDTH = 620
_VALUE_X = 944
_ROW_HEIGHT = 48
_PANEL_HEIGHT = 280


def _format(value: float) -> str:
    if value == 0.0:
        return "0"
    return f"{value:.6f}" if abs(value) >= 1e-3 else f"{value:.3e}"


def _escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: int = 13,
    fill: str = "#17202a",
    weight: str = "normal",
    anchor: str = "start",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" '
        'font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="{fill}">{_escape(content)}</text>'
    )


def _selected_rows(
    summary_records: Sequence[Mapping[str, Any]],
    mechanism: str,
) -> list[Mapping[str, Any]]:
    return [
        record
        for record in summary_records
        if record.get("suite") == "fixed"
        and record.get("mechanism") == mechanism
        and record.get("record_type") == "pair_lower_bound"
    ]


def _failure_for(
    failure_records: Sequence[Mapping[str, Any]],
    mechanism: str,
) -> Mapping[str, Any]:
    case = f"future_read_A_B_{mechanism.lower().replace('-', '')}"
    for record in failure_records:
        if record.get("case") == case:
            return record
    raise ValueError(f"missing failure example {case!r}")


def _panel(
    *,
    mechanism: str,
    rows: Sequence[Mapping[str, Any]],
    failure: Mapping[str, Any],
    top: float,
) -> list[str]:
    parts: list[str] = []
    panel_bottom = top + _PANEL_HEIGHT
    parts.append(
        f'<rect x="24" y="{top - 16}" width="1132" height="{panel_bottom - top + 6}" '
        'rx="12" fill="#f7fafc" stroke="#d8e2eb"/>'
    )
    parts.append(
        _text(
            44,
            top + 10,
            f"{mechanism} fixed pair — correct controls and violation",
            size=18,
            weight="bold",
        )
    )
    methods = {row["method"]: row for row in rows}
    ordered = [
        ("last_frame_copy", "last-frame copy"),
        ("zero_output", "all-zero output"),
        ("posthoc_midpoint", "post-hoc midpoint"),
    ]
    lower_bound = float(next(iter(rows))["lower_bound"])
    max_value = max(
        [lower_bound]
        + [float(row["avg_error"]) for row in rows]
    )
    scale = max_value if max_value > 0.0 else 1.0

    def position(value: float) -> float:
        return _BAR_X + _BAR_WIDTH * value / scale

    bar_top = top + 38
    lower_x = position(lower_bound)
    parts.append(
        f'<line x1="{_BAR_X}" y1="{bar_top - 12}" x2="{_BAR_X}" '
        f'y2="{bar_top + 4 * _ROW_HEIGHT + 2}" stroke="#6b7280" stroke-width="1"/>'
    )
    parts.append(
        f'<line x1="{lower_x:.1f}" y1="{bar_top - 12}" x2="{lower_x:.1f}" '
        f'y2="{bar_top + 4 * _ROW_HEIGHT + 2}" stroke="#c2410c" '
        'stroke-width="2" stroke-dasharray="6 4"/>'
    )
    parts.append(
        _text(
            1136,
            top + 10,
            f"lower bound = {_format(lower_bound)}",
            size=11,
            fill="#c2410c",
            anchor="end",
        )
    )
    parts.append(
        _text(
            _VALUE_X,
            bar_top - 16,
            "avg error / decision",
            size=10,
            fill="#4d5d6b",
        )
    )
    parts.append(
        f'<line x1="{_VALUE_X - 14:.1f}" y1="{bar_top - 10:.1f}" '
        f'x2="{_VALUE_X - 14:.1f}" y2="{bar_top + 4 * _ROW_HEIGHT + 8:.1f}" '
        'stroke="#d8e2eb" stroke-width="1"/>'
    )
    parts.append(
        _text(
            _BAR_X,
            bar_top + 4 * _ROW_HEIGHT + 26,
            "MSE; horizontal scale is per mechanism",
            size=11,
            fill="#4d5d6b",
        )
    )

    for index, (method, label) in enumerate(ordered):
        record = methods.get(method)
        if record is None:
            continue
        row_top = bar_top + index * _ROW_HEIGHT
        average = float(record["avg_error"])
        residual = float(record["residual"])
        bar_end = position(average)
        decision = record["decision"]
        color = "#2f855a" if decision == "pass" else "#c53030"
        parts.append(
            _text(
                44,
                row_top + 23,
                label,
                size=14,
                weight="bold",
            )
        )
        parts.append(
            _text(
                44,
                row_top + 41,
                f"avg error {_format(average)}; residual {_format(residual)}",
                size=11,
                fill="#4d5d6b",
            )
        )
        parts.append(
            f'<rect x="{_BAR_X}" y="{row_top + 10}" width="{_BAR_WIDTH}" '
            f'height="18" rx="4" fill="#e5edf4"/>'
        )
        if average > 0.0:
            parts.append(
                f'<rect x="{_BAR_X}" y="{row_top + 10}" '
                f'width="{max(bar_end - _BAR_X, 0.0):.1f}" height="18" '
                f'rx="4" fill="{color}"/>'
            )
        parts.append(
            _text(
                _VALUE_X,
                row_top + 24,
                f"{_format(average)}  {decision.upper()}",
                size=12,
                fill="#17202a",
                weight="bold",
            )
        )
        if method == "posthoc_midpoint":
            parts.append(
                _text(
                    _VALUE_X,
                    row_top + 42,
                    "midpoint reaches bound",
                    size=10,
                    fill="#1f5f46",
                )
            )

    violation_top = bar_top + 3 * _ROW_HEIGHT
    parts.append(
        _text(
            44,
            violation_top + 23,
            "future read A/B (violation)",
            size=14,
            weight="bold",
            fill="#9b2c2c",
        )
    )
    parts.append(
        _text(
            44,
            violation_top + 41,
            f"apparent avg error {_format(float(failure['apparent_avg_error']))}; "
            f"outputs differ by {_format(float(failure['max_abs_output_diff']))}",
            size=11,
            fill="#9b2c2c",
        )
    )
    parts.append(
        f'<rect x="{_BAR_X}" y="{violation_top + 10}" width="{_BAR_WIDTH}" '
        'height="18" rx="4" fill="#fde8e8" stroke="#c53030"/>'
    )
    parts.append(
        _text(
            _BAR_X + 12,
            violation_top + 24,
            "apparent error 0 is below the lower bound; outputs differ; REJECTED",
            size=11,
            fill="#9b2c2c",
            weight="bold",
        )
    )
    return parts


def build_calibration_svg(
    summary_records: Sequence[Mapping[str, Any]],
    failure_records: Sequence[Mapping[str, Any]],
    metadata: Mapping[str, Any],
) -> str:
    """Build the labeled SVG from normal fixed summaries and failure records."""

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" '
        f'height="{_HEIGHT}" viewBox="0 0 {_WIDTH} {_HEIGHT}" role="img" '
        'aria-labelledby="title desc">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        '<text id="title" x="28" y="40" '
        'font-family="DejaVu Sans, Arial, sans-serif" font-size="25" '
        'font-weight="bold" fill="#17202a">E1 analytic lower-bound calibration</text>',
        '<text id="desc" x="28" y="66" '
        'font-family="DejaVu Sans, Arial, sans-serif" font-size="13" fill="#394b59">'
        "Equal-weight pair targets, common deterministic prediction Z, and the "
        "identity (MSE(Z,A)+MSE(Z,B))/2 = MSE(Z,M) + MSE(A,B)/4.</text>",
        _text(
            28,
            88,
            "Future MSE is computed in float64 over ten future frames and all "
            f"pixels. Identity tolerance: {float(metadata['identity_tolerance']):.1e}.",
            size=12,
            fill="#4d5d6b",
        ),
        _text(
            28,
            108,
            "Green bars are valid common predictions; the orange dashed line is "
            "the lower bound; the red strip is a rejected target-specific future "
            "read.  The right-hand column reports values and decisions.",
            size=12,
            fill="#4d5d6b",
        ),
    ]
    panel_top = 142
    for mechanism in ("SYN-02", "SYN-03"):
        rows = _selected_rows(summary_records, mechanism)
        if not rows:
            continue
        failure = _failure_for(failure_records, mechanism)
        parts.extend(
            _panel(
                mechanism=mechanism,
                rows=rows,
                failure=failure,
                top=panel_top,
            )
        )
        panel_top += _PANEL_HEIGHT + 48

    rejected = sorted(
        record["case"]
        for record in failure_records
        if record.get("decision") == "rejected"
        and not str(record.get("case", "")).startswith("future_read_A_B")
    )
    footer_y = _HEIGHT - 28
    parts.append(
        _text(
            28,
            footer_y,
            "Other rejected controls: " + ", ".join(rejected),
            size=12,
            fill="#4d5d6b",
        )
    )
    parts.append(
        _text(
            28,
            footer_y - 22,
            "Figure note: the post-hoc midpoint is computed from both future "
            "targets; it is a post-hoc mathematical reference only and is not a "
            "common-input prediction.  Analytic repaints use the given appearance "
            "and are not trained models.",
            size=11,
            fill="#4d5d6b",
        )
    )
    parts.append("</svg>")
    return "".join(parts)
