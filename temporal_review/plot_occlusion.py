"""Explicit self-contained SVG export for the fixed SYN-03 occlusion pair."""

from __future__ import annotations

import argparse
import base64
import struct
import sys
import zlib
from pathlib import Path
from typing import Sequence

from .occlusion import OcclusionError, generate_fixed_group

SELECTED_TIMES = (-9, -2, -1, 0, 1, 2, 10)
HISTORY_SELECTED = tuple(t for t in SELECTED_TIMES if t <= 0)
FUTURE_SELECTED = tuple(t for t in SELECTED_TIMES if t > 0)

_IMAGE_SIZE = 64
_CELL = 128
_GAP = 18
_LEFT = 180
_TOP = 180
_RIGHT = 28
_BOTTOM = 78
_ROW_GAP = 46
_WIDTH = _LEFT + len(SELECTED_TIMES) * _CELL + (len(SELECTED_TIMES) - 1) * _GAP + _RIGHT
_HEIGHT = _TOP + 2 * _CELL + _ROW_GAP + _BOTTOM


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return (
        struct.pack(">I", len(payload))
        + body
        + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    )


def _frame_png(frame: Sequence[float]) -> bytes:
    if len(frame) != _IMAGE_SIZE * _IMAGE_SIZE:
        raise OcclusionError("frame", "must contain 64x64 values")
    raw = bytearray()
    for row in range(_IMAGE_SIZE):
        raw.append(0)
        offset = row * _IMAGE_SIZE
        for column in range(_IMAGE_SIZE):
            value = float(frame[offset + column])
            if value < 0.0:
                value = 0.0
            elif value > 1.0:
                value = 1.0
            raw.append(int(round(value * 255.0)))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", _IMAGE_SIZE, _IMAGE_SIZE, 8, 0, 0, 0, 0),
        )
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + _png_chunk(b"IEND", b"")
    )


def _time_label(time: int) -> str:
    return f"t={time:+d}" if time else "t=0"


def _cell_x(column: int) -> int:
    return _LEFT + column * (_CELL + _GAP)


def _row_y(row: int) -> int:
    return _TOP + row * (_CELL + _ROW_GAP)


def _text(x: int, y: int, content: str, *, size: int = 13, weight: str = "normal",
          anchor: str = "start", fill: str = "#17202a") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
        f'fill="{fill}">{content}</text>'
    )


def build_fixed_comparison_svg() -> str:
    """Return a self-contained SVG built from observed fixed SYN-03 pixels."""

    group = generate_fixed_group()
    if len(group.members) != 2:
        raise OcclusionError("pair", "fixed SYN-03 group must have two members")

    member_labels = (
        ("member 0", "rightward  x(t)=32+2t"),
        ("member 1", "leftward   x(t)=32-2t"),
    )
    row_colors = ("#eef4ff", "#fff4e8")

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" '
        f'height="{_HEIGHT}" viewBox="0 0 {_WIDTH} {_HEIGHT}" '
        'role="img" aria-labelledby="title desc">'
    )
    parts.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')
    parts.append(
        '<text id="title" x="26" y="34" '
        'font-family="DejaVu Sans, Arial, sans-serif" font-size="24" '
        'font-weight="bold" fill="#17202a">'
        "SYN-03 fixed occlusion comparison</text>"
    )
    parts.append(
        '<text id="desc" x="26" y="58" '
        'font-family="DejaVu Sans, Arial, sans-serif" font-size="13" fill="#394b59">'
        "Observed pixels from the fixed pair: x(t)=32 +/- 2t, y=32, "
        "object width 5, static occlusion columns 28..36 inclusive.</text>"
    )
    parts.append(
        _text(
            26,
            78,
            "The occluder is painted after each object. Rows are members; "
            "columns are selected time points.",
            size=12,
            fill="#4d5d6b",
        )
    )

    history_end = len(HISTORY_SELECTED)
    history_x0 = _cell_x(0)
    history_x1 = _cell_x(history_end - 1) + _CELL
    future_x0 = _cell_x(history_end)
    future_x1 = _cell_x(len(SELECTED_TIMES) - 1) + _CELL
    header_top = 94
    parts.append(
        f'<rect x="{history_x0}" y="{header_top}" '
        f'width="{history_x1 - history_x0}" height="28" rx="5" fill="#dbe9ff"/>'
    )
    parts.append(
        f'<rect x="{future_x0}" y="{header_top}" '
        f'width="{future_x1 - future_x0}" height="28" rx="5" fill="#ffe4c9"/>'
    )
    parts.append(
        _text(
            (history_x0 + history_x1) // 2,
            header_top + 20,
            "HISTORY  t=-9..0",
            size=13,
            weight="bold",
            anchor="middle",
            fill="#1f4d80",
        )
    )
    parts.append(
        _text(
            (future_x0 + future_x1) // 2,
            header_top + 20,
            "FUTURE  t=+1..+10",
            size=13,
            weight="bold",
            anchor="middle",
            fill="#8a4b12",
        )
    )
    separator_x = _cell_x(history_end) - _GAP // 2
    parts.append(
        f'<line x1="{separator_x}" y1="{header_top - 6}" '
        f'x2="{separator_x}" y2="{_HEIGHT - 36}" '
        'stroke="#b23c17" stroke-width="2" stroke-dasharray="5 4"/>'
    )
    parts.append(
        _text(
            separator_x + 7,
            header_top - 10,
            "history / future boundary",
            size=11,
            fill="#b23c17",
        )
    )

    for column, time in enumerate(SELECTED_TIMES):
        x = _cell_x(column)
        parts.append(
            _text(
                x + _CELL // 2,
                160,
                _time_label(time),
                size=13,
                anchor="middle",
                weight="bold",
                fill="#243746",
            )
        )

    for row_index, (sample, labels) in enumerate(zip(group.members, member_labels)):
        row_y = _row_y(row_index)
        parts.append(
            f'<rect x="14" y="{row_y - 4}" width="{_LEFT - 28}" '
            f'height="{_CELL + 8}" rx="8" fill="{row_colors[row_index]}" '
            'stroke="#d7e0e8"/>'
        )
        parts.append(
            _text(28, row_y + 55, labels[0], size=16, weight="bold")
        )
        parts.append(
            _text(28, row_y + 78, labels[1], size=12, fill="#394b59")
        )
        for column, time in enumerate(SELECTED_TIMES):
            finite_time = 9 + time
            frame = sample.frame(finite_time)
            encoded = base64.b64encode(_frame_png(frame)).decode("ascii")
            x = _cell_x(column)
            parts.append(
                f'<image x="{x}" y="{row_y}" width="{_CELL}" height="{_CELL}" '
                f'preserveAspectRatio="none" style="image-rendering:pixelated" '
                f'href="data:image/png;base64,{encoded}"/>'
            )
            parts.append(
                f'<rect x="{x}" y="{row_y}" width="{_CELL}" height="{_CELL}" '
                'fill="none" stroke="#566573" stroke-width="1.5"/>'
            )

    parts.append(
        _text(
            26,
            _HEIGHT - 22,
            "Frames 8 and 9 (t=-1, 0) are fully occluded; the two members are "
            "byte-identical there. Frame 10 (t=+1) remains occluded; "
            "t=+2 first shows visible separation.",
            size=12,
            fill="#4d5d6b",
        )
    )
    parts.append("</svg>")
    return "".join(parts)


def write_fixed_comparison_svg(output_path: str | Path) -> Path:
    """Write the fixed comparison SVG, refusing to overwrite an existing file."""

    path = Path(output_path)
    if path.exists():
        raise OcclusionError(
            "output",
            f"refusing to overwrite existing file {str(path)!r}",
        )
    svg = build_fixed_comparison_svg()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(svg)
    except FileExistsError:
        raise OcclusionError(
            "output",
            f"refusing to overwrite existing file {str(path)!r}",
        ) from None
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -B -m temporal_review.plot_occlusion",
        description="Export the fixed SYN-03 two-row observed-pixel comparison SVG.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="explicit SVG destination; the command never writes without this option",
    )
    args = parser.parse_args(argv)
    try:
        path = write_fixed_comparison_svg(args.output)
    except (OcclusionError, OSError) as error:
        print(f"plot_error: {error}", file=sys.stderr)
        return 2
    print(
        "plot_ok "
        f"output={path} members=2 columns={len(SELECTED_TIMES)} "
        "format=svg self_contained=true"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess tests
    sys.exit(main())
