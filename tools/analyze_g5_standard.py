"""Summarize the G5 standard-model training matrix without claiming test transfer.

The input summary is generated from each run.json and contains train/select
checkpoint MSEs only.  This script deliberately labels all outputs as
select-only and treats the three training seeds as the resampling units.
"""

from __future__ import annotations

import argparse
import csv
import html
import random
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty percentile input")
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def bootstrap_mean(values: list[float], draws: int = 20_000) -> tuple[float, float]:
    rng = random.Random(20261228)
    means = []
    for _ in range(draws):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    return percentile(means, 0.025), percentile(means, 0.975)


def svg_escape(value: str) -> str:
    return html.escape(value, quote=True)


def write_bar_svg(path: Path, pairs: list[dict[str, object]]) -> None:
    width, height = 980, 520
    left, right, top, bottom = 90, 40, 55, 95
    values = [float(row["best_delta"]) for row in pairs]
    max_abs = max(max(abs(value) for value in values), 1e-9)
    plot_w, plot_h = width - left - right, height - top - bottom
    bar_w = plot_w / max(len(pairs), 1) * 0.62
    baseline = top + plot_h / 2
    scale = (plot_h / 2 - 25) / max_abs
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;fill:#202020} .axis{stroke:#555;stroke-width:1} .grid{stroke:#ddd;stroke-width:1} .pos{fill:#c94c4c} .neg{fill:#3976b8}</style>',
        f'<text x="{left}" y="25" font-size="18">G5 select-only long minus short MSE at each seed</text>',
        f'<line class="axis" x1="{left}" y1="{baseline:.1f}" x2="{width-right}" y2="{baseline:.1f}"/>',
        f'<line class="grid" x1="{left}" y1="{top+12}" x2="{width-right}" y2="{top+12}"/>',
        f'<line class="grid" x1="{left}" y1="{height-bottom-12}" x2="{width-right}" y2="{height-bottom-12}"/>',
        f'<text x="8" y="{top+18}" font-size="12">long worse</text>',
        f'<text x="8" y="{height-bottom-8}" font-size="12">long better</text>',
    ]
    for index, row in enumerate(pairs):
        value = float(row["best_delta"])
        x = left + (index + 0.5) * plot_w / len(pairs) - bar_w / 2
        y = baseline - value * scale if value >= 0 else baseline
        h = abs(value) * scale
        cls = "pos" if value >= 0 else "neg"
        label = f'{row["dataset"][:3]}-{row["seed"]}'
        lines.append(f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{max(h, 1):.1f}"/>')
        lines.append(f'<text x="{x+bar_w/2:.1f}" y="{height-bottom+20}" font-size="11" text-anchor="middle">{svg_escape(label)}</text>')
        lines.append(f'<text x="{x+bar_w/2:.1f}" y="{y-5 if value >= 0 else y+h+14:.1f}" font-size="10" text-anchor="middle">{value:.4g}</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def write_curve_svg(path: Path, rows: list[dict[str, str]]) -> None:
    width, height = 980, 560
    left, right, top, bottom = 80, 35, 55, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    grouped: dict[tuple[str, int], list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        grouped[(row["dataset"], int(row["window"]))].append((int(row["step"]), float(row["mse"])))
    means: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for key, values in grouped.items():
        by_step: dict[int, list[float]] = defaultdict(list)
        for step, mse in values:
            by_step[step].append(mse)
        means[key] = [(step, sum(vals) / len(vals)) for step, vals in sorted(by_step.items())]
    max_step = max(step for vals in means.values() for step, _ in vals)
    max_mse = max(mse for vals in means.values() for _, mse in vals)
    colors = {("KTH", 2): "#3976b8", ("KTH", 10): "#c94c4c", ("MovingMNIST", 2): "#4c9b61", ("MovingMNIST", 10): "#9a62ad"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;fill:#202020} .axis{stroke:#555;stroke-width:1} .grid{stroke:#ddd;stroke-width:1}</style>',
        f'<text x="{left}" y="25" font-size="18">G5 mean select MSE over training seeds (select-only)</text>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>',
        f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>',
    ]
    for tick in range(0, 4):
        y = height - bottom - tick * plot_h / 3
        val = tick * max_mse / 3
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        lines.append(f'<text x="{left-8}" y="{y+4:.1f}" font-size="11" text-anchor="end">{val:.3g}</text>')
    for key, values in sorted(means.items()):
        points = []
        for step, mse in values:
            x = left + step / max_step * plot_w
            y = height - bottom - mse / max_mse * plot_h
            points.append(f"{x:.1f},{y:.1f}")
        color = colors[key]
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
    legend_x, legend_y = left + 15, top + 15
    for idx, key in enumerate(sorted(means)):
        x = legend_x + (idx % 2) * 210
        y = legend_y + (idx // 2) * 22
        color = colors[key]
        lines.append(f'<line x1="{x}" y1="{y}" x2="{x+18}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<text x="{x+24}" y="{y+4}" font-size="11">{svg_escape(key[0])} w={key[1]}</text>')
    lines.append(f'<text x="{width/2}" y="{height-20}" font-size="12" text-anchor="middle">update</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze(summary_path: Path, curve_path: Path, output_dir: Path) -> None:
    summary = read_csv(summary_path)
    curve = read_csv(curve_path)
    by_key = {(row["dataset"], int(row["seed"]), int(row["window"])): row for row in summary}
    pairs: list[dict[str, object]] = []
    for dataset in sorted({row["dataset"] for row in summary}):
        for seed in sorted({int(row["seed"]) for row in summary if row["dataset"] == dataset}):
            short = by_key[(dataset, seed, 2)]
            long = by_key[(dataset, seed, 10)]
            pairs.append({
                "dataset": dataset,
                "seed": seed,
                "short_best_mse": float(short["best_mse"]),
                "long_best_mse": float(long["best_mse"]),
                "best_delta": float(long["best_mse"]) - float(short["best_mse"]),
                "short_final_mse": float(short["final_mse"]),
                "long_final_mse": float(long["final_mse"]),
                "final_delta": float(long["final_mse"]) - float(short["final_mse"]),
                "short_best_step": int(short["best_step"]),
                "long_best_step": int(long["best_step"]),
                "short_parameters": int(short["parameters"]),
                "long_parameters": int(long["parameters"]),
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = output_dir / "g5_standard_pair_differences.csv"
    fields = list(pairs[0].keys())
    with pair_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)
    lines = [
        "# G5 standard-model training matrix: select-only analysis",
        "",
        "This report is generated from the twelve completed training runs. It uses the frozen train/select split and checkpoint MSE recorded by each run. No independent assess or test data were read, so the report does not establish transfer or deployment performance.",
        "",
        "## Design caveat",
        "",
        "The 2-frame and 10-frame adapters do not have equal parameter counts. This is reported explicitly and the differences are conditional on the frozen SimVPv2 adapter, 3,000-update budget, and three training seeds.",
        "",
        "## Paired differences",
        "",
        "Positive delta means the long-window model has higher MSE and is worse. Negative delta means the long-window model has lower MSE and is better.",
        "",
        "|dataset|seed|best delta|final delta|short best step|long best step|short params|long params|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in pairs:
        lines.append(f"|{row['dataset']}|{row['seed']}|{row['best_delta']:.8f}|{row['final_delta']:.8f}|{row['short_best_step']}|{row['long_best_step']}|{row['short_parameters']}|{row['long_parameters']}|")
    for dataset in sorted({str(row["dataset"]) for row in pairs}):
        subset = [row for row in pairs if row["dataset"] == dataset]
        best = [float(row["best_delta"]) for row in subset]
        final = [float(row["final_delta"]) for row in subset]
        best_ci = bootstrap_mean(best)
        final_ci = bootstrap_mean(final)
        lines.extend([
            "",
            f"## {dataset}",
            "",
            f"The best-checkpoint long-minus-short delta is positive for {sum(v > 0 for v in best)}/{len(best)} seeds. The mean is {sum(best)/len(best):.8f}, with a seed-resampling percentile interval [{best_ci[0]:.8f}, {best_ci[1]:.8f}].",
            f"The endpoint delta is positive for {sum(v > 0 for v in final)}/{len(final)} seeds. The mean is {sum(final)/len(final):.8f}, with a seed-resampling percentile interval [{final_ci[0]:.8f}, {final_ci[1]:.8f}].",
            "These intervals describe variation across the three training seeds only. They are not confidence intervals over videos or over unseen datasets.",
        ])
    report_path = output_dir / "g5_standard_select_only_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_bar_svg(output_dir / "g5_standard_pair_difference.svg", pairs)
    write_curve_svg(output_dir / "g5_standard_select_curve.svg", curve)
    print(report_path)
    print(pair_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--curve", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.summary, args.curve, args.output)


if __name__ == "__main__":
    main()
