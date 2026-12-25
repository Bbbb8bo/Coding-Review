#!/usr/bin/env python3
"""Render the G4L window-effect figure used by the paper from CSV outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render(main_table: Path, ci_table: Path, output: Path) -> None:
    main = _read(main_table)
    ci = _read(ci_table)
    ci = [row for row in ci if row["bootstrap_scope"] == "seed_and_action" and row["unit"] == "action_class"]
    if len(main) != 6 or len(ci) != 2:
        raise ValueError("expected six seed rows and two seed-aware action intervals")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharey=True)
    colors = {"endpoint": "#2166ac", "selection_best": "#1b9e77"}
    order = ("endpoint", "selection_best")
    for ax, kind in zip(axes, order):
        rows = [row for row in main if row["kind"] == kind]
        rows.sort(key=lambda row: int(row["seed"]))
        values = np.asarray([float(row["delta_mse"]) for row in rows])
        x = np.arange(3)
        ax.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--")
        ax.bar(x, values, width=0.58, color=colors[kind], alpha=0.85, label="seed-specific effect")
        interval = ci[0] if kind == ci[0]["kind"] else next(row for row in ci if row["kind"] == kind)
        mean = float(interval["delta_mean"])
        low = float(interval["delta_ci_low"])
        high = float(interval["delta_ci_high"])
        ax.errorbar([3.15], [mean], yerr=[[mean - low], [high - mean]], fmt="o", color="black", capsize=4, linewidth=1.3, label="mean + interval")
        ax.set_xticks([0, 1, 2, 3.15], ["2024", "2025", "2026", "mean"], fontsize=8)
        ax.set_title(kind, fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("10-frame MSE − 2-frame MSE", fontsize=9)
    fig.suptitle("UCF101 window effect under the frozen evaluation roster", fontsize=11)
    fig.text(0.5, 0.01, "Bars are three seed-specific effects. The dot and whisker are the mean with a 95% seed-and-action descriptive interval. The 3×101 cells are not independent training experiments.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="pdf", metadata={"Title": "UCF101 window effect", "Creator": "render_g4l_paper_figure.py"})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-table", type=Path, required=True)
    parser.add_argument("--ci-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.main_table, args.ci_table, args.output)
    print(f"rendered {args.output}")


if __name__ == "__main__":
    main()
