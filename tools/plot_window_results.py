"""Render the four held-out window comparisons from primary.csv.

Run python -I -B tools/plot_window_results.py primary.csv output_stem
with matplotlib installed. This script reads only aggregate numbers.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator


DATASETS = ("KTH", "MovingMNIST")
MODELS = ("SimVP-Lite", "ConvLSTM")
SEEDS = (2024, 2025, 2026)
INK = "#182F44"
SUB = "#465F73"
SHUFFLE = "#B94E1D"
GAIN = "#007377"


def read_table(path):
    """Require one row per combination and check signs and denominators."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    rows = {(r["dataset"], r["model"], int(r["seed"])): r for r in raw}
    keys = {(ds, m, i) for ds in DATASETS for m in MODELS for i in SEEDS}
    if set(rows) != keys or len(raw) != len(keys):
        raise ValueError("expected 12 unique dataset/model/seed rows")
    for k, r in rows.items():
        e2, e10, ep = (float(r[n]) for n in ("E2", "E10", "Ep"))
        if not (1e-12 < e2 <= 1 and 0 <= e10 <= 1 and 0 <= ep <= 1):
            raise ValueError(f"invalid MSE for {k}")
        window = int(r["window"])
        if window != (10 if float(r["select_S"]) > 0.05 * float(r["select_C"]) else 2):
            raise ValueError(f"selection mismatch for {k}")
        excess = (e10 if window == 10 else e2) - min(e2, e10)
        for name, value in [("S", ep - e10), ("G", e2 - e10),
                            ("D", ep - e2), ("global_excess", excess)]:
            col = name + "_pct_E2"
            if not math.isclose(float(r[col]), 100 * value / e2, abs_tol=1e-10, rel_tol=0):
                raise ValueError(f"{col} mismatch for {k}")
            lo, hi = float(r[col + "_lo"]), float(r[col + "_hi"])
            if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
                raise ValueError(f"bad interval for {k}")
    return rows


def draw(rows):
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "paired-window-plot"})
    fig = plt.figure(figsize=(8.2, 5.75), facecolor="white")
    fig.text(.025, .95, "Shuffle sensitivity and the gain from longer history",
             fontsize=14, color=INK, weight="bold")
    legend = [
        Line2D([], [], color=c, marker=m, lw=1.2, ms=5, label=n)
        for n, c, m in (("Shuffle sensitivity  S", SHUFFLE, "o"),
                        ("Retraining gain  G", GAIN, "D"))
    ]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.013, .9),
               ncol=2, frameon=False, labelcolor=INK, columnspacing=2)
    fig.text(.965, .9, "95% paired bootstrap intervals", ha="right", va="center", color=SUB)
    for panel, ds in enumerate(DATASETS):
        bottom = .55 - .38 * panel
        ax = fig.add_axes((.265, bottom, .49, .275))
        ax.set_ylim(5.55, -.55)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}%".replace("-", "−")))
        ax.tick_params(axis="x", length=0, labelsize=8.3, colors=SUB, pad=4)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9E3E9", lw=.62)
        ax.axvline(0, color="#859BAD", lw=1.05)
        ax.axhline(2.5, color="#CCD9E1", lw=.7, xmin=-.49, xmax=1.46, clip_on=False)
        trans = ax.get_yaxis_transform()

        def label(x, y, s, ha="left", size=8.5, weight="normal", color=INK):
            ax.text(x, y, s, ha=ha, va="center", transform=trans, color=color,
                    fontsize=size, weight=weight, clip_on=False)

        caption = "A   KTH" if ds == "KTH" else "B   Moving MNIST"
        label(-.49, -1.02, caption, weight="bold", size=10)
        label(-.032, -1.02, "Seed", ha="right", size=8, color=SUB, weight="bold")
        label(1.155, -1.02, "Choice", ha="center", size=8, color=SUB, weight="bold")
        label(1.435, -1.02, "Excess", ha="right", size=8, color=SUB, weight="bold")
        label(.49, -1.02, "Effect relative to short-window MSE", ha="center", size=8.2, color=SUB)
        for i, model in enumerate(MODELS):
            label(-.49, i * 3 + 1, model, weight="bold")
            for pos, seed in enumerate(SEEDS):
                r = rows[ds, model, seed]
                y = i * 3 + pos
                label(-.032, y, str(seed), ha="right", color=SUB)
                label(1.155, y, r["window"] + " frames", ha="center")
                value = float(r["global_excess_pct_E2"])
                label(1.435, y, f"{value:.2f}%", ha="right", weight="bold" if value > 0 else "normal",
                      color=INK if value > 0 else SUB)
                for key, off, c, marker in (("S", -.15, SHUFFLE, "o"), ("G", .15, GAIN, "D")):
                    col = key + "_pct_E2"
                    lo, v, hi = (float(r[col + a]) for a in ("_lo", "", "_hi"))
                    ax.plot([lo, hi], [y+off]*2, color=c, lw=1.4, marker="|", ms=4)
                    ax.plot(v, y+off, marker=marker, color=c, ms=4.35, mew=0)
        ax.margins(x=.065)
    fig.text(.025, .086, "Positive G favors ten input frames. Choice was fixed on selection data before test scoring.",
             fontsize=8.4, color=INK)
    fig.text(.025, .055, "Excess compares that choice with the better fixed window, in % of short-window MSE.",
             fontsize=8.4, color=INK)
    fig.text(.025, .024, "Intervals resample 9 people for KTH or 10,000 videos for Moving MNIST. Axis scales differ.",
             fontsize=8.4, color=SUB)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("stem", type=Path)
    args = ap.parse_args()
    fig = draw(read_table(args.table))
    args.stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.stem.with_suffix(".png"), dpi=200)
    fig.savefig(args.stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(args.stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
