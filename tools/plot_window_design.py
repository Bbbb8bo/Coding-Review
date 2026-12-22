"""Draw the evaluation design and intervention comparison from aggregate rows.

Run with Python -I -B, the path to primary.csv, and an output directory.
All frame indices in the design are illustrative history positions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_window_results import DATASETS, MODELS, SEEDS, INK, GAIN, SHUFFLE, SUB, plt, mpl, read_table
from matplotlib.patches import FancyBboxPatch, Rectangle
import argparse
import math


def overview():
    fig = plt.figure(figsize=(9, 5.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 900), ylim=(540, 0))
    ax.set_axis_off()

    def text(x, y, value, size=10, color=INK, bold=False, anchor="left"):
        ax.text(x, y, value, fontsize=size, fontweight="bold" if bold else "normal",
                va="center", ha=anchor, color=color)

    def box(x, y, width, height, color):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=7",
                                    facecolor=color, edgecolor="none", zorder=-2))

    def arrow(x, y, end):
        ax.annotate("", (end, y), (x, y), arrowprops=dict(arrowstyle="-|>", lw=1, color=SUB))

    pale = "#EAF2F7"
    box(12, 10, 397, 110, pale)
    box(444, 10, 444, 110, "#FDF0E7")
    text(29, 33, "1    Fit each context separately", 12, INK, True)
    text(29, 60, "Same model family, training seed and targets")
    text(29, 82, "Up to 3,000 updates per fit. Select each")
    text(29, 102, "checkpoint on the selection split.")
    arrow(411, 65, 443)
    text(461, 33, "2    Freeze the window rule before testing", 12, SHUFFLE, True)
    text(461, 60, r"Choose ten frames if $S_{\rm select} > 0.05\,C_{\rm select}$.")
    text(461, 82, "Otherwise choose two. C is the selection MSE")
    text(461, 102, "of copying the last frame.")
    text(15, 148, "3    Score the same future ten frames at every held-out origin", 12, INK, True)
    text(15, 179, "Condition", 9.5, SUB, True)
    text(286, 179, "Input order", 9.5, SUB, True, "center")
    text(499, 179, "Predictor", 9.5, SUB, True, "center")
    text(603, 179, "MSE", 9.5, SUB, True, "center")
    box(646, 166, 242, 193, "#E8F5F3")
    text(662, 188, "Within-test contrasts", 10.5, GAIN, True)
    for i, (label, seq, model, score) in enumerate([
        ("Short", [9, 10], r"$f_2$", r"$E_2$"),
        ("Long", list(range(1, 11)), r"$f_{10}$", r"$E_{10}$"),
        ("Shuffled", [4, 2, 7, 6, 3, 8, 1, 5, 9, 10], r"$f_{10}$", r"$E_p$"),
    ]):
        y = 211 + 47*i
        text(15, y, label, 10.5, INK, True)
        for j, value in enumerate(seq, start=10-len(seq)):
            x = 150 + 30*j
            color = GAIN if value >= 9 else (SHUFFLE if i == 2 else INK)
            fill = "#D4EFEB" if value >= 9 else ("#FFE5D4" if i == 2 else pale)
            ax.add_patch(Rectangle((x-13, y-15), 26, 30, facecolor=fill, edgecolor=color, lw=.7))
            text(x, y, str(value), 9.5, color, True, "center")
        arrow(439, y, 468)
        text(499, y, model, 13, INK, False, "center")
        arrow(531, y, 565)
        text(603, y, score, 13, INK, False, "center")
    for i, (lab, form) in enumerate([("Shuffle sensitivity", r"$S = E_p - E_{10}$"),
                                      ("Retraining gain", r"$G = E_2 - E_{10}$"),
                                      ("Difference", r"$D = S - G = E_p - E_2$")]):
        text(662, 216+49*i, lab, 9, SUB)
        text(662, 236+49*i, form, 11, INK)
    text(15, 346, "Keep the last two frames. Reuse the long predictor for all five shuffles.", 9.5)
    text(15, 367, "Average the five losses per window. Indices illustrate one permutation.", 9.5, SUB)
    box(12, 389, 876, 138, pale)
    text(29, 414, "4    Evaluate the frozen choices on clean predictions", 12, INK, True)
    text(29, 441, "Compare fixed short, fixed long, selection-based and motion-based choices on the same targets.")
    text(29, 467, r"Excess MSE $= E_{\rm policy} - \min(E_2, E_{10})$. Compare the two fixed risks after aggregation.")
    text(29, 493, "Use equal weights per video for Moving MNIST and per person for KTH. Resample paired units")
    text(29, 513, "2,000 times for each training seed and reselect the better fixed risk within each draw.")
    return fig


def ablation(rows):
    fig = plt.figure(figsize=(8.5, 4.66), facecolor="white")
    fig.text(.025, .932, "Does the direction of the discrepancy depend on the intervention?",
             weight="bold", fontsize=12.5, color=INK)
    fig.text(.025, .875, "Difference D as a percentage of short-window MSE. Positive values indicate overestimation.",
             fontsize=9.2, color=SUB)
    columns = (("D", "Shuffle"), ("reverse_D", "Reverse"), ("fill_D", "Fill"))
    for i, dataset in enumerate(DATASETS):
        left = .024 + .5*i
        ax = fig.add_axes((left, .149, .465, .661), xlim=(0, 5.18), ylim=(6.35, -1.3))
        ax.set_axis_off()
        ax.text(0, -1, "KTH" if i == 0 else "Moving MNIST", color=INK, fontsize=11,
                weight="bold", va="center")
        for j, label in enumerate(("Seed", *(item[1] for item in columns))):
            ax.text(1.535 + 1.035*j, -.26, label, ha="center", va="center",
                    fontsize=8.7, weight="bold", color=SUB)
        for j, family in enumerate(MODELS):
            ax.text(0, 1.49+3.12*j, "SimVP-\nLite" if j == 0 else "ConvLSTM",
                    color=INK, fontsize=8.35, weight="bold", va="center")
            for k, seed in enumerate(SEEDS):
                y = k + 3.12*j
                ax.text(1.535, y+.48, str(seed), va="center", ha="center", fontsize=8.6, color=SUB)
                r = rows[dataset, family, seed]
                for l, (col, _) in enumerate(columns):
                    x = 2.07 + 1.035*l
                    v, lo, hi = [float(r[col + "_pct_E2" + tail]) for tail in ("", "_lo", "_hi")]
                    if not all(math.isfinite(a) for a in (v, lo, hi)) or hi < lo:
                        raise ValueError(col)
                    positive, negative = lo > 0, hi < 0
                    ink = SHUFFLE if positive else GAIN if negative else SUB
                    bg = "#FDE9DA" if positive else "#DBF2ED" if negative else "#EDF0F3"
                    ax.add_patch(Rectangle((x, y), 1.015, .955, facecolor=bg, edgecolor="none"))
                    ax.text(x+.5075, y+.478, f"{v:+.2f}".replace("-", "−"), color=ink, va="center",
                            fontsize=9.1, ha="center", weight="bold")
    for x, color, label in [(.024, SHUFFLE, "Interval above zero"),
                            (.334, GAIN, "Interval below zero"), (.639, SUB, "Interval includes zero")]:
        fig.text(x, .103, label, fontsize=9, color=color, weight="bold")
    fig.text(.024, .045, "Cells show point estimates. Color follows the 95% paired interval. All interventions keep frames 9 and 10.",
             fontsize=8.4, color=SUB)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    rows = read_table(args.table)
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "svg.hashsalt": "window-design"})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in (("method-overview", overview()), ("intervention-check", ablation(rows))):
        fig.savefig(args.out / (name + ".png"), dpi=200)
        fig.savefig(args.out / (name + ".svg"), metadata={"Date": None})
        fig.savefig(args.out / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
