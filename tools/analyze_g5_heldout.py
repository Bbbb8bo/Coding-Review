"""Create code-generated tables and SVGs from G5 held-out evidence."""

from __future__ import annotations

import argparse
import csv
import html
from pathlib import Path


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def write_regret_svg(path: Path, rows: list[dict[str, str]]) -> None:
    policies = ["shuffle", "clean_150", "direct_clean"]
    datasets = ["KTH", "MovingMNIST"]
    means = {(r["dataset"], r["policy"]): float(r["mean_seed_regret"])
             for r in rows if r["policy"] in policies}
    width, height = 940, 520
    left, right, top, bottom = 90, 30, 55, 90
    plot_w, plot_h = width - left - right, height - top - bottom
    max_value = max(means.values()) if means else 1.0
    scale = plot_h / max_value
    group_w = plot_w / len(datasets)
    bar_w = group_w / (len(policies) + 1)
    colors = {"shuffle": "#c94c4c", "clean_150": "#3976b8", "direct_clean": "#4c9b61"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,sans-serif;fill:#202020} .axis{stroke:#555;stroke-width:1} .grid{stroke:#ddd;stroke-width:1}</style>',
        f'<text x="{left}" y="25" font-size="18">G5 policy regret on assess (seed means)</text>',
        f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>',
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>',
    ]
    for i in range(4):
        y = height - bottom - i * plot_h / 3
        value = i * max_value / 3
        lines.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>')
        lines.append(f'<text x="{left-8}" y="{y+4:.1f}" font-size="11" text-anchor="end">{value:.3g}</text>')
    for d_index, dataset in enumerate(datasets):
        gx = left + d_index * group_w
        lines.append(f'<text x="{gx+group_w/2:.1f}" y="{height-bottom+25}" font-size="12" text-anchor="middle">{esc(dataset)}</text>')
        for p_index, policy in enumerate(policies):
            value = means[(dataset, policy)]
            x = gx + (p_index + 0.6) * bar_w
            h = value * scale
            y = height - bottom - h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*.75:.1f}" height="{max(h,1):.1f}" fill="{colors[policy]}"/>')
            lines.append(f'<text x="{x+bar_w*.375:.1f}" y="{y-5:.1f}" font-size="9" text-anchor="middle">{value:.3g}</text>')
    for index, policy in enumerate(policies):
        x = left + index * 130
        y = height - 20
        lines.append(f'<rect x="{x}" y="{y-10}" width="12" height="12" fill="{colors[policy]}"/>')
        lines.append(f'<text x="{x+18}" y="{y}" font-size="11">{esc(policy)}</text>')
    lines.append('</svg>')
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze(policy_path: Path, bootstrap_path: Path, output: Path) -> None:
    policy = read(policy_path)
    bootstrap = read(bootstrap_path)
    output.mkdir(parents=True, exist_ok=True)
    summary = output / "g5_standard_heldout_main_table.csv"
    fields = ["dataset", "seed", "policy", "mean_chosen_mse", "mean_oracle_mse", "mean_regret", "unit_bootstrap_lo", "unit_bootstrap_hi", "chosen_long_rate", "chosen_step"]
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in policy:
            if row["policy"] != "oracle":
                writer.writerow({field: row[field] for field in fields})
    report = [
        "# G5 standard held-out evaluation",
        "",
        "This report is generated from the frozen F2-B assess cache. It evaluates three policies after their train/select decisions were frozen. The author test split was not opened.",
        "",
        "Positive regret means the selected checkpoint/window is worse than the policy-specific per-sample oracle. Bootstrap intervals resample KTH persons or MovingMNIST roster units. The separate seed interval is over three training seeds only.",
        "",
        "## Main table",
        "",
        "|dataset|seed|policy|chosen MSE|oracle MSE|regret|unit 95% interval|long rate|step|",
        "|---|---:|---|---:|---:|---:|---|---:|---:|",
    ]
    for row in policy:
        if row["policy"] == "oracle":
            continue
        report.append(f"|{row['dataset']}|{row['seed']}|{row['policy']}|{float(row['mean_chosen_mse']):.8f}|{float(row['mean_oracle_mse']):.8f}|{float(row['mean_regret']):.8f}|[{float(row['unit_bootstrap_lo']):.8f}, {float(row['unit_bootstrap_hi']):.8f}]|{float(row['chosen_long_rate']):.3f}|{row['chosen_step']}|")
    report += ["", "## Seed-level summary", "", "|dataset|policy|mean seed regret|seed interval|", "|---|---|---:|---|"]
    for row in bootstrap:
        if row["policy"] == "oracle":
            continue
        report.append(f"|{row['dataset']}|{row['policy']}|{float(row['mean_seed_regret']):.8f}|[{float(row['seed_bootstrap_lo']):.8f}, {float(row['seed_bootstrap_hi']):.8f}]|")
    report += [
        "",
        "## Interpretation boundary",
        "",
        "On KTH, the shuffle policy selected the long window for all three seeds while the direct clean policy selected the short window for all three. The shuffle policy therefore incurred positive assess regret in every seed. On MovingMNIST, the direct clean and shuffle policies selected the long window for all three seeds and incurred positive assess regret, while the 150-update screen had much smaller regret. These are conditional results for the SimVPv2 adapter, unequal 2-frame/10-frame parameter counts, 3,000-update training budget and the two frozen benchmarks. They do not establish performance on the author test set or on other forecasters.",
        "",
        "The 150-update screen and the best-checkpoint policies use different checkpoint families. Their oracles are therefore computed within the corresponding family, rather than compared to an unavailable common optimum.",
    ]
    (output / "g5_standard_heldout_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_regret_svg(output / "g5_standard_heldout_regret.svg", bootstrap)
    print(output / "g5_standard_heldout_report.md")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bootstrap", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.policy, args.bootstrap, args.output)


if __name__ == "__main__":
    main()
