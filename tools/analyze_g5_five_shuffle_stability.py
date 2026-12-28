"""Audit the five pre-recorded shuffle slots for the 2024 probe release.

This is a fixed-record audit.  It does not draw new permutations and therefore
must not be presented as a fresh-permutation stability experiment.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_multiseed as multiseed
from replay_public_probe import get_table

PAIRS = (("MovingMNIST", "convlstm"), ("MovingMNIST", "simvp_lite_v1"),
         ("KTH", "convlstm"), ("KTH", "simvp_lite_v1"))


def rows_for_pair(dataset, family, seed, runs, tables):
    run = runs[f"{dataset}/{family}"]
    short_case, long_case = run["ids"]
    short_step, long_step = run["ref"]
    short_mse = tables[(short_case, short_step)][0][:, 0, :]
    long_mse = tables[(long_case, long_step)][0][:, :8, :]
    mse = np.concatenate((short_mse[:, None, :], long_mse), axis=1)
    units = np.asarray(run["unit"], dtype=np.int64)
    copy = np.asarray(run["baseline"], dtype=np.float64)
    clip_mse = mse.mean(axis=2)
    copy_clip = copy.mean(axis=1)
    unit_count = len(np.unique(units))
    unit_mse = np.stack([clip_mse[units == unit].mean(axis=0) for unit in range(unit_count)])
    unit_copy = np.asarray([copy_clip[units == unit].mean() for unit in range(unit_count)])
    threshold = float(0.05 * unit_copy.mean())
    output = []
    for slot in range(1, 6):
        s_value = float((unit_mse[:, slot + 1] - unit_mse[:, 1]).mean())
        output.append({"dataset": dataset, "family": family, "seed": seed,
                       "short_step": short_step, "long_step": long_step,
                       "shuffle_slot": slot, "S": s_value,
                       "copy_MSE": float(unit_copy.mean()),
                       "threshold_5pct": threshold,
                       "S_over_copy": s_value / float(unit_copy.mean()),
                       "choice": 10 if s_value > threshold else 2})
    return output


def analyze(root: Path) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for seed in (2024, 2025, 2026):
        if seed == 2024:
            _, _, _, _, runs = multiseed.prior.selection()
            table, _ = get_table(root / "results" / "public_probe_2024")
            tables = {}
            offset = 0
            for dataset, family in PAIRS:
                n = multiseed.SIZES[dataset][0]
                run = runs[f"{dataset}/{family}"]
                for case, step in zip(run["ids"], run["ref"], strict=True):
                    block = table[offset:offset+n*9].reshape(n, 9, 26)[:, :, 6:16]
                    tables[run["ids"][0], run["ref"][0]] = (block[:, :1, :], None)
                    tables[run["ids"][1], run["ref"][1]] = (block[:, 1:, :], None)
                offset += n * 9
        else:
            tables, runs = multiseed.load_seed(root / "results" / "public_probe_multiseed", seed, False)
        for dataset, family in PAIRS:
            output.extend(rows_for_pair(dataset, family, seed, runs, tables))
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = analyze(args.repo)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
