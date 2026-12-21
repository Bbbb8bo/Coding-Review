"""Reproduce the main-budget clean and intervention summaries from numeric logs."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from temporal_review.probe_statistics import probe_summary
from replay_public_select import COPY, LOGS, SIZES, chain_data, decode_errors, load_tables, require

BASE = ROOT / "results/public_probe_2024"
COLUMNS = (["short_case", "long_case", "clip", "unit", "condition", "changed"]
           + [f"mse{i}" for i in range(1, 11)] + [f"mae{i}" for i in range(1, 11)])
PAIR_ORDER = [(ds, f) for ds in ("MovingMNIST", "KTH") for f in ("convlstm", "simvp_lite_v1")]
CONDITIONS = ["short", "long", "shuffle1", "shuffle2", "shuffle3", "shuffle4", "shuffle5",
              "reverse", "fill"]


def get_table(folder):
    meta = json.loads((folder / "manifest.json").read_bytes())
    require(meta["scope"] == "select" and meta["seed"] == 2024 and meta["budget"] == 3000, "scope")
    require(meta["conditions"] == CONDITIONS, "condition labels")
    require(hashlib.sha256((LOGS / "errors.csv.gz").read_bytes()).hexdigest() ==
            meta["selection_errors_sha256"], "copy source")
    data = (folder / "probe.csv.gz").read_bytes()
    require(hashlib.sha256(data).hexdigest() == meta["sha256"], "probe file")
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as handle:
        require(handle.readline().decode("ascii").strip().split(",") == COLUMNS, "columns")
        table = np.loadtxt(handle, delimiter=",", dtype=np.float64)
    require(table.shape == (30996, 26) and np.isfinite(table).all(), "shape")
    return table, meta


def checked_pair(values, short, long, units, baseline):
    n = len(units)
    require(values.shape == (n * 9, 26), "row count")
    x = values.reshape(n, 9, 26)
    require((x[:, :, 0] == short).all() and (x[:, :, 1] == long).all(), "pair id")
    require((x[:, :, 2] == np.arange(n)[:, None]).all(), "clip")
    require((x[:, :, 3] == units[:, None]).all(), "unit")
    require((x[:, :, 4] == np.arange(9)[None, :]).all(), "condition")
    counts = x[:, :, 5]
    require((counts[:, :2] == 0).all() and (counts == np.floor(counts)).all()
            and counts.min() >= 0 and counts.max() <= 8*64*64, "changed pixels")
    mse, mae = x[:, :, 6:16], x[:, :, 16:26]
    require(np.max(np.abs(mse[:, :2] - baseline)) < 2e-6, "clean checkpoint mismatch")
    return mse, mae, counts[:, 2:]


def check_binding(meta, clean_return, steps):
    require(meta["source_return"] == clean_return, "source return")
    require(meta["steps"] == steps, "selected steps")


def replay(folder=BASE):
    table, meta = get_table(folder)
    cases, train, ready, errors = load_tables(LOGS)
    clean, labels = decode_errors(cases, errors)
    idx = {(v["dataset"], v["family"], v["window"]): v["case"] for v in cases}
    copy_ids = {v: k for k, v in COPY.items()}
    seen, result = {}, {}
    offset = 0
    for ds, family in PAIR_ORDER:
        n, size = SIZES[ds]
        keys = [idx[ds, family, w] for w in (2, 10)]
        chosen = []
        for k in keys:
            chain, _, _ = chain_data(k, train, ready, clean, labels[ds])
            best = min(chain, key=lambda row: (row["mse"], row["step"]))
            chosen.append(best["step"])
        baseline = np.stack([clean[k, step] for k, step in zip(keys, chosen, strict=True)], axis=1)
        units = np.asarray(labels[ds], dtype=np.int64)
        mse, mae, counts = checked_pair(table[offset:offset + n*9], *keys, units, baseline)
        require(np.array_equal(seen.setdefault(ds, counts), counts), "cross-model perturbations")
        info = probe_summary(mse, mae, clean[copy_ids[ds], 0], units)
        require(info["units"] == size, "unit count")
        info["steps"] = chosen
        info["unchanged"] = (counts == 0).sum(axis=0).tolist()
        result[ds + "/" + family] = info
        offset += n*9
    require(offset == len(table), "trailing data")
    source = json.loads((LOGS / "manifest.json").read_bytes())
    check_binding(meta, source["return_sha256"], {k: v["steps"] for k, v in result.items()})
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
