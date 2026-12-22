"""Read the anonymous per-forecast CSV logs for held-out window selection."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .kth_profiles import ACTIONS, SUBJECTS


SETS = {"MovingMNIST": 10000, "KTH": 3568}
MODELS = ("convlstm", "simvp_lite_v1")
SEEDS = (2024, 2025, 2026)
CHANNELS = ["short", "long", *(f"shuffle{i}" for i in range(1, 6)), "reverse", "fill"]
CONTROLS = ["copy", "flow"]
VALUE_HEADER = ["row", "channel"] + [
    f"{metric}{step}" for step in range(1, 11) for metric in ("mse", "mae", "ssim")
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_matrix(directory, entry, name, columns, count):
    """Check transport and layout before accepting a table of floats."""
    require(entry["file"] == name and entry["rows"] == count, "file or row binding")
    path = Path(directory) / name
    require(path.is_file() and not path.is_symlink(), "regular file required")
    require(file_hash(path) == entry["sha256"], f"checksum mismatch for {name}")
    with gzip.open(path, "rb") as f:
        require(f.readline() == (",".join(columns) + "\n").encode("ascii"), "header")
        a = np.loadtxt(f, dtype="<f8", delimiter=",", comments=None, ndmin=2)
    require(a.shape == (count, len(columns)) and np.isfinite(a).all(), "numeric coverage")
    return a


def read_block(directory, entry, name, n, channels):
    """Verify all forecast coordinates and recover shape (n, conditions, 10, 3)."""
    a = read_matrix(directory, entry, name, VALUE_HEADER, n * channels)
    require(np.array_equal(a[:, 0], np.repeat(np.arange(n), channels)), "sample order")
    require(np.array_equal(a[:, 1], np.tile(np.arange(channels), n)), "condition order")
    x = np.ascontiguousarray(a[:, 2:]).reshape(n, channels, 10, 3)
    require(hashlib.sha256(x.tobytes()).hexdigest() == entry["binary64"], "binary64 mismatch")
    mse, mae, ssim = np.moveaxis(x, -1, 0)
    require((mse >= 0).all() and (mse <= 1).all() and (mae >= 0).all() and (mae <= 1).all()
            and (np.abs(ssim) <= 1 + 1e-10).all() and (mse <= mae + 1e-12).all()
            and (mae**2 <= mse + 1e-12).all(), "invalid frame errors")
    return x


def read_units(directory, entry, ds, n):
    cols = ["row", "unit", "action", "motion_long"]
    a = read_matrix(directory, entry, f"{ds}-units.csv.gz", cols, n)
    require(np.array_equal(a[:, 0], np.arange(n)), "unit row order")
    require(np.equal(a, np.floor(a)).all() and np.max(np.abs(a)) <= n, "unit labels")
    _, u, action, decision = a.astype(np.int64).T
    require(np.isin(decision, [0, 1]).all(), "motion decision")
    require(np.all(u[1:] >= u[:-1]), "unit order")
    if ds == "MovingMNIST":
        require(entry["units"] == n and np.array_equal(u, np.arange(n)) and (action == -1).all(),
                "video units")
    else:
        require(ds == "KTH" and entry["units"] == len(SUBJECTS), "subject count")
        expected = {(i, j) for i in range(len(SUBJECTS)) for j in range(len(ACTIONS))}
        require(set(zip(u, action)) == expected, "subject and action coverage")
    return u, action, decision.astype(bool)


def rule_index(rows):
    rules = {(r["dataset"], r["family"], r["seed"]): r for r in rows}
    keys = {(ds, family, seed) for ds in SETS for family in MODELS for seed in SEEDS}
    require(set(rules) == keys and len(rows) == len(keys), "selection rules")
    for (ds, family, seed), r in rules.items():
        require(type(seed) is int and type(r["select_C"]) is float and 0 < r["select_C"] <= 1
                and type(r["select_S"]) is float and -1 <= r["select_S"] <= 1, "selection scale")
        require(len(r["steps"]) == 2 and all(type(x) is int and 0 <= x <= 3000 and x % 150 == 0
                                            for x in r["steps"]), "selected steps")
        require(r["shuffle_window"] == (10 if r["select_S"] > .05 * r["select_C"] else 2),
                "selection window")
    return rules


def batches(directory, rules_path, manifest_sha):
    """Yield one model and seed at a time, using only logged errors and frozen decisions."""
    p = Path(directory)
    index = p / "manifest.json"
    require(file_hash(index) == manifest_sha, "unexpected input manifest")
    manifest = json.loads(index.read_bytes())
    require(manifest["schema"] == 1 and set(manifest["sets"]) == set(SETS)
            and manifest["channels"] == CHANNELS and manifest["controls"] == CONTROLS,
            "manifest scope")
    rules = rule_index(json.loads(Path(rules_path).read_bytes())["rules"])
    for ds, n in SETS.items():
        item = manifest["sets"][ds]
        units, action, motion = read_units(p, item["units"], ds, n)
        blocks = item["blocks"]
        expected = {f"{family}_{seed}" for family in MODELS for seed in SEEDS} | {"controls"}
        require(set(blocks) == expected, "model and seed coverage")
        base = read_block(p, blocks["controls"], f"{ds}-controls.csv.gz", n, len(CONTROLS))
        for family in MODELS:
            for seed in SEEDS:
                key = f"{family}_{seed}"
                x = read_block(p, blocks[key], f"{ds}-{key}.csv.gz", n, len(CHANNELS))
                yield rules[ds, family, seed], units, action, motion, base, x
