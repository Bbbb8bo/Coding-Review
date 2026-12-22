"""Match exported per-frame scores to an independently pinned inference plan.

A receipt binds one model condition and one sample to all 30 binary64 values.
This detects misalignment or changes during export. It does not establish that
a model produced the scores or that the plan itself was independently frozen.
"""

import hashlib
import json
import re

import numpy as np


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _token(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _columns(plan, sizes):
    suffixes = ["short", "long", *(f"shuffle{i}" for i in range(1, 6)), "reverse", "fill"]
    _require(plan["channels"] == suffixes, "wrong condition order")
    _require(set(plan["groups"]) == set(sizes) == {"MovingMNIST", "KTH"}, "datasets")
    expected = {}
    keys = set()
    for ds in ("MovingMNIST", "KTH"):
        n = sizes[ds]
        _require(type(n) is int and n > 0 and n % 8 == 0, "size must be a positive multiple of eight")
        ids = plan["groups"][ds]["ids"]
        _require(ids == [f"{ds[0]}{i:05d}" for i in range(n)], "wrong sample order")
        expected[ds] = {}
        for family in ("convlstm", "simvp_lite_v1"):
            for seed in (2024, 2025, 2026):
                pair = f"{ds}_{family}_{seed}"
                for suffix in suffixes:
                    window = 2 if suffix == "short" else 10
                    name = f"{pair}-{window}"
                    keys.add(name)
                    entry = plan["weights"][name]
                    spec = entry["spec"]
                    _require(
                        (spec["dataset"], spec["family"], spec["seed"], spec["window"])
                        == (ds, family, seed, window)
                        and type(spec["seed"]) is int and type(spec["window"]) is int
                        and _token(entry["checkpoint"]),
                        f"invalid binding for {name}",
                    )
                    expected[ds][f"{pair}-{suffix}"] = entry["checkpoint"]
    _require(set(plan["weights"]) == keys, "weight coverage")
    return expected


def _check_scores(values, n, column):
    _require(
        isinstance(values, np.ndarray) and values.dtype == np.dtype("<f8")
        and values.shape == (n, 10, 3) and np.isfinite(values).all(),
        f"invalid metric array for {column}",
    )
    mse, mae, ssim = np.moveaxis(values, -1, 0)
    # For errors in [0, 1], Jensen's inequality and e**2 <= e give both bounds.
    _require(
        (mse >= 0).all() and (mae >= 0).all() and (mse <= 1).all() and (mae <= 1).all()
        and (np.abs(ssim) <= 1 + 1e-10).all()
        and (mae**2 <= mse + 1e-12).all() and (mse <= mae + 1e-12).all(),
        f"inconsistent MSE, MAE or SSIM for {column}",
    )


def verify_forecasts(plan_bytes, expected_sha256, sizes, columns, lines):
    """Check saved predictions in the order of the original eight-sample batches.

    Supply exact schedule bytes including the final newline, an external SHA-256,
    independent dataset sizes, a mapping of column names to float64 arrays, and
    an iterator of binary JSONL lines. Use allow_pickle=False when loading arrays.
    Returns the total number of matched forecasts, without computing any effects.
    """
    _require(isinstance(plan_bytes, bytes) and _token(expected_sha256)
             and hashlib.sha256(plan_bytes).hexdigest() == expected_sha256, "schedule digest")
    plan = json.loads(plan_bytes)
    expected = _columns(plan, sizes)
    keys = set().union(*expected.values())
    _require(len(columns) == len(keys) and set(columns) == keys, "metric coverage")
    stream = iter(lines)
    count = 0
    for ds, group in expected.items():
        ids = plan["groups"][ds]["ids"]
        arrays = {key: columns[key] for key in group}
        for key, values in arrays.items():
            _check_scores(values, len(ids), key)
        for offset in range(0, len(ids), 8):
            for key, checkpoint in group.items():
                for row in range(offset, offset + 8):
                    sample = ids[row]
                    header = json.dumps([expected_sha256, key, sample, checkpoint], separators=(",", ":"))
                    payload = header.encode("ascii") + b"\n" + arrays[key][row].tobytes()
                    token = hashlib.sha256(payload).hexdigest()
                    reference = json.dumps([key, sample, token], separators=(",", ":")).encode("ascii")
                    _require(next(stream, None) == reference + b"\n", f"receipt mismatch at {key} {sample}")
                    count += 1
        del arrays
    sentinel = object()
    _require(next(stream, sentinel) is sentinel, "unexpected trailing records")
    return count
