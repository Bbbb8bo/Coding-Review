"""Replay the matched artificial-workload timing comparison with the standard library."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "results" / "fixture_timing"
FILES = {
    "cpu.json": "ce83549dcfc646ab4906c58e53557297040dc2a0dc77a413e6ede41b15ccc2ee",
    "gpu.json": "d9eb9e505ba2ea0ddb6c4851115db5e4df18b197c23b798d47905297dbb362d5",
    "environment.json": "95a41b32ea9636273731d14a5a0f3a986c6c0b590323cf7764efabeebea4196a",
    "benchmark.json": "7505428d3274be19e24d9c8b0fbc2766769d6bf598bc1b28f0ac844477b0fe50"
}
SIZES = {"MovingMNIST": 17, "KTH": 55}
FAMILIES = ("convlstm", "simvp_lite_v1")
SEEDS = (2024, 2025, 2026)
INPUTS = ("short", "long", "shuffle1", "shuffle2", "shuffle3", "shuffle4", "shuffle5", "reverse", "fill")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    raw = (ROOT / (name + ".json")).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == FILES[name + ".json"], name + " digest")
    return json.loads(raw)


def positive(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, "invalid timing")
    return x


def paired(cpu, gpu):
    """Validate against the expected batches before summing either device."""
    require(cpu["kind"] == "synthetic_fixture" and cpu["threads"] == 4, "CPU run")
    actual_cpu = cpu["calls"]
    actual_gpu = gpu["calls"]
    require(len(actual_cpu) == 560 and len(actual_gpu) == 540, "call counts")
    i = j = clips = 0
    wall = {"cpu": [[], []], "gpu": [[], []]}
    shuffle = []
    for ds, n in SIZES.items():
        for start in range(0, n, 8):
            size = min(8, n - start)
            for ref in ("copy", "flow"):
                row = actual_cpu[i]
                require((row["ds"], row["start"], row["count"], row["condition"])
                        == (ds, start, size, ref), "CPU control")
                i += 1
            for family in FAMILIES:
                for seed in SEEDS:
                    key = f"{ds}_{family}_{seed}"
                    for cond in INPUTS:
                        a, b = actual_cpu[i], actual_gpu[j]
                        left = a["ds"], a["start"], a["count"], a["name"], a["condition"]
                        right = b["ds"], b["pos"], b["size"], b["key"], b["condition"]
                        require(left == right == (ds, start, size, key, cond), "unpaired call")
                        require(b["tag"] == key + ("-2" if cond == "short" else "-10"), "window")
                        for k, phase in enumerate(("forward", "metrics")):
                            wall["cpu"][k].append(positive(a[phase + "_s"]))
                            wall["gpu"][k].append(positive(b[phase]["wall"]))
                        if cond.startswith("shuffle"):
                            shuffle.append(b["forward"]["wall"])
                        clips += size
                        i += 1
                        j += 1
    cf, cm = map(math.fsum, wall["cpu"])
    gf, gm = map(math.fsum, wall["gpu"])
    return dict(calls=j, predictions=clips, cpu_forward_s=cf, cpu_metrics_s=cm,
                gpu_forward_s=gf, gpu_metrics_s=gm, gpu_shuffle_in_forward_s=math.fsum(shuffle),
                forward_ratio=cf/gf, metrics_ratio=cm/gm, combined_ratio=(cf+cm)/(gf+gm))


def latency(rows):
    """One median per checkpoint followed by a median over six checkpoints."""
    expected = {(f"{ds}_{family}_{seed}-{win}", b)
                for ds in SIZES for family in FAMILIES for seed in SEEDS
                for win in (2, 10) for b in (1, 8)}
    require(len(rows) == len(expected) and {(q["tag"], q["batch"]) for q in rows} == expected,
            "benchmark keys")
    summary = {}
    for row in rows:
        require(len(row["warm"]) == 2 and len(row["measured"]) == 7, "repeat counts")
        family = row["tag"].split("_", 1)[1].rsplit("_", 1)[0]
        win = int(row["tag"].rsplit("-", 1)[1])
        name = f"{family}/T{win}/B{row['batch']}"
        sec = median(positive(t["wall"]) for t in row["measured"])
        summary.setdefault(name, []).append(sec)
    return {k: 1000 * median(v) for k, v in sorted(summary.items())}


if __name__ == "__main__":
    print(json.dumps(dict(scope="synthetic_fixture_only", gpu=read("environment")["gpu"],
                          matched=paired(read("cpu"), read("gpu")),
                          median_batch_ms=latency(read("benchmark"))), indent=2))
