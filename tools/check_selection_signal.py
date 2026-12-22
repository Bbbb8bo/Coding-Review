"""Post hoc sensitivity of fixed selection signals. No fitting or new scoring."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from statistics import mean
import sys


def partitions(items):
    """All distinct strict-threshold actions. Each tuple is (score, test G / E2)."""
    scores = sorted({s for s, _ in items})
    if not scores or not all(math.isfinite(s) and math.isfinite(g) for s, g in items):
        raise ValueError("expected finite scores and gains")
    out = []
    for cut in [None] + scores:
        losses = [max(0., -g if cut is None or s > cut else g) for s, g in items]
        out.append(dict(cut=cut, errors=sum(v > 0 for v in losses), mean_pct=100*mean(losses)))
    return out


def omitted(units):
    """Remove the same person from both numerator and denominator. Keep fits fixed."""
    if len(units) != 4 or any(u["copy"] <= 0 for u in units):
        raise ValueError("need four people with positive copy risk")
    values = []
    for i in range(4):
        keep = units[:i] + units[i+1:]
        s = mean(u["S"] for u in keep)
        c = mean(u["copy"] for u in keep)
        values.append(dict(omit=i, pct=100*s/c, choice=10 if s > .05*c else 2))
    return values


def run(root):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_multiseed import replay
    f = root / "primary.csv"
    manifest = json.loads((root / "replay.json").read_bytes())
    if hashlib.sha256(f.read_bytes()).hexdigest() != manifest["tables"]["primary"]["sha256"]:
        raise ValueError("primary digest")
    with f.open(newline="", encoding="utf8") as src:
        test = list(csv.DictReader(src))
    select = replay()["rows"]
    index = {(r["group"], r["seed"]): r for r in select}
    names = {"ConvLSTM": "convlstm", "SimVP-Lite": "simvp_lite_v1"}
    keys = [(r["dataset"] + "/" + names[r["model"]], int(r["seed"])) for r in test]
    if len(index) != len(select) or len(test) != 12 or set(keys) != set(index) or len(index) != 12:
        raise ValueError("coverage")
    risks, ratios, kth = [], [], []
    for key, r in zip(keys, test):
        row = index[key]
        sel = row["summary"]["conditions"]["shuffle"]
        s, c = sel["S"], sel["copy"]
        if (list(map(int, row["steps"])) != [int(r["short_step"]), int(r["long_step"])] or
                abs(s-float(r["select_S"])) > 1e-12 or abs(c-float(r["select_C"])) > 1e-12):
            raise ValueError("different checkpoint or selection evidence")
        if r["model"] == "SimVP-Lite":
            g = float(r["G"])/float(r["E2"])
            ratios.append((s/c, g))
            risks.append((float(r["select_C"]), g))
        if r["dataset"] == "KTH":
            checks = omitted(sel["by_unit"])
            for i, q in enumerate(sel["omit_one"]):
                if abs(100*q["S"]/q["copy"]-checks[i]["pct"]) > 1e-9:
                    raise ValueError("unit aggregation")
            kth.append(dict(model=r["model"], seed=key[1], select_pct=100*s/c,
                            test_pct=100*float(r["S"])/c, omit=checks))
    return dict(scope="post hoc, fixed fits, observed units", kth=kth,
                copy_partitions=partitions(risks), shuffle_partitions=partitions(ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().replay), indent=2, allow_nan=False))
