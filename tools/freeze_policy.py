"""Derive the fixed decision inputs from public training and selection logs only."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import replay_multiseed as replay
from temporal_review.policy_evaluation import Rule


def freeze():
    """No evaluation targets or evaluation scores enter this function."""
    report = replay.replay()
    meta = replay.manifest(replay.DATA, "context")
    rules = []
    for r in report["rows"]:
        ds, family = r["group"].split("/")
        result = r["summary"]["conditions"]["shuffle"]
        rule = Rule(ds, family, r["seed"], tuple(r["steps"]), meta["thresholds"][ds],
                    result["S"], result["copy"])
        entry = rule.record()
        if r["role"] != "best" or r["cap"] != 3000 or entry["shuffle_window"] != r["summary"]["window"]:
            raise ValueError("selection binding")
        rules.append(entry)
    expected = [(d, f, s) for s in replay.SEEDS for d, f in replay.prior.PAIR_ORDER]
    if [(x["dataset"], x["family"], x["seed"]) for x in rules] != expected:
        raise ValueError("incomplete rule table")
    return dict(scope="training and selection only", cap=3000, role="best", rules=rules,
                clean=meta["clean"], seed_2024=meta["anchor"][0],
                inputs={k: v for k, v in replay.PINS.items() if not k.startswith("secondary_")})


if __name__ == "__main__":
    print(json.dumps(freeze(), sort_keys=True, allow_nan=False, indent=2))
