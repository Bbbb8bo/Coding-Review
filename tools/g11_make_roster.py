#!/usr/bin/env python3
"""Create an independent UCF101 selection/assessment roster.

The script reads only archive inventory metadata and the previously frozen
train/select and assessment identities. It never opens the RAR or decodes a
video. Groups 3 and 4 are used by default because the prior G8/G9 rosters use
groups 1--2 for assessment and groups 8--25 for train/select. The output is a
metadata-only roster for a later decoder-bound cache step.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from collections import defaultdict
from pathlib import Path

ARCHIVE_SHA256 = "ca281b51ceea2f8b76625c3271fbfd4539e95ef76da62e523305c7f0bc01e4de"

def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json_rows(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["rows"] if isinstance(payload, dict) else payload

def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

def choose(inventory: Path, old_train_select: Path, old_assess: Path,
           selection_group: int, assessment_group: int):
    old = read_json_rows(old_train_select) + read_jsonl(old_assess)
    old_names = {row["name"] for row in old}
    old_groups = defaultdict(set)
    for row in old:
        old_groups[row["action"]].add(int(row["group"]))
    candidates = defaultdict(dict)
    with inventory.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["directory"] != "False" or row["representative"] != "True":
                continue
            action, group = row["action"], int(row["group"])
            if row["name"] in old_names or group in old_groups[action]:
                continue
            candidates[action, group][row["name"]] = row
    actions = sorted({row["action"] for row in candidates.values() for row in row.values()})
    if len(actions) != 101:
        raise ValueError(f"action coverage {len(actions)}")
    rows = []
    selected_groups = {}
    for action in actions:
        available = sorted(group for (candidate_action, group), options in candidates.items()
                           if candidate_action == action and len(options) == 1)
        preferred = [group for group in (selection_group, assessment_group)
                     if group in available and group not in selected_groups.get(action, ())]
        groups = preferred + [group for group in available if group not in preferred]
        if len(groups) < 2:
            raise ValueError(f"{action} has fewer than two independent groups")
        selected_groups[action] = (groups[0], groups[1])
        for role, group in (("selection", groups[0]), ("assessment", groups[1])):
            options = candidates.get((action, group), {})
            if len(options) != 1:
                raise ValueError(f"{action} group {group} options {len(options)}")
            row = next(iter(options.values()))
            member = {"offset": int(row["offset"]), "header_size": int(row["header_size"]),
                      "packed": int(row["packed"]), "unpacked": int(row["unpacked"]),
                      "method": int(row["method"]), "crc": row["stored_crc32"].lower()}
            rows.append({"sample_id": row["name"], "name": row["name"], "dataset": "UCF101",
                         "action": action, "unit": action, "group": group, "role": role,
                         "position": 0, "member": member, "avi_sha256": None,
                         "archive_action": row["action"]})
    rows.sort(key=lambda row: (row["role"], row["action"], row["name"]))
    for position, row in enumerate(rows):
        row["position"] = position if row["role"] == "selection" else position - 101
    selection = [row for row in rows if row["role"] == "selection"]
    assessment = [row for row in rows if row["role"] == "assessment"]
    if {row["name"] for row in selection} & {row["name"] for row in assessment}:
        raise ValueError("selection assessment overlap")
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--old-train-select", type=Path, required=True)
    parser.add_argument("--old-assess", type=Path, required=True)
    parser.add_argument("--selection-group", type=int, default=3)
    parser.add_argument("--assessment-group", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = choose(args.inventory, args.old_train_select, args.old_assess,
                  args.selection_group, args.assessment_group)
    payload = {"schema": "g11_ucf101_independent_roster_v1", "dataset": "UCF101",
               "archive_sha256": ARCHIVE_SHA256,
               "selection_group": args.selection_group, "assessment_group": args.assessment_group,
               "group_policy": "first two unused groups per action, preferred 3 then 4",
               "train_cohort_reused": True, "rows": rows,
               "source_files": {"inventory": file_digest(args.inventory),
                                "old_train_select": file_digest(args.old_train_select),
                                "old_assess": file_digest(args.old_assess)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps({"status": "ok", "selection": 101, "assessment": 101,
                      "train_cohort_reused": True, "selection_group": args.selection_group,
                      "assessment_group": args.assessment_group}, sort_keys=True))

if __name__ == "__main__":
    main()
