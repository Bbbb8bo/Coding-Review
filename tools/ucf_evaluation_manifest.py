"""Build the frozen UCF101 evaluation manifest from audited identity records.

This tool reads only the already exported archive inventory, roster and
eligibility records. It does not open the RAR and does not decode any video.
The output contains eligible evaluation representatives only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


EXPECTED_EVALUATION_COUNT = 694
EXPECTED_ACTION_COUNT = 101
EXPECTED_ARCHIVE_BYTES = 6_932_971_618
EXPECTED_ARCHIVE_SHA256 = "ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55"
EXPECTED_ROSTER_SHA256 = "522efc848bba7139922482706ee340b46a0398f7f28389deee6f7facdeb61d34"
EXPECTED_COVERAGE_SHA256 = "556bcff57273c62a64d629b3bf6bc3c878b1810b5c44900ee1ca652d61724a71"
EXPECTED_IDENTITY_SHA256 = "5dfa488924b497cb8fa94b8c78d9a2e1718c217940d07f599d458ac20d96082c"
EXPECTED_PROTOCOL_SHA256 = "784c6a3b5349c6bece7a1773c3d69161dc5a0b2cb369c8ed3b2b9474969d0c61"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def need(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def _inventory(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["representative"] == "True":
            need(row["name"] not in result, "duplicate representative")
            result[row["name"]] = row
    return result


def _identity(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        records.extend(json.loads(line) for line in
                      path.read_text(encoding="utf-8").splitlines())
    return records


def build(*, inventory_path: Path, identity_paths: list[Path], candidate_path: Path,
          coverage_path: Path, independent_path: Path,
          protocol_sha256: str = EXPECTED_PROTOCOL_SHA256) -> dict[str, Any]:
    need(digest(candidate_path) == EXPECTED_ROSTER_SHA256, "roster digest")
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    independent = json.loads(independent_path.read_text(encoding="utf-8"))
    need(independent["coverage_sha256"] == EXPECTED_COVERAGE_SHA256, "coverage digest")
    need(coverage["identity_sha256"] == EXPECTED_IDENTITY_SHA256, "identity digest")
    need(independent["status"] == "eligible", "eligibility status")
    need(protocol_sha256 == EXPECTED_PROTOCOL_SHA256, "protocol digest")

    inventory = _inventory(inventory_path)
    records = [row for row in _identity(identity_paths)
               if row.get("role") == "evaluation" and row.get("eligible") is True]
    need(len(records) == EXPECTED_EVALUATION_COUNT, "evaluation count")
    actions = sorted({row["name"].split("/")[1] for row in records})
    need(len(actions) == EXPECTED_ACTION_COUNT, "action count")

    rows: list[dict[str, Any]] = []
    for source in records:
        name = source["name"]
        item = inventory.get(name)
        need(item is not None, "representative inventory")
        need(item["action"] == source["name"].split("/")[1] and
             item["role"] == "evaluation" and item["representative"] == "True",
             "inventory binding")
        need(item["stored_crc32"].lower() == source["crc"].lower(), "CRC binding")
        action = name.split("/")[1]
        rows.append({
            "sample_id": name,
            "name": name,
            "dataset": "UCF101",
            "action": action,
            "group": int(item["group"]),
            "role": "evaluation",
            "unit": action,
            "position": -1,
            "member": {
                "offset": int(item["offset"]),
                "header_size": int(item["header_size"]),
                "packed": int(item["packed"]),
                "unpacked": int(item["unpacked"]),
                "method": int(item["method"]),
                "crc": item["stored_crc32"].lower(),
            },
            "fps": source["fps"],
            "lo": int(source["lo"]),
            "avi_sha256": source["avi_sha"],
            "clip_sha256_uint8": source["clip_sha"],
            "history_sha256_uint8": source["hist_sha"],
            "tail_sha256_uint8": source["tail_sha"],
            "future_sha256_uint8": source["future_sha"],
        })
    rows.sort(key=lambda row: (row["action"], row["group"], row["name"]))
    seen: set[str] = set()
    for position, row in enumerate(rows):
        need(row["name"] not in seen, "evaluation duplicate")
        seen.add(row["name"])
        row["position"] = position

    counts = {action: 0 for action in actions}
    for row in rows:
        counts[row["action"]] += 1
    need(all(value >= 3 for value in counts.values()), "evaluation action coverage")

    return {
        "schema": "ucf101_evaluation_manifest_v1",
        "dataset": "UCF101",
        "protocol_sha256": protocol_sha256,
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "archive_bytes": EXPECTED_ARCHIVE_BYTES,
        "roster_sha256": EXPECTED_ROSTER_SHA256,
        "coverage_sha256": EXPECTED_COVERAGE_SHA256,
        "identity_sha256": EXPECTED_IDENTITY_SHA256,
        "identity_segment_sha256": coverage["segments"],
        "eligibility_sha256": digest(independent_path),
        "actions": actions,
        "counts": {"evaluation": len(rows)},
        "action_counts": counts,
        "source": {
            "inventory_sha256": digest(inventory_path),
            "identity_file_sha256": [digest(path) for path in identity_paths],
            "candidate_roster_sha256": digest(candidate_path),
            "coverage_file_sha256": digest(coverage_path),
            "independent_file_sha256": digest(independent_path),
            "eligible_records": len(rows),
            "screened_evaluation_records": independent["summary"]["evaluation"]["screened"],
            "excluded_evaluation_records": independent["summary"]["evaluation"]["excluded"],
        },
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--identity", type=Path, action="append", required=True)
    parser.add_argument("--candidate-roster", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--independent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = build(inventory_path=args.inventory, identity_paths=args.identity,
                    candidate_path=args.candidate_roster,
                    coverage_path=args.coverage,
                    independent_path=args.independent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"status": "ok", "schema": payload["schema"],
                      "rows": len(payload["rows"]),
                      "manifest_sha256": digest(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
