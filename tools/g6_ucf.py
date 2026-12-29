"""G6 UCF101 untouched-roster audit and decode entry point.

The audit is metadata-only. It reads the local archive inventory and prior name
lists, then freezes three non-representative clips from distinct groups per
action. The decode command is the only operation that opens video members.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, sys, time
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

UCF_RE = re.compile(r"UCF-101/([A-Za-z0-9]+)/v_[A-Za-z0-9]+_g([0-9]{2})_c([0-9]{2})\.avi")
ARCHIVE_SHA256 = "ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55"
ARCHIVE_BYTES = 6_932_971_618
SCHEMA = "g6_ucf101_untouched_clip_roster_v2"

def canon(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_exclusive(path, payload):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(payload)

def text_names(path):
    """Extract UCF member names from JSON/JSONL/CSV/text without decoding videos."""
    out = set()
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", "replace")
    for match in UCF_RE.finditer(text):
        out.add(match.group(0))
    return out

def load_inventory(path):
    rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    required = {"name", "directory", "offset", "header_size", "packed", "unpacked", "method", "stored_crc32", "action", "group", "role", "representative"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("inventory schema")
    seen = set()
    for row in rows:
        name = row["name"]
        if name in seen:
            raise ValueError("duplicate inventory name")
        seen.add(name)
        match = UCF_RE.fullmatch(name)
        if not match or row["directory"].lower() == "true":
            continue
        if match.group(1) != row["action"] or int(match.group(2)) != int(row["group"]):
            raise ValueError(f"inventory identity {name}")
        for key in ("offset", "header_size", "packed", "unpacked", "method", "group"):
            if int(row[key]) < 0:
                raise ValueError(f"inventory {key}")
    return rows

def rank(action, name):
    return hashlib.sha256(f"g6-ucf-v2/{action}/{name}".encode()).hexdigest()

def audit(args):
    archive = Path(args.archive).resolve(strict=True)
    if archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
        raise ValueError("archive digest or byte length")
    inventory = load_inventory(args.inventory)
    history = set()
    for item in args.history:
        history.update(text_names(item))
    candidates = defaultdict(list)
    representative_count = 0
    historical_count = 0
    known_bad = []
    for row in inventory:
        name = row["name"]
        if row["directory"].lower() == "true" or row["role"] != "evaluation" or int(row["group"]) > 7:
            continue
        if row["representative"].lower() == "true":
            representative_count += 1
            continue
        if name in history:
            historical_count += 1
            continue
        candidates[row["action"]].append(row)
    if len(candidates) != 101:
        raise ValueError(f"action count {len(candidates)}")
    selected = []
    available = {}
    for action in sorted(candidates):
        ordered = sorted(candidates[action], key=lambda row: (rank(action, row["name"]), row["name"]))
        available[action] = len(ordered)
        by_group = {}
        for row in ordered:
            by_group.setdefault(int(row["group"]), []).append(row)
        groups = sorted(by_group)
        if len(groups) < 3:
            raise ValueError(f"{action} has fewer than three untouched groups")
        chosen = []
        chosen_groups = set()
        for row in ordered:
            group = int(row["group"])
            if group in chosen_groups:
                continue
            chosen.append(row)
            chosen_groups.add(group)
            if len(chosen) == 3:
                break
        if len({int(row["group"]) for row in chosen}) != 3:
            raise ValueError(f"{action} group diversity")
        selected.extend(chosen)
    selected.sort(key=lambda row: (row["action"], rank(row["action"], row["name"]), row["name"]))
    rows = []
    for position, item in enumerate(selected):
        rows.append({
            "sample_id": item["name"], "name": item["name"], "dataset": "UCF101",
            "action": item["action"], "group": int(item["group"]), "role": "untouched_assess",
            "unit": item["action"], "position": position,
            "member": {k: (int(item[k]) if k != "crc" else item["stored_crc32"].lower())
                       for k in ("offset", "header_size", "packed", "unpacked", "method")}
        })
        rows[-1]["member"]["crc"] = item["stored_crc32"].lower()
    payload = {
        "schema": SCHEMA, "dataset": "UCF101", "archive_sha256": ARCHIVE_SHA256,
        "archive_bytes": ARCHIVE_BYTES, "history_name_set_sha256": hashlib.sha256(("\n".join(sorted(history)) + "\n").encode()).hexdigest(),
        "selection_rule": "exclude all historical member names and inventory representatives; hash-rank candidates per action; select three distinct groups",
        "rows": rows, "action_counts": {a: 3 for a in sorted(candidates)},
        "candidate_counts": available, "history_count": len(history),
        "excluded": {"historical": historical_count, "representative": representative_count, "known_bad": known_bad},
        "videos_opened": 0
    }
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw = canon(payload) + b"\n"
    write_exclusive(out / "roster.json", raw)
    write_exclusive(out / "roster.sha256", (hashlib.sha256(raw).hexdigest() + "  roster.json\n").encode())
    write_exclusive(out / "untouched-names.txt", ("\n".join(row["name"] for row in rows) + "\n").encode())
    audit_record = {
        "schema": "g6_ucf101_roster_audit_v1", "status": "ok", "archive_sha256": ARCHIVE_SHA256,
        "roster_sha256": hashlib.sha256(raw).hexdigest(), "row_count": len(rows), "actions": len(candidates),
        "history_count": len(history), "excluded": payload["excluded"], "videos_opened": 0,
        "candidate_rule": payload["selection_rule"]
    }
    write_exclusive(out / "audit.json", canon(audit_record) + b"\n")
    print(json.dumps(audit_record, sort_keys=True))

def decode(args):
    try:
        import numpy as np
        from temporal_review import ucf_engineering as engineering
    except Exception as exc:
        raise ValueError(f"decoder imports {exc}") from exc
    archive = Path(args.archive).resolve(strict=True)
    roster_path = Path(args.roster).resolve(strict=True)
    roster = json.loads(roster_path.read_bytes())
    if roster.get("schema") != SCHEMA or archive.stat().st_size != ARCHIVE_BYTES or digest(archive) != ARCHIVE_SHA256:
        raise ValueError("archive or roster binding")
    if len(roster.get("rows", [])) != 303:
        raise ValueError("roster row count")
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError("output exists")
    out.mkdir(parents=True); cache = out / "cache"; cache.mkdir()
    library = engineering.resolve_archive_library(Path(args.library) if args.library else None)
    ffmpeg = engineering.resolve_ffmpeg(Path(args.ffmpeg) if args.ffmpeg else None)
    begin = time.monotonic(); deadline = begin + float(args.limit_seconds)
    frames = []; rows = []; exclusions = []
    from temporal_review.ucf_engineering import Member, extract, process
    with archive.open("rb", buffering=0) as stream:
        for position, row in enumerate(roster["rows"]):
            if time.monotonic() >= deadline:
                raise ValueError("deadline")
            if row.get("position") != position:
                raise ValueError("position")
            member_data = row["member"]
            member = Member(row["name"], member_data["offset"], member_data["header_size"], member_data["packed"], member_data["unpacked"], member_data["crc"], member_data["method"])
            try:
                avi = extract(stream, member, frozenset({member}), archive.stat().st_size, library, deadline)
                try:
                    history, future, seal = process(avi, ffmpeg, deadline)
                finally:
                    del avi
            except ValueError as exc:
                message = str(exc)
                if message in {"AVI dimensions", "AVI frame rate", "AVI duration mismatch"}:
                    exclusions.append({"position": position, "name": row["name"], "action": row["action"], "group": row["group"], "reason": message, "denominator": True})
                    continue
                raise
            if seal["width"] != 320 or seal["height"] != 240 or (seal["rate"], seal["scale"]) not in {(25, 1), (30000, 1001)}:
                raise ValueError(f"unsupported video metadata {row['name']}")
            clip = np.concatenate((history, future), axis=0)
            if clip.shape != (20, 1, 64, 64) or clip.dtype != np.uint8:
                raise ValueError("decoded shape")
            frame = np.ascontiguousarray(clip, dtype=np.float32) / np.float32(255)
            record = dict(row)
            record.update({"fps": f"{seal['rate']}/{seal['scale']}", "lo": int(seal["lo"]), "frames": int(seal["frames"]), "avi_sha256": seal["avi_sha"], "clip_sha256_uint8": seal["clip_sha"], "history_sha256_uint8": seal["hist_sha"], "tail_sha256_uint8": seal["tail_sha"], "future_sha256_uint8": seal["future_sha"], "source_sha256": hashlib.sha256(frame.astype("<f4", copy=False).tobytes()).hexdigest(), "protected_tail_sha256": hashlib.sha256(frame[8:10].astype("<f4", copy=False).tobytes()).hexdigest(), "target_sha256": hashlib.sha256(frame[10:].astype("<f4", copy=False).tobytes()).hexdigest()})
            frames.append(frame); rows.append(record)
    if not frames:
        raise ValueError("no eligible videos after known exclusions")
    arr = np.stack(frames).astype(np.float32, copy=False)
    np.save(cache / "frames.npy", arr, allow_pickle=False)
    (cache / "rows.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8", newline="")
    write_exclusive(out / "exclusions.json", canon({"schema": "g6_ucf101_decode_exclusions_v1", "denominator_count": len(roster["rows"]), "excluded_count": len(exclusions), "exclusions": exclusions}) + b"\n")
    metadata = {"schema": "g6_ucf101_untouched_cache_v1", "role": "untouched_assess", "rows": len(rows), "denominator_count": len(roster["rows"]), "excluded_count": len(exclusions), "shape": list(arr.shape), "dtype": "float32", "roster_sha256": digest(roster_path), "frames_sha256": digest(cache / "frames.npy"), "rows_sha256": digest(cache / "rows.jsonl"), "elapsed_s": time.monotonic() - begin}
    write_exclusive(cache / "metadata.json", canon(metadata) + b"\n")
    rec = {"schema": "g6_ucf101_untouched_decode_v1", "status": "ok", "roster_sha256": digest(roster_path), "cache": str(cache), "row_count": len(rows), "denominator_count": len(roster["rows"]), "excluded_count": len(exclusions), "exclusions_sha256": digest(out / "exclusions.json"), "cache_file_sha256": {name: digest(cache / name) for name in ("frames.npy", "rows.jsonl", "metadata.json")}, "elapsed_s": time.monotonic() - begin}
    write_exclusive(out / "decode.json", canon(rec) + b"\n")
    print(json.dumps(rec, sort_keys=True))

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("--archive", type=Path, required=True)
    audit_parser.add_argument("--inventory", type=Path, required=True)
    audit_parser.add_argument("--history", type=Path, action="append", required=True)
    audit_parser.add_argument("--output", type=Path, required=True)
    audit_parser.set_defaults(function=audit)
    decode_parser = sub.add_parser("decode")
    decode_parser.add_argument("--archive", type=Path, required=True)
    decode_parser.add_argument("--roster", type=Path, required=True)
    decode_parser.add_argument("--output", type=Path, required=True)
    decode_parser.add_argument("--library", type=Path)
    decode_parser.add_argument("--ffmpeg", type=Path)
    decode_parser.add_argument("--limit-seconds", type=float, default=1800)
    decode_parser.set_defaults(function=decode)
    args = parser.parse_args()
    try:
        args.function(args)
    except Exception as exc:
        print(json.dumps({"schema": "g6_ucf101", "status": "failed", "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False))
        raise

if __name__ == "__main__":
    main()
