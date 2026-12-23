"""Recreate the pre-inspection group roster from UCF101 recognition split 01.

The official split defines the external evaluation groups. The other roles
and the single representative per group are specific to the prediction study.
Only the text lists are read. No input video is needed.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

TEXT_SHA = "5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27"
CSV_SHA = "522efc848bba7139922482706ee340b46a0398f7f28389deee6f7facdeb61d34"
PATH = re.compile(r"([A-Za-z0-9]+)/v_([A-Za-z0-9]+)_g([0-9]{2})_c([0-9]{2})\.avi")


def _rank(kind, text):
    return hashlib.sha256(f"ucf-meta-v1/{kind}/{text}".encode("utf-8")).digest()


def split_rows(names, train, test):
    """Return ordered rows for complete classes, independent of text file order."""
    labels = {}
    for line in names:
        index, action = line.split()
        if action in labels or index in labels.values() or not index.isdecimal():
            raise ValueError("duplicate or invalid class")
        labels[action] = index
    if not labels or set(labels.values()) != {str(k+1) for k in range(len(labels))}:
        raise ValueError("class index")
    clips = defaultdict(set)
    for held_out, lines in ((False, train), (True, test)):
        for line in lines:
            path, *label = line.split()
            match = PATH.fullmatch(path)
            if not match:
                raise ValueError("clip syntax")
            action, stem, group, number = match.groups()
            expected = "HandStandPushups" if action == "HandstandPushups" else action
            if action not in labels or stem != expected or int(number) == 0:
                raise ValueError("action or clip id")
            if label != ([] if held_out else [labels[action]]):
                raise ValueError("class id or split columns")
            g = int(group)
            if not (1 <= g <= 25) or held_out != (g <= 7):
                raise ValueError("split 01 boundary")
            group_clips = clips[action, g]
            if path in group_clips:
                raise ValueError("duplicate clip")
            group_clips.add(path)

    result = []
    for action in sorted(labels):
        internal = sorted(range(8, 26), key=lambda g: _rank("group", f"{action}/g{g:02}"))
        role = {g: "train" for g in internal}
        role[internal[0]] = "engineering"
        for g in internal[1:4]:
            role[g] = "selection"
        for g in range(1, 26):
            group_clips = clips[action, g]
            if not 4 <= len(group_clips) <= 7:
                raise ValueError("missing or incomplete group")
            chosen = min(group_clips, key=lambda p: (_rank("clip", p), p))
            result.append((action, g, role.get(g, "evaluation"), len(group_clips), chosen))
    return result


def rebuild(path):
    """Verify the exact split archive and return the locked UTF-8 CSV bytes."""
    if path.stat().st_size != 113943:
        raise ValueError("split ZIP length")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TEXT_SHA:
        raise ValueError("split ZIP digest")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        files = ("classInd", "trainlist01", "testlist01")
        rows = split_rows(*(z.read(f"ucfTrainTestlist/{key}.txt").decode("ascii").splitlines()
                            for key in files))
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["action", "group", "role", "available", "representative"])
    writer.writerows(rows)
    payload = out.getvalue().encode("utf-8")
    if len(rows) != 2525 or sum(r[3] for r in rows) != 13320 or hashlib.sha256(payload).hexdigest() != CSV_SHA:
        raise ValueError("roster differs from pre-inspection selection")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split_zip", type=Path)
    parser.add_argument("--output", type=Path, help="Optional new CSV path. Existing files are preserved.")
    args = parser.parse_args()
    payload = rebuild(args.split_zip)
    if args.output is not None:
        with args.output.open("xb") as stream:
            stream.write(payload)
    print(json.dumps(dict(groups=2525, clips=13320, roster_sha256=CSV_SHA, videos_opened=0)))


if __name__ == "__main__":
    main()
