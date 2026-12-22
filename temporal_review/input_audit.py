"""Input-only checks for 20-frame grayscale sequences. No model or data discovery."""
import hashlib
import re
import struct
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import kth, kth_io
from .input_identity import audit_identity

PEOPLE = {
    "train": (11, 12, 13, 14, 15, 16, 17, 18),
    "select": (20, 23, 24, 25),
    "assess": (1, 4, 19, 21),
    "test": (2, 3, 5, 6, 7, 8, 9, 10, 22),
}
ACTIONS = ("boxing", "handclapping", "handwaving", "jogging", "running", "walking")
MISSING = "person13_handclapping_d3"
HASH_FIELDS = ("whole", "tail", "future")


def check(condition, field):
    if not condition:
        raise ValueError(field)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked_hash(value):
    check(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "digest")
    return value


def pixels(x):
    return digest(np.asarray(x, dtype="<f4").tobytes())


def identity(name, seq):
    check(type(seq) is np.ndarray and seq.shape == (20, 1, 64, 64)
          and seq.dtype == np.dtype("<f4") and np.all((seq >= 0) & (seq <= 1)), "pixels")
    return dict(sample_id=name, role="test", whole=pixels(seq),
                tail=pixels(seq[8:10]), future=pixels(seq[10:]))


def moving_rows(path, count):
    """Read a digest-pinned, time-major source without retaining the pixels."""
    check(type(count) is int and count > 0, "count")
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    check(isinstance(a, np.memmap) and a.dtype == np.uint8 and
          a.shape == (20, count, 64, 64), "NPY layout")
    check(path.stat().st_size == a.offset + a.nbytes, "NPY length")
    for i in range(count):
        clip = np.ascontiguousarray(a[:, i, None], dtype="<f4") / np.float32(255)
        yield identity(f"author-{i:05d}", clip)


def subject(key):
    return key.split("_", 1)[0]


def keys(role):
    return {f"person{i:02}_{action}_d{d}" for i in PEOPLE[role]
            for action in ACTIONS for d in range(1, 5)} - {MISSING}


def annotations(path):
    table = kth_io.parse_sequence_table(path, require_complete=True)
    kth_io.validate_official_table_header(table)
    wanted = set().union(*(keys(role) for role in PEOPLE))
    check(set(table.files) == wanted | {MISSING} and table.files[MISSING].missing_media,
          "KTH inventory")
    check({k for k in wanted if table.files[k].missing_media} == set(), "missing media")
    check(all(len(table.files[k].segments) in (3, 4) for k in wanted), "segment count")
    check(sum(len(table.files[k].segments) for k in keys("test")) == 863, "test segments")
    check(all(0 < s.start_1 <= s.end_1 for k in wanted for s in table.files[k].segments),
          "reversed segment")
    return table


def inventory(z, table):
    """Inspect the ZIP directory and table only. No raw video is read here."""
    index = {key: v.action + "/" + v.video_filename for key, v in table.files.items()
             if not v.missing_media}
    expect = set(index.values()) | {"00sequences.txt"}
    check(len(z.infolist()) == len(expect) == 600 and set(z.namelist()) == expect, "ZIP roster")
    check(all(0 < v.file_size < 100_000_000 and not v.flag_bits & 1 for v in z.infolist()), "ZIP member")
    check(digest(z.read("00sequences.txt")) == table.sha256, "table mismatch")
    return {key: index[key] for key in sorted(keys("test"))}


def expected_windows(table):
    """Enumerate before decoding, including every complete window and its absolute start."""
    return [(key, seg.segment_index, seg.start_1 - 1 + 20 * j)
            for key in sorted(keys("test")) for seg in table.files[key].segments
            for j in range((seg.end_1 - seg.start_1 + 1) // 20)]


def window_name(key, segment, start):
    return f"kth-test-{key}-seg{segment:02d}-s{start:06d}"


def avi_header(raw):
    check(len(raw) >= 100 and raw[:4] == b"RIFF" and raw[8:16] == b"AVI LIST"
          and raw[20:28] == b"hdrlavih", "AVI header")
    micros, _, _, _, count, _, _, _, w, h = struct.unpack_from("<10I", raw, 32)
    check((micros, w, h) == (40000, 160, 120) and count > 0, "AVI dimensions or fps")
    return count


@lru_cache(maxsize=1)
def _terms():
    # Match the two separate multiplies and accumulation order of the B4 scalar filter.
    def axis(weights, j):
        return (np.asarray([row[j][0] for row in weights], dtype=np.intp),
                np.asarray([row[j][1] for row in weights], dtype=np.float64))
    check(all(len(v) == 3 for v in (*kth._Y_WEIGHTS, *kth._X_WEIGHTS)), "area kernel")
    terms = []
    for i in range(3):
        y, wy = axis(kth._Y_WEIGHTS, i)
        for j in range(3):
            x, wx = axis(kth._X_WEIGHTS, j)
            terms.append((y[:, None]*160+x, wy[:, None], wx))
    return terms


def gray(frame):
    check(type(frame) is bytes and len(frame) == 19200, "gray input")
    src = np.frombuffer(frame, dtype=np.uint8)
    total = np.zeros((48, 64), dtype=np.float64)
    for offsets, wy, wx in _terms():
        total += (src[offsets] * wy) * wx
    result = np.zeros((1, 64, 64), dtype="<f4")
    result[0, 8:56, :] = total / 255.0
    return result


def process_clip(ann, raw, info, frames):
    """Accept only the held-out subject roster. Segment hashes include leftover frames."""
    key = ann.source_key
    check(key in keys("test") and not ann.missing_media, "test role")
    check((info.width, info.height, info.fps) == (160, 120, 25) and
          len(frames) == info.frame_count == avi_header(raw), "decoded frames")
    check(all(1 <= s.start_1 <= s.end_1 <= len(frames) for s in ann.segments), "segment bounds")
    x = np.stack([gray(v) for v in frames])
    for i in (0, -1):
        check(x[i].tobytes() == kth.preprocess_gray_frame(frames[i]).tobytes(), "area mismatch")
    used = Counter()
    windows, segments = [], []
    for s in ann.segments:
        seg = x[s.start_0:s.end_0_exclusive]
        segments.append(dict(index=s.segment_index, first=s.start_1, last=s.end_1,
                             digest=pixels(seg), leftover=len(seg) % 20))
        for start in range(s.start_0, s.end_0_exclusive - 19, 20):
            used.update(range(start, start + 20))
            row = identity(window_name(key, s.segment_index, start), x[start:start+20])
            windows.append(dict(**row, unit=subject(key), source=key, action=ann.action,
                                segment=s.segment_index, start=start, origin=start+9, stop=start+19))
    return dict(source=key, file_sha=digest(raw), unit=subject(key), frames=len(frames),
                decoder=info.decoder_version, segments=segments, windows=windows,
                repeated_positions=sum(v-1 for v in used.values()))

def reference_record(row):
    return dict(sample_id=row["sample_id"], role=row["role"],
                whole=checked_hash(row["source_sha256"]),
                tail=checked_hash(row["protected_tail_sha256"]),
                future=checked_hash(row["target_sha256"]))


def evidence(expected, current, prior, *, by_person):
    """Count content hits without removing records. Return explicit hold reasons."""
    slim = [{k: r[k] for k in ("sample_id", "role", *HASH_FIELDS)} for r in current]
    result = audit_identity(expected, slim, prior)
    flags = []
    if any(n for counts in result["cross"].values() for n in counts.values()):
        flags.append("historical_overlap")
    if by_person:
        for field in HASH_FIELDS:
            owners = defaultdict(set)
            for row in current:
                owners[row[field]].add(row["unit"])
            if any(len(v) > 1 for v in owners.values()):
                flags.append("different_subjects_" + field)
    if result["repeats"]["whole"]:
        flags.append("duplicate_window")
    result["flags"] = flags
    result["linked_rows"] = sum(v for v in Counter(result["components"]).values() if v > 1)
    return result


def source_checks(media, legacy):
    """Count video name, bytes, subject and whole-segment collisions by old role."""
    check([m["source"] for m in media] == sorted(keys("test")), "source coverage")
    index = {field: defaultdict(set) for field in ("unit", "source", "file", "segment")}
    for m in media:
        key = m["source"]
        who = subject(key)
        check(who == m["unit"], "media owner")
        for field, token in (("unit", who), ("source", key), ("file", checked_hash(m["file_sha"]))):
            index[field][token].add(who)
        for seg in m["segments"]:
            index["segment"][checked_hash(seg["digest"])].add(who)
    counts = {role: {field: len(set(values) & previous[field]) for field, values in index.items()}
              for role, previous in legacy.items()}
    flags = [role+"_"+field for role, result in counts.items() for field, n in result.items() if n]
    if len(index["file"]) != len(media):
        flags.append("identical_media")
    if any(len(v) > 1 for v in index["segment"].values()):
        flags.append("different_subjects_segment")
    return dict(cross=counts, flags=flags)
