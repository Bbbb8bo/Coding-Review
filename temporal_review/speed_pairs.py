"""Replay the local Moving MNIST draw without decoding or rendering images.

Keep the complete source pool in its original order. Apply all extra exclusions
*after* the first valid native draw. No predictions or targets enter selection.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from . import moving_mnist as mm
from .speed_geometry import track

POOL_SHA = "dc17b6e6425712735b6a25ca1eb756403a5bd98309692ee451d51ddef5566c33"
HISTORY_SHA = "9dd692552f7aef3b265092cafdf1b6825e076dd53913cbd1e69f714bb23dac4b"
GENERATOR_SHA = "e77716f62b3b50e342553f7d6ef8dca40f8d84a56e665b76b17bdbe531d887de"
SIZE = 512


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def pinned(path, expected):
    raw = Path(path).read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"unexpected SHA-256 for {Path(path).name}")
    return raw


def identity_pool(records, size):
    """Deduplicate by digest, preserving the label of the lowest raw index."""
    groups = defaultdict(list)
    indices = set()
    for r in records:
        h = r["digest"]
        if not re.fullmatch("[0-9a-f]{64}", h) or mm.source_split_for_digest(h) != r["split"]:
            raise ValueError("invalid source identity or owner")
        i, label = int(r["index"]), int(r["label"])
        if (str(i) != r["index"] or str(label) != r["label"] or
                i in indices or not 0 <= i < size or not 0 <= label < 10):
            raise ValueError("repeated or invalid source index/label")
        indices.add(i)
        groups[h].append((i, label))
    if len(indices) != size:
        raise ValueError("incomplete pool")
    bins = {s: {k: [] for k in range(10)} for s in ("train", "dev")}
    for h, members in groups.items():
        members.sort()
        i, label = members[0]
        s = mm.source_split_for_digest(h)
        bins[s][label].append(mm.SourceImage(
            h, label, i, tuple(j for j, _ in members),
            tuple(sorted({k for _, k in members})), s, b""))
    for labels in bins.values():
        for k, items in labels.items():
            if not items:
                raise ValueError("empty source stratum")
            labels[k] = tuple(sorted(items, key=lambda a: (a.canonical_index, a.digest)))
    return SimpleNamespace(by_split_label=bins)


@dataclass(frozen=True)
class Scene:
    split: str
    index: int
    candidate: int
    sources: tuple
    tracks: tuple
    motions: tuple

    @property
    def group(self):
        return f"b3-{self.split}-v{self.index:06d}"

    @property
    def hashes(self):
        return tuple(s.digest for s in self.sources)

    def twice(self):
        return tuple(track(q, v, 2) for q, v in self.motions)

    def identity(self):
        return dict(group=self.group, split=self.split, index=self.index,
                    seed=mm.derive_sample_seed(self.split, self.index),
                    candidate=self.candidate,
                    candidate_seed=mm.derive_candidate_seed(self.split, self.index, self.candidate),
                    source_sha256=self.hashes, labels=[s.label for s in self.sources],
                    source_indices=[s.canonical_index for s in self.sources],
                    motion_q_v=self.motions, tracks=self.tracks)


def draw(pool, split, i):
    """Replay generate_sample to its rendering boundary, with the native RNG."""
    if type(i) is not int or i < 0 or split not in ("train", "dev"):
        raise ValueError("invalid role/index")
    for c in range(mm.MAX_TRAJECTORY_ATTEMPTS):
        rng = random.Random(mm.derive_candidate_seed(split, i, c))
        labels = tuple(sorted((rng.randrange(10), rng.randrange(10))))
        if mm.combo_split_owner(labels) != split:
            continue
        try:
            sources, tracks, details = mm._candidate_scene(pool, split=split, labels=labels, rng=rng)
        except mm.MovingMNISTError:
            continue
        if mm.trajectory_split_owner(mm._trajectory_key(*tracks)) != split:
            continue
        motion = tuple((tuple(d["start_origin_quarter_units"]),
                        tuple(d["velocity_quarter_units_per_frame"])) for d in details)
        if tracks != tuple(track(q, v) for q, v in motion):
            raise ValueError("trajectory replay mismatch")
        return Scene(split, i, c, sources, tracks, motion)
    raise ValueError(f"native generator exhausted at {split}/{i}")


def check_native(scene, row):
    p = row["parameters"]
    info = scene.identity()
    refs = [{**mm._source_reference(s), "pixel_bytes": mm.DIGIT_PIXELS} for s in scene.sources]
    expected = dict(split=scene.split, sample_index=scene.index, sample_seed=info["seed"],
                    candidate_index=info["candidate"], candidate_seed=info["candidate_seed"],
                    generator_seed=info["seed"], source_images=refs, digit_labels=info["labels"],
                    trajectory_key=mm._trajectory_key(*scene.tracks), trajectory_owner=scene.split,
                    digit_combo_owner=scene.split, digit_combo_key=info["labels"])
    top = dict(group_id=scene.group, sample_id=scene.group + "-s1", split=scene.split,
               generator_seed=info["seed"], origin=9, frame_ids=list(range(10)), target_ids=list(range(10, 20)))
    for obj, wants in ((row, top), (p, expected)):
        for k, value in wants.items():
            if canonical(obj[k]) != canonical(value):
                raise ValueError(f"native {scene.group} mismatch in {k}")
    if len(p["trajectory"]) != 2:
        raise ValueError("wrong track count")
    for j, (q, v) in enumerate(scene.motions):
        want = dict(track=j, source_image_digest_sha256=scene.hashes[j],
                    source_image_canonical_index=scene.sources[j].canonical_index,
                    digit_label=scene.sources[j].label, start_origin_quarter_units=q,
                    velocity_quarter_units_per_frame=v, rounded_anchor_positions=scene.tracks[j],
                    continuous_quarter_units=[[a + t*b for a, b in zip(q, v)] for t in range(-9, 11)])
        if any(canonical(p["trajectory"][j][k]) != canonical(val) for k, val in want.items()):
            raise ValueError("native track mismatch")


def history(pool, rows):
    expected = {(s, i) for s, count in (("train", 512), ("dev", 128)) for i in range(count)}
    scenes = []
    for row in rows:
        s, i = row["split"], row["parameters"]["sample_index"]
        if (s, i) not in expected:
            raise ValueError("duplicate or unrecognized historical sample")
        expected.remove((s, i))
        scene = draw(pool, s, i)
        check_native(scene, row)
        scenes.append(scene)
    if expected:
        raise ValueError("missing historical samples")
    return scenes


def permission(n_a, n_p):
    if any(type(n) is not int or not 0 <= n <= SIZE for n in (n_a, n_p)):
        raise ValueError("invalid counts")
    if n_a != SIZE:
        return "stop"
    return "full" if n_p == SIZE else ("exploratory" if n_p >= 256 else "A_only")


class Reservations:
    """Only accepted candidates consume identities. Existing A rows stay intact."""
    def __init__(self, old):
        self.sources = {h for scene in old for h in scene.hashes}
        self.paths = {p for scene in old for p in scene.tracks}
        self.a = {}
        self.p = {}

    def add(self, scene, role):
        if role not in ("A", "shared", "extra") or scene.split != "dev":
            raise ValueError("invalid role")
        g = scene.group
        if g in self.p or (role == "shared" and self.a.get(g) != scene):
            raise ValueError("group replacement")
        if role != "shared":
            if g in self.a or len(set(scene.hashes)) < 2 or self.sources.intersection(scene.hashes):
                return "source"
            if len(set(scene.tracks)) < 2 or self.paths.intersection(scene.tracks):
                return "original_track"
        if role != "A":
            fast = scene.twice()
            if None in fast:
                return "bounds"
            if len(set(scene.tracks + fast)) != 4:
                return "within_pair"
            if self.paths.intersection(fast):
                return "fast_track"
            self.p[g] = scene
            self.paths.update(fast)
        else:
            self.a[g] = scene
        self.sources.update(scene.hashes)
        self.paths.update(scene.tracks)
        return "accepted"


def select(pool, old, *, report=None):
    reserved = Reservations(old)
    ledger = []
    def consider(scene, role):
        outcome = reserved.add(scene, role)
        ledger.append(dict(role=role, group=scene.group, outcome=outcome,
                           candidate=scene.candidate, sha256=digest(canonical(scene.identity()).encode())))
        if report is not None and len(ledger) % 1000 == 0:
            report(len(ledger), len(reserved.a), len(reserved.p))
    for i in range(128, 4224):
        consider(draw(pool, "dev", i), "A")
        if len(reserved.a) == SIZE:
            break
    if len(reserved.a) == SIZE:
        for scene in reserved.a.values():
            consider(scene, "shared")
        for i in range(4224, 36992):
            if len(reserved.p) == SIZE:
                break
            consider(draw(pool, "dev", i), "extra")
    return reserved, ledger


def export_roster(pool_csv, old_jsonl, output, report=None):
    """Only reads source identities and the original split, never the digit pixels."""
    pinned(mm.__file__, GENERATOR_SHA)
    pool_bytes = pinned(pool_csv, POOL_SHA)
    old_bytes = pinned(old_jsonl, HISTORY_SHA)
    pool = identity_pool(csv.DictReader(io.StringIO(pool_bytes.decode("utf-8-sig"))), 60_000)
    old = history(pool, map(json.loads, old_bytes.decode("utf-8-sig").splitlines()))
    if report is not None:
        report("historical matches", len(old))
    reg, ledger = select(pool, old, report=report)
    assignments, roles = [], []
    owner = Counter()
    for g, scene in (reg.a | reg.p).items():
        info = scene.identity()
        if g in reg.p:
            fast = scene.twice()
            bucket = mm.trajectory_split_owner(mm._trajectory_key(*fast))
            owner[bucket] += 1
            info.update(fast_tracks=fast, fast_hash_bucket=bucket)
        assignments.append(canonical(info))
    for role, selected, speed in (("A", reg.a, 1), ("P1", reg.p, 1), ("P2", reg.p, 2)):
        for order, g in enumerate(selected):
            roles.append(dict(role=role, order=order, group=g, speed=speed, clip=f"{g}@{speed}"))
    summary = dict(scope="identities_only", historical=len(old), source_pool=POOL_SHA,
                   history_sha256=HISTORY_SHA, generator=GENERATOR_SHA,
                   A=len(reg.a), P=len(reg.p), shared=len(reg.p.keys() & reg.a.keys()),
                   unique_groups=len(assignments), unique_clips=len(assignments)+len(reg.p),
                   fast_hash_bucket=dict(owner), eligibility=permission(len(reg.a), len(reg.p)),
                   decisions={r: dict(Counter(x["outcome"] for x in ledger if x["role"] == r))
                              for r in ("A", "shared", "extra")}, pixels_verified=False)
    out = Path(output)
    out.mkdir(exist_ok=False)
    (out / "assignments.jsonl").write_text("\n".join(assignments)+"\n", encoding="ascii", newline="\n")
    for name, records, fields in (("roles", roles, ["role","order","group","speed","clip"]),
                                  ("decisions", ledger, ["role","group","outcome","candidate","sha256"])):
        with (out / (name+".csv")).open("x", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    summary["files"] = {p.name: digest(p.read_bytes()) for p in sorted(out.iterdir())}
    (out / "manifest.json").write_text(canonical(summary)+"\n", encoding="ascii", newline="\n")
    return summary
