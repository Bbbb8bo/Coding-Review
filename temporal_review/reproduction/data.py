"""Build the development bundle and stream held-out examples independently."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json

import numpy as np

from .. import input_audit as ia, kth, kth_io, moving_mnist as mm
from ..public_components import assign_components
from ..public_loader import BUNDLE, SIZE, SPLIT, file_hash, guard, pixel_hash

DATASETS = ("MovingMNIST", "KTH")
TEST_SIZES = {"MovingMNIST": 10000, "KTH": 3568}
KTH_ZIP = "9d4d2a63428a85ab4fc4e9a6e01ff6b139d255a5ac3408e0f7a974ef21f76290"
TABLE = "4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b"
AUTHOR = "c2a3e8d3939c001ab77bf543f130157424efa486bb4d0974d2cebb773b13f8b3"
FRAME = (1, 64, 64)


def verify(path, size, sha):
    guard(path.stat().st_size == size and file_hash(path) == sha, path.name)


def describe(dataset, role, name, unit, origin, action, frames):
    guard(frames.shape == (20, *FRAME) and frames.dtype == np.dtype("<f4")
          and 0 <= frames.min() <= frames.max() <= 1, "sequence")
    return dict(dataset=dataset, sample_id=name, unit=unit, origin=origin, action=action,
                role=role, split="dev" if role in ("select", "assess") else role,
                source_sha256=pixel_hash(frames), protected_tail_sha256=pixel_hash(frames[8:10]),
                target_sha256=pixel_hash(frames[10:]))


def moving_development(root):
    pools = mm.load_source_pools(root)
    samples = [s for split, n in (("train", 512), ("dev", 128))
               for s in mm.iter_samples(pools, split, count=n)]
    rows = [mm.split_row_for_sample(s) for s in samples]
    roles = assign_components(rows, "MovingMNIST")
    for s, ref in zip(samples, rows, strict=True):
        unit, role = roles[s.sample_id]
        clip = np.asarray(s.frames, dtype="<f4").reshape(20, *FRAME)
        r = describe("MovingMNIST", role, s.sample_id, unit, s.origin, "", clip)
        guard(all(r[k] == ref[k] for k in ("source_sha256", "protected_tail_sha256",
                                         "target_sha256", "split")), "generated binding")
        yield r, clip


def author_sequences(path, count):
    source = np.load(path, mmap_mode="r", allow_pickle=False)
    guard(source.dtype == np.uint8 and source.shape == (20, count, 64, 64)
          and source.nbytes + source.offset == path.stat().st_size, "time-major NPY")
    for i in range(count):
        clip = np.ascontiguousarray(source[:, i, None], dtype="<f4") / np.float32(255)
        name = f"author-{i:05d}"
        yield describe("MovingMNIST", "test", name, name, 9, "", clip), clip


def subject_roles():
    roster = [dict(subject_id=ia.subject(key), sample_id=key,
                   split="train" if role == "train" else "dev")
              for role in ("train", "select", "assess") for key in sorted(ia.keys(role))]
    roles = assign_components(roster, "KTH")
    for role in ("train", "select", "assess"):
        guard(all(roles[k] == (ia.subject(k), role) for k in ia.keys(role)), "person partition")
    return {k: role for k, (_, role) in roles.items()}


def windows(ann, role, frames):
    key = ann.source_key
    guard(key in ia.keys(role), "subject")
    split = "dev" if role in ("select", "assess") else role
    for seg in ann.segments:
        starts, reason, _ = kth.window_starts_for_segment(seg, decoded_frame_count=len(frames))
        if reason == "segment_out_of_range":
            guard((key, seg.start_1, seg.end_1, len(frames)) ==
                  ("person01_boxing_d4", 246, 370, 305), "unexpected annotation overrun")
            continue
        guard(reason in (None, "segment_shorter_than_20"), "KTH annotation")
        for start in starts:
            name = f"kth-{split}-{key}-seg{seg.segment_index:02d}-s{start:06d}"
            clip = np.stack([ia.gray(x) for x in frames[start:start + 20]])
            yield describe("KTH", role, name, ia.subject(key), start + 9, ann.action, clip), clip


def source_map():
    path = Path(__file__).resolve().parents[2] / "configs/public-v2/kth-sources.json"
    guard(file_hash(path) == "0101daa1de37036b7cacc6d83ebadee4518b4bf6df2267007e55d02188a780f0",
          "source index")
    sources = json.loads(path.read_bytes())
    guard(set(sources) == set(subject_roles()) and len({x[0] for x in sources.values()}) == 383,
          "unique source videos")
    return sources


def kth_sequences(path, *, heldout):
    verify(path, 1152840239, KTH_ZIP)
    decoder = kth_io.ImageioFfmpegDecoder()
    with TemporaryDirectory() as tmp, ZipFile(path) as archive:
        table_file = Path(tmp) / "00sequences.txt"
        table_file.write_bytes(archive.read("00sequences.txt"))
        verify(table_file, 38292, TABLE)
        table = ia.annotations(table_file)
        test_members = ia.inventory(archive, table)
        roles = dict.fromkeys(test_members, "test") if heldout else subject_roles()
        references = {} if heldout else source_map()
        video = Path(tmp) / "clip.avi"
        for key in sorted(roles):
            ann = table.files[key]
            member = ann.action + "/" + ann.video_filename
            guard((member in test_members.values()) == heldout, "member role")
            raw = archive.read(member)
            video.write_bytes(raw)
            info, frames = decoder.decode(video)
            guard((info.width, info.height, info.fps) == (160, 120, 25)
                  and len(frames) == info.frame_count, "KTH decode")
            if heldout:
                guard(len(frames) == ia.avi_header(raw), "test header")
            else:
                guard([ia.digest(raw), len(frames)] == references[key][:2], "source or decoder")
            n = 0
            for record in windows(ann, roles[key], frames):
                n += 1
                yield record
            if not heldout:
                guard(n == references[key][2], "KTH window count")


def test_sequences(ds, root):
    guard(ds in DATASETS, "dataset")
    if ds == "KTH":
        yield from kth_sequences(root / "kth.zip", heldout=True)
    else:
        path = root / "mnist_test_seq.npy"
        verify(path, 819200096, AUTHOR)
        yield from author_sequences(path, TEST_SIZES[ds])


def write_block(out, dataset, records, sizes):
    """Write in sample-ID order within role. Never retain assessment pixels."""
    writers, indexes, owners, seen = {}, {}, {}, set()
    for (ds, role), (n, _) in sizes.items():
        if ds == dataset:
            writers[role] = np.lib.format.open_memmap(
                out / f"{ds}-{role}.npy", mode="w+", dtype="<f4", shape=(n, 20, *FRAME))
            indexes[role] = []
    assess_count, assess_units = 0, set()
    for r, x in records:
        role, name = r["role"], r["sample_id"]
        guard(r["dataset"] == dataset and name not in seen, "sample identity")
        seen.add(name)
        for k in ("unit", "source_sha256", "protected_tail_sha256", "target_sha256"):
            guard(owners.setdefault((k, r[k]), role) == role, "role overlap " + k)
        if role == "assess":
            assess_count += 1
            assess_units.add(r["unit"])
            continue
        rows = indexes[role]
        guard((not rows or name > rows[-1]["sample_id"]) and len(rows) < len(writers[role]),
              "development order")
        writers[role][len(rows)] = x
        rows.append(dict(r, position=len(rows)))
    if sizes == SIZE:
        expected = (63, 63) if dataset == "MovingMNIST" else (1634, 4)
        guard((assess_count, len(assess_units)) == expected, "reserved development set")
    for role, rows in indexes.items():
        guard((len(rows), len({r["unit"] for r in rows})) == sizes[dataset, role], "coverage")
        writers[role].flush()
        with (out / f"{dataset}-{role}.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n")


def manifest(entries, files):
    # Original manifest used Windows text mode, with no trailing newline.
    meta = dict(schema="train-select-v1", role_manifest=SPLIT, entries=entries,
                allowed=["train", "select"], files=files)
    return json.dumps(meta, sort_keys=True, indent=2).replace("\n", "\r\n").encode("ascii")


def prepare(root, out):
    out.mkdir(parents=True)
    write_block(out, "MovingMNIST", moving_development(root), SIZE)
    write_block(out, "KTH", kth_sequences(root / "kth.zip", heldout=False), SIZE)
    files, entries = {}, []
    for role in ("train", "select"):
        for ds in DATASETS:
            for ext in ("jsonl", "npy"):
                p = out / f"{ds}-{role}.{ext}"
                files[p.name] = file_hash(p)
            entries.append(dict(dataset=ds, role=role, count=SIZE[ds, role][0],
                                bytes=p.stat().st_size))
    raw = manifest(entries, files)
    guard(ia.digest(raw) == BUNDLE, "not the released development bundle")
    (out / "manifest.json").write_bytes(raw)
