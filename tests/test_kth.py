"""B4 KTH v1 tests using offline synthetic fixtures only."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from array import array
from pathlib import Path
from unittest import mock

from temporal_review import kth, kth_io, mnist_io
from temporal_review.records import (
    RecordError,
    read_split_manifest,
    write_split_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ROOT / "configs" / "kth_subjects.json"
A4_CONFIG = ROOT / "configs" / "pilot.toml"

FIXTURE_TABLE = """Training:   person11, 12, 13, 14, 15, 16, 17, 18
Validation: person19, 20, 21, 23, 24, 25, 01, 04
Test:       person22, 02, 03, 05, 06, 07, 08, 09, 10

person11_boxing_d1 frames 1-19, 20-39, 40-60, 61-100
person12_boxing_d1 frames 1-40, 41-60, 61-80
person19_boxing_d1 frames 1-19, 20-39, 40-60, 61-100
person20_boxing_d1 frames 1-40, 41-60, 61-80
person22_boxing_d1 frames 1-40
"""


def fixture_manifest() -> dict:
    return {
        "schema": "kth-synthetic-fixture-v1",
        "table": "00sequences.txt",
        "videos": [
            {"source_key": "person11_boxing_d1", "frame_count": 100, "seed": 1},
            {"source_key": "person12_boxing_d1", "frame_count": 80, "seed": 2},
            {"source_key": "person19_boxing_d1", "frame_count": 100, "seed": 3},
            {"source_key": "person20_boxing_d1", "frame_count": 80, "seed": 4},
        ],
    }


SELECTED_REAL_KEYS = (
    "person11_boxing_d1",
    "person12_boxing_d1",
    "person19_boxing_d1",
    "person20_boxing_d1",
)
SELECTED_FRAME_COUNTS = {
    "person11_boxing_d1": 100,
    "person12_boxing_d1": 80,
    "person19_boxing_d1": 100,
    "person20_boxing_d1": 80,
}
SELECTED_SEGMENTS = {
    "person11_boxing_d1": "1-19, 20-39, 40-60, 61-100",
    "person12_boxing_d1": "1-40, 41-60, 61-80",
    "person19_boxing_d1": "1-19, 20-39, 40-60, 61-100",
    "person20_boxing_d1": "1-40, 41-60, 61-80",
}


def complete_fixture_table() -> str:
    """A complete 600-row/2391-segment synthetic table for real-entry tests."""

    lines = [
        "Training:   person11, 12, 13, 14, 15, 16, 17, 18",
        "Validation: person19, 20, 21, 23, 24, 25, 01, 04",
        "Test:       person22, 02, 03, 05, 06, 07, 08, 09, 10",
        "",
    ]
    rows = 0
    for person in (f"{index:02d}" for index in range(1, 26)):
        for action in kth_io.KTH_ACTIONS:
            for scenario in kth_io.KTH_SCENARIOS:
                key = f"person{person}_{action}_{scenario}"
                if key in SELECTED_SEGMENTS:
                    segments = SELECTED_SEGMENTS[key]
                elif rows < 7:
                    segments = "1-19, 20-38, 39-57"
                else:
                    segments = "1-19, 20-38, 39-57, 58-76"
                lines.append(f"{key} frames {segments}")
                rows += 1
    return "\n".join(lines) + "\n"


def write_minimal_acquisition(raw: Path, table_path: Path) -> None:
    table = kth_io.parse_sequence_table(table_path, require_complete=False)
    acquisition = {
        "schema": "kth-acquisition-v1",
        "source_page": kth_io.OFFICIAL_PAGE,
        "sequence_table_url": kth_io.OFFICIAL_TABLE_URL,
        "license": kth_io.KTH_LICENSE,
        "citation": kth_io.KTH_CITATION,
        "artifacts": [
            {
                "kind": "sequence_table",
                "action": None,
                "url": kth_io.OFFICIAL_TABLE_URL,
                "relative_path": table_path.name,
                "bytes": table_path.stat().st_size,
                "sha256": table.sha256,
                "published_sha256": None,
                "downloaded_utc": "2026-12-17T00:00:00Z",
                "integrity": "synthetic-fixture-only",
            }
        ],
        "extractions": [],
    }
    (raw / "kth_acquisition.json").write_text(
        json.dumps(acquisition, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def create_real_fixture(
    root: Path,
    *,
    complete: bool = True,
    extracted: bool = False,
    reused: bool = True,
    selected_keys: tuple[str, ...] = SELECTED_REAL_KEYS,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    table_path = root / "00sequences.txt"
    table_path.write_text(
        complete_fixture_table() if complete else FIXTURE_TABLE,
        encoding="utf-8",
    )
    table = kth_io.parse_sequence_table(
        table_path,
        require_complete=complete,
    )
    partition = kth.load_subject_config(SUBJECTS, table=table)
    videos = root / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    files: dict[str, bytes] = {}
    specs: dict[str, kth_io.SyntheticVideoSpec] = {}
    for key in selected_keys:
        annotation = table.files[key]
        payload = f"B4-v2 synthetic video bytes for {key}\n".encode("utf-8") * 3
        (videos / annotation.video_filename).write_bytes(payload)
        files[key] = payload
        specs[annotation.video_filename] = kth_io.SyntheticVideoSpec(
            frame_count=SELECTED_FRAME_COUNTS.get(key, 80),
            seed=hashlib.sha256(payload).digest()[0],
        )
    archive_sha = hashlib.sha256(b"B4-v2 synthetic archive, not a real KTH zip").hexdigest()
    records = []
    for key in selected_keys:
        annotation = table.files[key]
        payload = files[key]
        records.append(
            {
                "source_key": key,
                "filename": annotation.video_filename,
                "member_name": annotation.video_filename,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "split": partition.person_to_split[annotation.person],
                "extracted": extracted,
                "reused": reused,
            }
        )
    acquisition = {
        "schema": "kth-acquisition-v1",
        "source_page": kth_io.OFFICIAL_PAGE,
        "sequence_table_url": kth_io.OFFICIAL_TABLE_URL,
        "license": kth_io.KTH_LICENSE,
        "citation": kth_io.KTH_CITATION,
        "artifacts": [
            {
                "kind": "sequence_table",
                "action": None,
                "url": kth_io.OFFICIAL_TABLE_URL,
                "relative_path": "00sequences.txt",
                "bytes": table_path.stat().st_size,
                "sha256": table.sha256,
                "published_sha256": None,
                "downloaded_utc": "2026-12-17T00:00:00Z",
                "integrity": "synthetic-fixture-only",
            },
            {
                "kind": "action_archive",
                "action": "boxing",
                "url": kth_io.OFFICIAL_ARCHIVE_BASE + kth_io.KTH_ARCHIVES["boxing"],
                "relative_path": "archives/boxing.zip",
                "bytes": 123456,
                "sha256": archive_sha,
                "published_sha256": None,
                "downloaded_utc": "2026-12-17T00:00:00Z",
                "integrity": "synthetic-fixture-only",
                "member_count": 100,
            },
        ],
        "extractions": [
            {
                "action": "boxing",
                "archive_relative_path": "archives/boxing.zip",
                "archive_sha256": archive_sha,
                "archive_bytes": 123456,
                "selected_source_keys": list(selected_keys),
                "selected_missing_members": [],
                "extracted": records,
                "sealed_test_members": [],
                "sealed_test_note": "synthetic fixture; no test content",
                "member_type_path_duplicate_issues": [],
            }
        ],
    }
    (root / "kth_acquisition.json").write_text(
        json.dumps(acquisition, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "root": root,
        "table_path": table_path,
        "table": table,
        "partition": partition,
        "decoder": kth_io.SyntheticFixtureDecoder(specs),
        "specs": specs,
        "acquisition": acquisition,
        "files": files,
    }


class BadDecoder:
    def __init__(self, info: kth_io.KthVideoInfo, frames: tuple[bytes, ...]) -> None:
        self.info = info
        self.frames = frames
        self.calls: list[str] = []

    def decode(self, path: Path):
        self.calls.append(Path(path).name)
        return self.info, self.frames


class KthTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory(prefix="b4-kth-tests-")
        cls.fixture_root = Path(cls._temp.name) / "fixture"
        cls.fixture_root.mkdir()
        cls.table_path = cls.fixture_root / "00sequences.txt"
        cls.table_path.write_text(FIXTURE_TABLE, encoding="utf-8")
        cls.manifest_path = cls.fixture_root / "fixture_manifest.json"
        cls.manifest_path.write_text(
            json.dumps(fixture_manifest(), indent=2) + "\n",
            encoding="utf-8",
        )
        cls.table = kth_io.parse_sequence_table(
            cls.table_path,
            require_complete=False,
        )
        cls.partition = kth.load_subject_config(SUBJECTS, table=cls.table)
        cls.catalog, cls.decoder = kth.load_fixture_manifest(
            cls.manifest_path,
            cls.partition,
        )
        cls.samples, cls.issues = kth.generate_samples(cls.catalog, cls.decoder)
        cls.base_evidence = Path(cls._temp.name) / "base_evidence"
        kth.write_evidence(
            cls.catalog,
            cls.samples,
            cls.issues,
            output_dir=cls.base_evidence,
            config_path=A4_CONFIG,
            fixture_manifest=cls.manifest_path,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    def copy_evidence(self, name: str) -> Path:
        destination = Path(self._temp.name) / name
        shutil.copytree(self.base_evidence, destination)
        return destination

    def verify(self, evidence: Path):
        return kth.verify_evidence(
            raw_root=self.fixture_root,
            output_dir=evidence,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
        )

    def rewrite_rows(self, evidence: Path, rows: list[dict]) -> None:
        (evidence / "data" / "derived" / "split.jsonl").unlink()
        write_split_manifest(rows, A4_CONFIG, evidence)

    def test_subject_config_exact_and_wrong_ownership_duplicate_missing(self) -> None:
        self.assertEqual(len(self.partition.train), 8)
        self.assertEqual(len(self.partition.dev), 8)
        self.assertEqual(len(self.partition.test), 9)
        self.assertEqual(len(set(self.partition.person_to_split)), 25)
        original = json.loads(SUBJECTS.read_text(encoding="utf-8"))
        cases = []
        missing = copy.deepcopy(original)
        missing["splits"]["dev"].pop()
        cases.append(missing)
        duplicate = copy.deepcopy(original)
        duplicate["splits"]["train"][0] = "12"
        cases.append(duplicate)
        swapped = copy.deepcopy(original)
        swapped["splits"]["train"][0], swapped["splits"]["dev"][0] = (
            swapped["splits"]["dev"][0],
            swapped["splits"]["train"][0],
        )
        cases.append(swapped)
        reordered = copy.deepcopy(original)
        reordered["splits"]["test"] = list(reversed(reordered["splits"]["test"]))
        cases.append(reordered)
        for index, payload in enumerate(cases):
            path = Path(self._temp.name) / f"bad_subjects_{index}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.subTest(case=index), self.assertRaises(kth.KthError):
                kth.load_subject_config(path)

    def test_sequence_table_parser_1based_to_0based_and_anomalies(self) -> None:
        first = self.table.files["person11_boxing_d1"].segments
        self.assertEqual(
            [(segment.start_1, segment.end_1, segment.start_0, segment.end_0_exclusive) for segment in first[:2]],
            [(1, 19, 0, 19), (20, 39, 19, 39)],
        )
        self.assertEqual(self.table.row_count, 5)
        custom = """Training:   person11, 12, 13, 14, 15, 16, 17, 18
Validation: person19, 20, 21, 23, 24, 25, 01, 04
Test:       person22, 02, 03, 05, 06, 07, 08, 09, 10

person11_boxing_d1 frames 1-20, 20-40, 50-45, 60-80
"""
        path = Path(self._temp.name) / "anomalies.txt"
        path.write_text(custom, encoding="utf-8")
        table = kth_io.parse_sequence_table(path, require_complete=False)
        kinds = [issue["kind"] for issue in table.issues]
        self.assertIn("reversed_segment", kinds)
        self.assertIn("overlap", kinds)
        self.assertIn("gap", kinds)
        self.assertTrue(table.files["person11_boxing_d1"].segments[2].reversed)
        missing_table = """Training:   person11, 12, 13, 14, 15, 16, 17, 18
Validation: person19, 20, 21, 23, 24, 25, 01, 04
Test:       person22, 02, 03, 05, 06, 07, 08, 09, 10
"""
        missing_path = Path(self._temp.name) / "missing_rows.txt"
        missing_path.write_text(missing_table, encoding="utf-8")
        with self.assertRaises(kth_io.KthIOError):
            kth_io.parse_sequence_table(missing_path, require_complete=True)
        duplicate = FIXTURE_TABLE + "\nperson11_boxing_d1 frames 1-20\n"
        duplicate_path = Path(self._temp.name) / "duplicate_rows.txt"
        duplicate_path.write_text(duplicate, encoding="utf-8")
        with self.assertRaises(kth_io.KthIOError):
            kth_io.parse_sequence_table(duplicate_path, require_complete=False)

    def test_window_boundaries_19_20_21_and_cross_segment(self) -> None:
        segments = self.table.files["person11_boxing_d1"].segments
        plan_19 = kth.window_starts_for_segment(segments[0])
        plan_20 = kth.window_starts_for_segment(segments[1])
        plan_21 = kth.window_starts_for_segment(segments[2])
        plan_40 = kth.window_starts_for_segment(segments[3])
        self.assertEqual(plan_19, ((), "segment_shorter_than_20", 19))
        self.assertEqual(plan_20, ((19,), None, 0))
        self.assertEqual(plan_21, ((39,), None, 1))
        self.assertEqual(plan_40, ((60, 80), None, 0))
        for segment in segments:
            starts, reason, _ = kth.window_starts_for_segment(segment)
            if reason is not None:
                continue
            for start in starts:
                self.assertGreaterEqual(start, segment.start_0)
                self.assertLessEqual(start + kth.WINDOW_FRAMES, segment.end_0_exclusive)
        self.assertEqual(self.samples[0].parameters["window_start_0based"], 19)
        self.assertEqual(self.samples[0].origin, 28)
        self.assertEqual(self.samples[0].frame_ids, tuple(range(19, 29)))
        self.assertEqual(self.samples[0].target_ids, tuple(range(29, 39)))

    def test_synthetic_fixture_end_to_end_a4_and_verify(self) -> None:
        self.assertEqual(len(self.samples), 16)
        self.assertEqual(sum(sample.split == "train" for sample in self.samples), 8)
        self.assertEqual(sum(sample.split == "dev" for sample in self.samples), 8)
        self.assertEqual(
            sorted({sample.parameters["person"] for sample in self.samples if sample.split == "train"}),
            ["11", "12"],
        )
        self.assertEqual(
            sorted({sample.parameters["person"] for sample in self.samples if sample.split == "dev"}),
            ["19", "20"],
        )
        self.assertTrue(all(sample.parameters["synthetic_fixture"] for sample in self.samples))
        self.assertTrue(all(sample.parameters["source_kind"] == "synthetic_fixture" for sample in self.samples))
        self.assertTrue(all(sample.parameters["test_subject_sealed"] is False for sample in self.samples))
        self.assertNotIn("person22_boxing_d1_uncomp.avi", self.decoder.calls)
        self.assertTrue(
            set(self.decoder.calls)
            <= {
                "person11_boxing_d1_uncomp.avi",
                "person12_boxing_d1_uncomp.avi",
                "person19_boxing_d1_uncomp.avi",
                "person20_boxing_d1_uncomp.avi",
            }
        )
        self.assertEqual(self.issues[0]["kind"], "segment_shorter_than_20")
        result = self.verify(self.base_evidence)
        self.assertTrue(result["success"])
        self.assertEqual(result["rows"], 16)
        self.assertEqual(result["test_subject_a4_rows"], 0)
        self.assertEqual(result["intersections"]["person_intersection"], 0)
        self.assertEqual(result["intersections"]["source_file_sha256_intersection"], 0)
        self.assertEqual(result["intersections"]["full_window_sha256_intersection"], 0)
        self.assertEqual(result["intersections"]["full_segment_sha256_intersection"], 0)
        report = json.loads((self.base_evidence / "kth_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["source_kind"], "synthetic_fixture")
        self.assertTrue(report["synthetic_fixture"])
        self.assertEqual(report["test_subject_a4_rows"], 0)
        self.assertIn("22", report["sealed_test_metadata"]["persons"])
        for sample in self.samples:
            self.assertEqual(sample.frames.typecode, "f")
            self.assertEqual(len(sample.frames), 20 * 64 * 64)
            self.assertEqual(sample.shape, (20, 1, 64, 64))
            self.assertTrue(all(0.0 <= value <= 1.0 for value in sample.frames))

    def test_short_long_target_alignment_and_pixel_hashes(self) -> None:
        sample = self.samples[0]
        pixels = kth.FRAME_PIXELS
        self.assertEqual(sample.short_history, sample.long_history[-2 * pixels :])
        self.assertEqual(len(sample.long_history), 10 * pixels)
        self.assertEqual(len(sample.target), 10 * pixels)
        self.assertEqual(sample.target, sample.frames[10 * pixels :])
        hashes = sample.pixel_hashes()
        self.assertEqual(
            hashes.source_sha256,
            hashlib.sha256(sample.frames.tobytes()).hexdigest(),
        )
        self.assertEqual(
            hashes.protected_tail_sha256,
            kth.sha256_float32(sample.short_history),
        )
        self.assertEqual(hashes.target_sha256, kth.sha256_float32(sample.target))
        row = kth.split_row_for_sample(sample)
        self.assertEqual(row["source_sha256"], hashes.source_sha256)
        self.assertEqual(row["protected_tail_sha256"], hashes.protected_tail_sha256)
        self.assertEqual(row["target_sha256"], hashes.target_sha256)
        self.assertEqual(row["parameters"]["source_file_sha256"], sample.source_file_sha256)
        self.assertEqual(row["parameters"]["frame_indices_absolute"], list(range(19, 39)))

    def test_legal_reorder_and_limit_batch_last_batch(self) -> None:
        evidence = self.copy_evidence("reorder_evidence")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows.reverse()
        self.rewrite_rows(evidence, rows)
        result = self.verify(evidence)
        self.assertTrue(result["success"])
        limited, _ = kth.generate_samples(self.catalog, self.decoder, limit=12)
        self.assertEqual(len(limited), 12)
        self.assertEqual(
            [sample.sample_id for sample in limited],
            [sample.sample_id for sample in self.samples[:12]],
        )
        batches = [self.samples[0:5], self.samples[5:10], self.samples[10:]]
        flattened = [sample for batch in batches for sample in batch]
        self.assertEqual([sample.sample_id for sample in flattened], [sample.sample_id for sample in self.samples])
        reordered = kth.KthCatalog(
            sources=tuple(reversed(self.catalog.sources)),
            table=self.catalog.table,
            partition=self.catalog.partition,
            source_kind=self.catalog.source_kind,
            selection=self.catalog.selection,
            missing=self.catalog.missing,
            issues=self.catalog.issues,
            sealed_test_metadata=self.catalog.sealed_test_metadata,
        )
        reordered_samples, _ = kth.generate_samples(reordered, self.decoder)
        self.assertEqual(
            [sample.sample_id for sample in reordered_samples],
            [sample.sample_id for sample in self.samples],
        )
        last = Path(self._temp.name) / "limit_evidence"
        kth.write_evidence(
            self.catalog,
            limited,
            [],
            output_dir=last,
            config_path=A4_CONFIG,
            fixture_manifest=self.manifest_path,
            limit=12,
        )
        self.assertTrue(self.verify(last)["success"])

    def test_a4_off_by_one_hash_target_and_pixel_tampering(self) -> None:
        evidence = self.copy_evidence("tamper_evidence")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["parameters"]["window_start_0based"] += 1
        self.rewrite_rows(evidence, rows)
        with self.assertRaises(kth.KthError):
            self.verify(evidence)
        evidence = self.copy_evidence("hash_evidence")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["source_sha256"] = "0" * 64
        self.rewrite_rows(evidence, rows)
        with self.assertRaises(kth.KthError):
            self.verify(evidence)
        evidence = self.copy_evidence("target_evidence")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["target_sha256"] = "1" * 64
        self.rewrite_rows(evidence, rows)
        with self.assertRaises(kth.KthError):
            self.verify(evidence)
        evidence = self.copy_evidence("pixel_evidence")
        path = evidence / "sequences" / "train_sequences.npy"
        values, shape = mnist_io.read_npy_float32(path)
        values[0] = 2.0
        path.unlink()
        mnist_io.write_npy_float32(path, values, shape=shape)
        with self.assertRaises(kth.KthError):
            self.verify(evidence)

    def test_bad_frames_and_out_of_range_source(self) -> None:
        source = self.catalog.sources[0]
        good_frames = tuple(bytes(kth_io.SOURCE_WIDTH * kth_io.SOURCE_HEIGHT) for _ in range(100))
        info = kth_io.KthVideoInfo(
            fps=24.0,
            width=160,
            height=120,
            frame_count=100,
            decoder="fixture",
            decoder_version="fixture",
        )
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(self.catalog, BadDecoder(info, good_frames)))
        info_bad_size = dataclasses.replace(info, fps=25.0, width=64, height=64)
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(self.catalog, BadDecoder(info_bad_size, good_frames)))
        info_bad_count = dataclasses.replace(info, fps=25.0, frame_count=99)
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(self.catalog, BadDecoder(info_bad_count, good_frames)))
        info_short_frames = dataclasses.replace(info, fps=25.0)
        bad_frame = tuple(b"\x00" * 10 for _ in range(100))
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(self.catalog, BadDecoder(info_short_frames, bad_frame)))
        single_catalog = kth.KthCatalog(
            sources=(source,),
            table=self.catalog.table,
            partition=self.catalog.partition,
            source_kind=self.catalog.source_kind,
            selection=self.catalog.selection,
            missing=(),
            issues=(),
            sealed_test_metadata=self.catalog.sealed_test_metadata,
        )
        issues: list[dict] = []
        info_80 = dataclasses.replace(info, fps=25.0, frame_count=80)
        limited = list(
            kth.iter_samples(
                single_catalog,
                BadDecoder(info_80, good_frames[:80]),
                issues=issues,
            )
        )
        self.assertLess(len(limited), 4)
        self.assertTrue(any(item["kind"] == "segment_out_of_range" for item in issues))

    def test_test_person_and_split_swap_rejected_before_decoder(self) -> None:
        annotation = self.table.files["person22_boxing_d1"]
        bad_test = kth.KthSource(
            annotation=annotation,
            split="test",
            source_file_sha256="0" * 64,
            source_file_bytes=0,
            source_kind="synthetic_fixture",
            synthetic_fixture=True,
            fixture_spec=kth_io.SyntheticVideoSpec(frame_count=40),
        )
        bad_catalog = kth.KthCatalog(
            sources=(bad_test,),
            table=self.table,
            partition=self.partition,
            source_kind="synthetic_fixture",
            selection={},
            missing=(),
            issues=(),
            sealed_test_metadata={},
        )
        decoder = kth_io.SyntheticFixtureDecoder(
            {"person22_boxing_d1_uncomp.avi": kth_io.SyntheticVideoSpec(frame_count=40)}
        )
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(bad_catalog, decoder))
        self.assertEqual(decoder.calls, [])
        good_annotation = self.table.files["person11_boxing_d1"]
        swapped = kth.KthSource(
            annotation=good_annotation,
            split="dev",
            source_file_sha256="0" * 64,
            source_file_bytes=0,
            source_kind="synthetic_fixture",
            synthetic_fixture=True,
            fixture_spec=kth_io.SyntheticVideoSpec(frame_count=100),
        )
        swapped_catalog = dataclasses.replace(bad_catalog, sources=(swapped,))
        decoder2 = kth_io.SyntheticFixtureDecoder(
            {"person11_boxing_d1_uncomp.avi": kth_io.SyntheticVideoSpec(frame_count=100)}
        )
        with self.assertRaises(kth.KthError):
            list(kth.iter_samples(swapped_catalog, decoder2))
        self.assertEqual(decoder2.calls, [])

    def test_real_filename_mapping_and_missing_duplicate_archive_members(self) -> None:
        raw = Path(self._temp.name) / "raw_swap"
        videos = raw / "videos"
        videos.mkdir(parents=True)
        (videos / "person12_boxing_d1_uncomp.avi").write_bytes(b"wrong-label")
        (videos / "person12_jogging_d1_uncomp.avi").write_bytes(b"unknown-label")
        write_minimal_acquisition(raw, self.table_path)
        with self.assertRaises(kth.KthError):
            kth.build_real_catalog(
                raw,
                self.table,
                self.partition,
                actions=["boxing"],
                source_keys=["person11_boxing_d1"],
            )
        catalog = kth.build_real_catalog(
            raw,
            self.table,
            self.partition,
            actions=["boxing"],
            source_keys=None,
        )
        self.assertEqual(catalog.sources, ())
        self.assertTrue(
            any(item["kind"] == "missing_trusted_source" for item in catalog.missing)
        )
        self.assertTrue(any(item["kind"] == "unmatched_video_file" for item in catalog.issues))
        (videos / "person22_boxing_d1_uncomp.avi").write_bytes(b"sealed-test-name-only")
        sealed_catalog = kth.build_real_catalog(
            raw,
            self.table,
            self.partition,
            actions=["boxing"],
            source_keys=None,
        )
        self.assertEqual(sealed_catalog.sources, ())
        self.assertTrue(
            any(item["kind"] == "sealed_test_file_present" for item in sealed_catalog.issues)
        )
        archive = Path(self._temp.name) / "test_archive.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for key in (
                "person11_boxing_d1",
                "person12_boxing_d1",
                "person19_boxing_d1",
                "person20_boxing_d1",
                "person22_boxing_d1",
            ):
                handle.writestr(key + "_uncomp.avi", b"not-a-real-video")
            handle.writestr("README.txt", b"unknown")
        destination = Path(self._temp.name) / "archive_videos"
        result = kth_io.extract_action_archive(
            archive,
            destination,
            self.table,
            person_to_split=self.partition.person_to_split,
            actions=["boxing"],
            source_keys=["person11_boxing_d1", "person19_boxing_d1"],
        )
        self.assertEqual(
            sorted(path.name for path in destination.iterdir()),
            ["person11_boxing_d1_uncomp.avi", "person19_boxing_d1_uncomp.avi"],
        )
        self.assertEqual(len(result["sealed_test_members"]), 1)
        self.assertTrue(
            all(item["source_key"] != "person22_boxing_d1" for item in result["extracted"] if item["extracted"])
        )
        self.assertFalse((destination / "person22_boxing_d1_uncomp.avi").exists())
        traversal = Path(self._temp.name) / "traversal.zip"
        with zipfile.ZipFile(traversal, "w") as handle:
            handle.writestr("../person11_boxing_d1_uncomp.avi", b"x")
        with self.assertRaises(kth_io.KthIOError):
            kth_io.validate_archive_members(traversal)
        duplicate = Path(self._temp.name) / "duplicate_members.zip"
        with zipfile.ZipFile(duplicate, "w") as handle:
            handle.writestr("person11_boxing_d1_uncomp.avi", b"a")
            handle.writestr("person11_boxing_d1_uncomp.avi", b"b")
        with self.assertRaises(kth_io.KthIOError):
            kth_io.validate_archive_members(duplicate)

    def test_fetch_rejects_plain_http_without_network(self) -> None:
        destination = Path(self._temp.name) / "never_downloaded.bin"
        with self.assertRaises(kth_io.KthIOError) as context:
            kth_io.fetch_https("http://example.invalid/table.txt", destination)
        self.assertEqual(context.exception.field, "url")
        self.assertFalse(destination.exists())


class KthV2RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temp = tempfile.TemporaryDirectory(prefix="b4-kth-v2-tests-")
        cls.fixture_root = Path(cls._temp.name) / "raw"
        cls.fixture = create_real_fixture(
            cls.fixture_root,
            complete=True,
            extracted=False,
            reused=True,
        )
        cls.base_evidence = Path(cls._temp.name) / "base_evidence"
        kth.generate_evidence(
            output_dir=cls.base_evidence,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
            raw_root=cls.fixture_root,
            table_path=cls.fixture_root / "00sequences.txt",
            actions=["boxing"],
            source_keys=list(SELECTED_REAL_KEYS),
            decoder=cls.new_decoder(),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temp.cleanup()

    @classmethod
    def new_decoder(cls):
        return kth_io.SyntheticFixtureDecoder(cls.fixture["specs"])

    def clone_raw(self, name: str) -> Path:
        destination = Path(self._temp.name) / name
        shutil.copytree(self.fixture_root, destination)
        return destination

    def copy_evidence(self, name: str) -> Path:
        destination = Path(self._temp.name) / name
        shutil.copytree(self.base_evidence, destination)
        return destination

    def verify(self, raw_root: Path, evidence: Path):
        return kth.verify_evidence(
            raw_root=raw_root,
            output_dir=evidence,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
            decoder=self.new_decoder(),
        )

    def rewrite_rows(self, evidence: Path, rows: list[dict]) -> None:
        (evidence / "data" / "derived" / "split.jsonl").unlink()
        write_split_manifest(rows, A4_CONFIG, evidence)

    def write_rows_raw(self, evidence: Path, rows: list[dict]) -> None:
        path = evidence / "data" / "derived" / "split.jsonl"
        path.write_text(
            "".join(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows
            ),
            encoding="utf-8",
        )

    @staticmethod
    def swap_file_bytes(left: Path, right: Path) -> None:
        left_bytes = left.read_bytes()
        right_bytes = right.read_bytes()
        left.write_bytes(right_bytes)
        right.write_bytes(left_bytes)

    def test_explicit_selection_rejections_are_before_decode(self) -> None:
        base_selection = json.loads(
            (self.base_evidence / "kth_selection.json").read_text(encoding="utf-8")
        )
        cases = {
            "absent_valid_key": base_selection["source_keys"] + ["person13_boxing_d1"],
            "duplicate_key": base_selection["source_keys"] + ["person11_boxing_d1"],
            "unknown_key": base_selection["source_keys"] + ["person99_boxing_d1"],
            "action_conflict": base_selection["source_keys"] + ["person11_walking_d1"],
            "sealed_test_person": base_selection["source_keys"] + ["person02_boxing_d1"],
            "empty": [],
            "wrong_type": "person11_boxing_d1",
        }
        for name, source_keys in cases.items():
            with self.subTest(case=name):
                evidence = self.copy_evidence(f"selection_{name}")
                selection_path = evidence / "kth_selection.json"
                selection = json.loads(selection_path.read_text(encoding="utf-8"))
                selection["source_keys"] = source_keys
                selection_path.write_text(
                    json.dumps(selection, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                decoder = self.new_decoder()
                with self.assertRaises(kth.KthError):
                    kth.verify_evidence(
                        raw_root=self.fixture_root,
                        output_dir=evidence,
                        config_path=A4_CONFIG,
                        subjects_path=SUBJECTS,
                        decoder=decoder,
                    )
                self.assertEqual(decoder.calls, [])

    def test_out_of_order_selection_passes_and_a4_row_order_still_passes(self) -> None:
        subset = kth.build_real_catalog(
            self.fixture_root,
            self.fixture["table"],
            self.fixture["partition"],
            actions=["boxing"],
            source_keys=["person11_boxing_d1", "person19_boxing_d1"],
        )
        self.assertEqual(
            [source.source_key for source in subset.sources],
            ["person11_boxing_d1", "person19_boxing_d1"],
        )
        self.assertEqual(subset.missing, ())
        self.assertTrue(kth._coverage_for_catalog(subset)["requested_source_keys_complete"])
        evidence = self.copy_evidence("selection_reordered")
        selection_path = evidence / "kth_selection.json"
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selection["source_keys"] = list(reversed(selection["source_keys"]))
        selection_path.write_text(
            json.dumps(selection, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.assertTrue(self.verify(self.fixture_root, evidence)["success"])
        evidence = self.copy_evidence("a4_reordered")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows.reverse()
        self.rewrite_rows(evidence, rows)
        self.assertTrue(self.verify(self.fixture_root, evidence)["success"])

    def test_missing_row_and_a4_metadata_tampering_are_rejected(self) -> None:
        cases = []
        evidence = self.copy_evidence("a4_missing_row")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows.pop()
        cases.append((evidence, rows))
        evidence = self.copy_evidence("a4_subject")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["subject_id"] = "person99"
        cases.append((evidence, rows))
        evidence = self.copy_evidence("a4_split")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["split"] = "dev" if rows[0]["split"] == "train" else "train"
        cases.append((evidence, rows))
        evidence = self.copy_evidence("a4_origin")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["origin"] += 1
        cases.append((evidence, rows))
        evidence = self.copy_evidence("a4_target")
        rows = read_split_manifest(A4_CONFIG, evidence)
        rows[0]["target_sha256"] = "2" * 64
        cases.append((evidence, rows))
        for index, (evidence_path, rows) in enumerate(cases):
            with self.subTest(case=index):
                self.write_rows_raw(evidence_path, rows)
                with self.assertRaises((kth.KthError, RecordError)):
                    self.verify(self.fixture_root, evidence_path)

    def test_incomplete_action_inventory_is_partial_not_success(self) -> None:
        output = Path(self._temp.name) / "partial_inventory"
        report = kth.generate_evidence(
            output_dir=output,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
            raw_root=self.fixture_root,
            table_path=self.fixture_root / "00sequences.txt",
            actions=["boxing"],
            source_keys=None,
            decoder=self.new_decoder(),
        )
        self.assertEqual(report["coverage"]["mode"], "action_inventory")
        self.assertFalse(report["coverage"]["action_inventory_complete"])
        self.assertEqual(len(report["coverage"]["missing_action_inventory_source_keys"]), 60)
        result = self.verify(self.fixture_root, output)
        self.assertFalse(result["success"])
        self.assertEqual(result["rows"], 16)
        self.assertEqual(result["coverage"]["mode"], "action_inventory")
        self.assertFalse(result["coverage"]["action_inventory_complete"])

    def test_normal_reused_and_extracted_records_both_verify(self) -> None:
        self.assertTrue(self.verify(self.fixture_root, self.base_evidence)["success"])
        candidate = Path(self._temp.name) / "extracted_true_raw"
        extracted_fixture = create_real_fixture(
            candidate,
            complete=True,
            extracted=True,
            reused=False,
        )
        output = Path(self._temp.name) / "extracted_true_evidence"
        kth.generate_evidence(
            output_dir=output,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
            raw_root=candidate,
            table_path=candidate / "00sequences.txt",
            actions=["boxing"],
            source_keys=list(SELECTED_REAL_KEYS),
            decoder=kth_io.SyntheticFixtureDecoder(extracted_fixture["specs"]),
        )
        result = kth.verify_evidence(
            raw_root=candidate,
            output_dir=output,
            config_path=A4_CONFIG,
            subjects_path=SUBJECTS,
            decoder=kth_io.SyntheticFixtureDecoder(extracted_fixture["specs"]),
        )
        self.assertTrue(result["success"])

    def test_source_identity_mutations_rejected_before_decode(self) -> None:
        def swap_sources(root: Path) -> None:
            self.swap_file_bytes(
                root / "videos" / "person11_boxing_d1_uncomp.avi",
                root / "videos" / "person19_boxing_d1_uncomp.avi",
            )

        def change_one_byte(root: Path) -> None:
            path = root / "videos" / "person12_boxing_d1_uncomp.avi"
            path.write_bytes(path.read_bytes() + b"x")

        def wrong_member_binding(root: Path) -> None:
            path = root / "kth_acquisition.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            for record in payload["extractions"][0]["extracted"]:
                if record["source_key"] == "person11_boxing_d1":
                    record["member_name"] = "person19_boxing_d1_uncomp.avi"
                    break
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        def missing_manifest(root: Path) -> None:
            (root / "kth_acquisition.json").unlink()

        def table_changed(root: Path) -> None:
            with (root / "00sequences.txt").open("ab") as handle:
                handle.write(b"\n")

        cases = {
            "source_swap": swap_sources,
            "one_byte": change_one_byte,
            "wrong_member_binding": wrong_member_binding,
            "missing_manifest": missing_manifest,
            "table_changed": table_changed,
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                raw = self.clone_raw(f"mutated_{name}")
                mutate(raw)
                output = Path(self._temp.name) / f"rejected_{name}"
                decoder = self.new_decoder()
                with self.assertRaises(kth.KthError):
                    kth.generate_evidence(
                        output_dir=output,
                        config_path=A4_CONFIG,
                        subjects_path=SUBJECTS,
                        raw_root=raw,
                        table_path=raw / "00sequences.txt",
                        actions=["boxing"],
                        source_keys=list(SELECTED_REAL_KEYS),
                        decoder=decoder,
                    )
                self.assertEqual(decoder.calls, [])
                self.assertFalse(output.exists())
                decoder = self.new_decoder()
                with self.assertRaises(kth.KthError):
                    kth.verify_evidence(
                        raw_root=raw,
                        output_dir=self.base_evidence,
                        config_path=A4_CONFIG,
                        subjects_path=SUBJECTS,
                        decoder=decoder,
                    )
                self.assertEqual(decoder.calls, [])

    def test_archive_mapping_is_trusted_before_member_open(self) -> None:
        table_text = """Training:   person11, 12, 13, 14, 15, 16, 17, 18
Validation: person19, 20, 21, 23, 24, 25, 01, 04
Test:       person22, 02, 03, 05, 06, 07, 08, 09, 10

person02_boxing_d1 frames 1-40
person11_boxing_d1 frames 1-40
"""
        table_path = Path(self._temp.name) / "mapping_table.txt"
        table_path.write_text(table_text, encoding="utf-8")
        table = kth_io.parse_sequence_table(table_path, require_complete=False)
        partition = kth.load_subject_config(SUBJECTS, table=table)
        archive = Path(self._temp.name) / "mapping_only_test_member.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("person02_boxing_d1_uncomp.avi", b"synthetic_fixture_only")

        class CountingZipFile(zipfile.ZipFile):
            open_calls: list[tuple] = []

            def open(self, *args, **kwargs):
                type(self).open_calls.append(args)
                return super().open(*args, **kwargs)

        normal_destination = Path(self._temp.name) / "mapping_normal_videos"
        swapped = dict(partition.person_to_split)
        swapped["02"], swapped["11"] = swapped["11"], swapped["02"]
        self.assertEqual(
            {split: len([p for p in swapped if swapped[p] == split]) for split in ("train", "dev", "test")},
            {"train": 8, "dev": 8, "test": 9},
        )
        swapped_destination = Path(self._temp.name) / "mapping_swapped_videos"
        CountingZipFile.open_calls = []
        with mock.patch.object(kth_io.zipfile, "ZipFile", CountingZipFile):
            normal = kth_io.extract_action_archive(
                archive,
                normal_destination,
                table,
                person_to_split=partition.person_to_split,
                actions=["boxing"],
                source_keys=None,
            )
            self.assertEqual(CountingZipFile.open_calls, [])
            with self.assertRaises(kth_io.KthIOError) as context:
                kth_io.extract_action_archive(
                    archive,
                    swapped_destination,
                    table,
                    person_to_split=swapped,
                    actions=["boxing"],
                    source_keys=None,
                )
            self.assertEqual(CountingZipFile.open_calls, [])
        self.assertEqual(context.exception.field, "people")
        self.assertEqual(len(normal["sealed_test_members"]), 1)
        self.assertEqual(sorted(path.name for path in normal_destination.iterdir()), [])
        self.assertFalse(swapped_destination.exists())


if __name__ == "__main__":
    unittest.main()
