#!/usr/bin/env python3
"""B6 audit unit tests and small synthetic counterexamples.

Five report tests also require the read-only datasets described in README.md.  No real Moving MNIST
author-test bytes, KTH test video, or KTH test archive member is opened.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import os
import json
import shutil
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest import mock

import audit_splits as audit

B6_DIR = Path(__file__).resolve().parent
CODE_ROOT = B6_DIR.parents[1]
B3_EVIDENCE = Path(os.environ.get("B6_MOVING_EVIDENCE", ".")).resolve()
B4_EVIDENCE = Path(os.environ.get("B6_KTH_EVIDENCE", ".")).resolve()
DATA_VARS = ("B6_MOVING_EVIDENCE", "B6_KTH_EVIDENCE", "B6_RAW_ROOT")


def real_raw_root() -> Path:
    return Path(os.environ["B6_RAW_ROOT"]).resolve()


def simulated_run_verify(command, *, label, command_display, cwd):
    return audit.VerifyResult(
        label=label,
        command_display=command_display,
        exit_code=0,
        stdout=f"SIMULATED {label} verify",
        stderr="",
        passed=True,
        simulated=True,
    )


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def quiet_main(args: list[str]) -> int:
    with contextlib.redirect_stdout(io.StringIO()):
        return audit.main(args)

KTH_FIXTURE_TEXT = """\
Training: person11 person12 person13
Validation: person19 person20
Test: person22
person11_boxing_d1\tframes\t1-74, 75-141, 142-273, 274-351
person12_boxing_d1\tframes\t1-137, 138-242, 243-380, 381-590
person19_boxing_d1\tframes\t1-108, 109-182, 183-269, 270-350
person20_boxing_d1\tframes\t1-112, 113-206, 207-300, 301-390
person13_boxing_d1\tframes\t1-105, 106-217, 218-330, 331-538
person22_boxing_d1\tframes\t1-92, 104-208, 222-302
person11_boxing_d2\tframes\t1-92, 165-216, 228-306, 390-545
"""


def zero_frames() -> array:
    return array("f", [0.0] * (audit.WINDOW_FRAMES * audit.FRAME_PIXELS))


def moving_row(
    frames: array,
    *,
    split: str = "train",
    sample_id: str = "b3-train-v000000-s1",
    sample_index: int = 0,
) -> dict:
    hashes = audit.pixel_hashes(frames)
    origin = 9
    frame_ids = list(range(origin - 9, origin + 1))
    target_ids = list(range(origin + 1, origin + 11))
    return {
        "dataset": audit.B3_DATASET,
        "split": split,
        "source_id": f"b3-{split}-source-{sample_index}",
        "group_id": f"b3-{split}-group-{sample_index}",
        "sample_id": sample_id,
        "subject_id": None,
        "pair_id": None,
        "origin": origin,
        "frame_ids": frame_ids,
        "target_ids": target_ids,
        "fps": 1.0,
        "preprocessing_version": audit.B3_PREPROCESSING_VERSION,
        "source_sha256": hashes["source_sha256"],
        "protected_tail_sha256": hashes["protected_tail_sha256"],
        "target_sha256": hashes["target_sha256"],
        "parameters": {
            "split": split,
            "sample_index": sample_index,
            "origin": origin,
            "frame_ids": frame_ids,
            "target_ids": target_ids,
            "fps": 1.0,
            "author_test_used": False,
        },
    }


def expected_rows(count: int, split: str = "train") -> list[dict]:
    return [
        {
            "sample_id": f"sample-{split}-{index}",
            "split": split,
            "parameters": {"sample_index": index},
        }
        for index in range(count)
    ]


def semantic_row(split: str, sample_id: str) -> dict:
    points_a = [[1, 2]] * 20
    points_b = [[3, 4]] * 20
    return {
        "sample_id": sample_id,
        "split": split,
        "source_sha256": "full-pixel-sha",
        "parameters": {
            "source_images": [
                {"digest_sha256": "digest-a", "indices": [1], "label": 1},
                {"digest_sha256": "digest-b", "indices": [2], "label": 2},
            ],
            "digit_labels": [1, 2],
            "trajectory": [
                {"rounded_anchor_positions": points_a},
                {"rounded_anchor_positions": points_b},
            ],
        },
    }


def selection() -> dict:
    return {
        "source_kind": "real_kth",
        "actions": ["boxing"],
        "source_keys": list(audit.KTH_SELECTED_KEYS),
    }


def fake_acquisition(
    raw: Path,
    table: audit.KthTableAudit,
    table_path: Path,
) -> dict:
    raw_archive = raw / "archives" / "boxing.zip"
    raw_archive.parent.mkdir(parents=True, exist_ok=True)
    raw_archive.write_bytes(b"0" * 10)
    videos = raw / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    record_list = []
    for key in audit.KTH_SELECTED_KEYS:
        file = table.files[key]
        content = (key + "-fake-video-bytes").encode("utf-8")
        (videos / file.filename).write_bytes(content)
        record_list.append(
            {
                "source_key": key,
                "member_name": f"person{file.person}/{file.filename}",
                "filename": file.filename,
                "split": audit.OFFICIAL_PERSON_TO_SPLIT[file.person],
                "extracted": False,
                "reused": True,
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    acquisition = {
        "schema": "kth-acquisition-v1",
        "artifacts": [
            {
                "kind": "sequence_table",
                "bytes": table_path.stat().st_size,
                "sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
            },
            {
                "kind": "action_archive",
                "action": "boxing",
                "bytes": 10,
                "sha256": "1" * 64,
                "relative_path": "boxing.zip",
            },
        ],
        "extractions": [
            {
                "action": "boxing",
                "archive_sha256": "1" * 64,
                "archive_bytes": 10,
                "selected_source_keys": list(audit.KTH_SELECTED_KEYS),
                "extracted": record_list,
                "sealed_test_members": [],
            }
        ],
        "license": "fake-test-fixture",
        "citation": "fake-test-fixture",
        "source_page": "fake-test-fixture",
    }
    (raw / "kth_acquisition.json").write_text(
        json.dumps(acquisition, ensure_ascii=False),
        encoding="utf-8",
    )
    return acquisition


class SplitSetTests(unittest.TestCase):
    def test_manifest_reorder_passes_semantics_but_changes_bytes(self) -> None:
        rows = expected_rows(2)
        actual = list(reversed(rows))
        audit.audit_expected_keys(
            actual,
            [("train", 0), ("train", 1)],
            lambda row: (row["split"], row["parameters"]["sample_index"]),
            dataset="moving_mnist",
        )
        first = "\n".join(json.dumps(row, sort_keys=True) for row in rows).encode("utf-8")
        second = "\n".join(json.dumps(row, sort_keys=True) for row in actual).encode("utf-8")
        self.assertNotEqual(hashlib.sha256(first).hexdigest(), hashlib.sha256(second).hexdigest())

    def test_drop_last_row_is_rejected_by_expected_set(self) -> None:
        rows = expected_rows(2)
        with self.assertRaises(audit.AuditFailure) as context:
            audit.audit_expected_keys(
                rows[:-1],
                [("train", 0), ("train", 1)],
                lambda row: (row["split"], row["parameters"]["sample_index"]),
                dataset="moving_mnist",
            )
        self.assertEqual(context.exception.field, "expected_set")
        self.assertEqual(context.exception.expected["missing"][0], ("train", 1))
        self.assertEqual(context.exception.actual, {"missing_count": 1, "extra_count": 0})

    def test_duplicate_sample_id_is_rejected(self) -> None:
        rows = expected_rows(2)
        rows[1]["sample_id"] = rows[0]["sample_id"]
        with self.assertRaises(audit.AuditFailure) as context:
            audit.validate_unique_sample_ids(rows, dataset="moving_mnist")
        self.assertEqual(context.exception.field, "sample_id")
        self.assertEqual(context.exception.expected, "unique across rows")
        self.assertEqual(context.exception.actual, rows[0]["sample_id"])

    def test_target_off_by_one_is_rejected_at_target_ids(self) -> None:
        frames = zero_frames()
        row = moving_row(frames)
        expected = list(row["target_ids"])
        row["target_ids"] = [value + 1 for value in expected]
        with self.assertRaises(audit.AuditFailure) as context:
            audit.validate_window_row(
                row,
                frames,
                dataset="moving_mnist",
                expected_dataset=audit.B3_DATASET,
                expected_fps=1.0,
                expected_preprocessing=audit.B3_PREPROCESSING_VERSION,
                expected_subject_null=True,
                expected_split="train",
            )
        self.assertEqual(context.exception.field, "target_ids")
        self.assertEqual(context.exception.expected, expected)
        self.assertEqual(context.exception.actual, row["target_ids"])

    def test_fake_new_ids_do_not_hide_source_and_trajectory_overlap(self) -> None:
        rows = [
            semantic_row("train", "fresh-train-id"),
            semantic_row("dev", "fresh-dev-id"),
        ]
        audit.validate_unique_sample_ids(rows, dataset="moving_mnist")
        audit.audit_expected_keys(
            rows,
            [("train", 0), ("dev", 0)],
            lambda row: (row["split"], 0),
            dataset="moving_mnist",
        )
        sets = audit.moving_semantic_sets(rows)
        self.assertEqual(sets["train"]["source_image_indices"], {1, 2})
        self.assertEqual(sets["train"]["source_image_digests"], {"digest-a", "digest-b"})
        self.assertEqual(len(sets["train"]["single_trajectories"] & sets["dev"]["single_trajectories"]), 2)
        self.assertEqual(len(sets["train"]["pair_trajectories"] & sets["dev"]["pair_trajectories"]), 1)
        self.assertEqual(len(sets["train"]["full_pixel_sha256"] & sets["dev"]["full_pixel_sha256"]), 1)
        with self.assertRaises(audit.AuditFailure) as context:
            audit.raise_if_required_intersections_nonzero(
                [
                    {
                        "key": "source_image_indices",
                        "intersection_count": len(
                            sets["train"]["source_image_indices"]
                            & sets["dev"]["source_image_indices"]
                        ),
                        "required": True,
                        "status": "REQUIRED_ZERO",
                        "conflict_example": "fresh-train-id / fresh-dev-id",
                    }
                ],
                "moving_mnist",
            )
        self.assertEqual(context.exception.field, "source_image_indices")
        self.assertEqual(context.exception.actual, 2)

    def test_source_pool_ownership_rule_is_reproducible(self) -> None:
        seen = set()
        for index in range(200):
            digest = hashlib.sha256(str(index).encode("utf-8")).hexdigest()
            split = audit.moving_source_split_for_digest(digest)
            bucket = hashlib.sha256(
                f"{audit.B3_SOURCE_POOL_PROTOCOL}|source-pool|{digest}".encode("utf-8")
            ).digest()[0] % 5
            self.assertEqual(split, "dev" if bucket == 0 else "train")
            seen.add(split)
        self.assertEqual(seen, {"train", "dev"})

    def test_required_nonzero_intersection_fails_audit(self) -> None:
        intersections = [
            {
                "key": "unordered_two_trajectory",
                "intersection_count": 1,
                "status": "REQUIRED_ZERO",
                "required": True,
                "conflict_example": "source-image/trajectory duplicate",
            }
        ]
        with self.assertRaises(audit.AuditFailure) as context:
            audit.raise_if_required_intersections_nonzero(intersections, "moving_mnist")
        self.assertEqual(context.exception.field, "unordered_two_trajectory")
        self.assertEqual(context.exception.expected, 0)
        self.assertEqual(context.exception.actual, 1)


class KthSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.table = audit.parse_kth_table_text(KTH_FIXTURE_TEXT, require_complete=False)
        self.valid = selection()

    def test_four_source_selection_is_accepted(self) -> None:
        audit.validate_kth_selection(self.valid, self.table)

    def test_missing_explicit_selection_is_rejected(self) -> None:
        bad = dict(self.valid, source_keys=list(audit.KTH_SELECTED_KEYS[:-1]))
        with self.assertRaises(audit.AuditFailure) as context:
            audit.validate_kth_selection(bad, self.table)
        self.assertEqual(context.exception.field, "source_keys")
        self.assertEqual(context.exception.expected, sorted(audit.KTH_SELECTED_KEYS))
        self.assertEqual(context.exception.actual, sorted(bad["source_keys"]))

    def test_sealed_person_is_rejected_without_any_source_read(self) -> None:
        bad = dict(self.valid, source_keys=list(audit.KTH_SELECTED_KEYS) + ["person22_boxing_d1"])
        with mock.patch.object(
            audit,
            "sha256_file",
            side_effect=AssertionError("source read/decode must not occur"),
        ):
            with self.assertRaises(audit.AuditFailure) as context:
                audit.validate_kth_selection(bad, self.table)
        self.assertEqual(context.exception.field, "person")
        self.assertEqual(context.exception.expected, "train/dev person")
        self.assertEqual(context.exception.actual, "22")
        self.assertIn("sealed-test person", context.exception.message)

    def test_wrong_person_is_rejected(self) -> None:
        bad = dict(self.valid, source_keys=["person13_boxing_d1", "person12_boxing_d1", "person19_boxing_d1", "person20_boxing_d1"])
        with self.assertRaises(audit.AuditFailure) as context:
            audit.validate_kth_selection(bad, self.table)
        self.assertEqual(context.exception.field, "person")
        self.assertEqual(context.exception.actual, "13")

    def test_wrong_action_or_scenario_is_rejected(self) -> None:
        bad = dict(self.valid, source_keys=["person11_boxing_d2", "person12_boxing_d1", "person19_boxing_d1", "person20_boxing_d1"])
        with self.assertRaises(audit.AuditFailure) as context:
            audit.validate_kth_selection(bad, self.table)
        self.assertEqual(context.exception.field, "action/scenario")
        self.assertEqual(context.exception.actual, ("boxing", "d2"))


class B6V2CoverageStateTests(unittest.TestCase):
    def test_five_unrecorded_empty_zip_files_do_not_count_as_acquired(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive_dir = Path(directory) / "archives"
            archive_dir.mkdir()
            (archive_dir / "boxing.zip").write_bytes(b"0" * 10)
            for action in audit.KTH_ACTIONS:
                if action != "boxing":
                    (archive_dir / f"{action}.zip").write_bytes(b"")
            records = [
                {
                    "kind": "action_archive",
                    "action": "boxing",
                    "bytes": 10,
                    "sha256": "1" * 64,
                }
            ]
            inventory = audit.derive_action_archive_inventory(
                archive_dir,
                records,
                dataset="kth",
            )
        self.assertEqual(inventory["expected"], 6)
        self.assertEqual(inventory["acquisition_record_count"], 1)
        self.assertEqual(inventory["directory_present_expected_count"], 6)
        self.assertEqual(inventory["acquired_count"], 1)
        self.assertEqual(inventory["missing_count"], 5)
        self.assertEqual(inventory["content_verified_count"], 0)
        self.assertFalse(inventory["complete"])
        self.assertFalse(inventory["content_verified"])
        self.assertEqual(len(inventory["anomalies"]), 5)
        boxing = next(item for item in inventory["archives"] if item["action"] == "boxing")
        self.assertTrue(boxing["acquired"])
        self.assertFalse(boxing["content_verified"])
        for item in inventory["archives"]:
            if item["action"] != "boxing":
                self.assertFalse(item["acquired"])
                self.assertEqual(item["state"], "unrecorded_archive_file_not_acquired")

    def test_author_state_distinguishes_absent_partial_size_change_and_unverified_final(self) -> None:
        author = {
            "role": "author_test_only",
            "status": "not_acquired",
            "expected_bytes": 819200096,
            "sha256": None,
            "partial": {"bytes": 2097152},
            "license": "not verified",
        }
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            missing = audit.derive_author_test_state(raw, author)
            self.assertFalse(missing["current"]["partial_path_present"])
            self.assertFalse(missing["current"]["final_path_present"])
            self.assertEqual(missing["partial_manifest_bytes"], 2097152)
            self.assertEqual(missing["state"], "partial_missing_conflict")
            self.assertIn(
                "partial_missing_vs_manifest",
                [item["code"] for item in missing["conflicts"]],
            )
            self.assertFalse(missing["author_test_complete"])
            self.assertFalse(missing["sealed_established"])
            self.assertFalse(missing["content_verified"])
            (raw / "mnist_test_seq.npy.part").write_bytes(b"x" * 10)
            changed = audit.derive_author_test_state(raw, author)
            self.assertEqual(changed["current"]["partial_bytes"], 10)
            self.assertEqual(changed["state"], "partial_size_conflict")
            self.assertIn(
                "partial_size_mismatch_vs_manifest",
                [item["code"] for item in changed["conflicts"]],
            )
            self.assertFalse(changed["author_test_complete"])
            (raw / "mnist_test_seq.npy.part").unlink()
            (raw / "mnist_test_seq.npy").write_bytes(b"x" * 10)
            final = audit.derive_author_test_state(raw, author)
            self.assertTrue(final["current"]["final_path_present"])
            self.assertEqual(final["state"], "unverified_final_present")
            self.assertIn(
                "unverified_final_present",
                [item["code"] for item in final["conflicts"]],
            )
            self.assertFalse(final["author_test_complete"])
            self.assertFalse(final["sealed_established"])
            self.assertFalse(final["content_verified"])


class B6V2FinalDiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [key for key in DATA_VARS if not os.environ.get(key)]
        if len(missing) == len(DATA_VARS):
            raise unittest.SkipTest("Set the B6 data paths to run the five integration tests")
        if missing:
            raise ValueError("Missing B6 paths: " + ", ".join(missing))
        for key in DATA_VARS:
            if not Path(os.environ[key]).is_dir():
                raise ValueError(f"{key} must refer to an existing directory")


    def test_missing_kth_selection_preserves_moving_and_both_verify_states(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            kth_evidence = Path(directory) / "kth-evidence"
            kth_evidence.mkdir()
            output = Path(directory) / "out"
            with mock.patch.object(audit, "run_verify", side_effect=simulated_run_verify):
                code = quiet_main(
                    [
                        "--code-root", str(CODE_ROOT),
                        "--raw-root", str(real_raw_root()),
                        "--moving-mnist-evidence", str(B3_EVIDENCE),
                        "--kth-evidence", str(kth_evidence),
                        "--output", str(output),
                        "--verify-python", "simulated-interpreter",
                    ]
                )
            self.assertEqual(code, 1)
            report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(report["datasets"]["moving_mnist"])
            self.assertIsNone(report["datasets"]["kth"])
            self.assertEqual(report["datasets"]["moving_mnist"]["sample_audit"]["actual_rows"], 16)
            self.assertTrue(report["verify"]["moving_mnist"]["simulated"])
            self.assertTrue(report["verify"]["kth"]["simulated"])
            failure = next(item for item in report["failures"] if item["dataset"] == "kth")
            self.assertEqual(failure["file"], "evidence/kth_selection.json")
            self.assertEqual(failure["field"], "selection")
            self.assertEqual(failure["exception_type"], "FileNotFoundError")
            self.assertTrue((output / "audit_summary.md").is_file())
            self.assertTrue((output / "moving_mnist_sample_index.csv").is_file())
            self.assertTrue((output / "split_audit.csv").is_file())
            self.assertTrue((output / "intersections.csv").is_file())
            self.assertFalse((output / "kth_sample_index.csv").exists())
            summary = (output / "audit_summary.md").read_text(encoding="utf-8")
            self.assertIn("KTH audit did not complete", summary)
            self.assertIn("evidence/kth_selection.json", summary)

    def test_invalid_moving_split_json_preserves_kth_and_keeps_line_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            moving_evidence = Path(directory) / "moving-evidence"
            split_path = moving_evidence / "data" / "derived" / "split.jsonl"
            split_path.parent.mkdir(parents=True)
            split_path.write_text("{not valid json}\n", encoding="utf-8")
            output = Path(directory) / "out"
            with mock.patch.object(audit, "run_verify", side_effect=simulated_run_verify):
                code = quiet_main(
                    [
                        "--code-root", str(CODE_ROOT),
                        "--raw-root", str(real_raw_root()),
                        "--moving-mnist-evidence", str(moving_evidence),
                        "--kth-evidence", str(B4_EVIDENCE),
                        "--output", str(output),
                        "--verify-python", "simulated-interpreter",
                    ]
                )
            self.assertEqual(code, 1)
            report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
            self.assertIsNone(report["datasets"]["moving_mnist"])
            self.assertIsNotNone(report["datasets"]["kth"])
            self.assertEqual(report["datasets"]["kth"]["sample_audit"]["actual_rows"], 75)
            failure = next(item for item in report["failures"] if item["dataset"] == "moving_mnist")
            self.assertEqual(failure["file"], "evidence/data/derived/split.jsonl")
            self.assertEqual(failure["field"], "split")
            self.assertEqual(failure["line"], 1)
            self.assertEqual(failure["exception_type"], "JSONDecodeError")
            self.assertTrue(report["verify"]["moving_mnist"]["simulated"])
            self.assertTrue(report["verify"]["kth"]["simulated"])
            self.assertTrue((output / "kth_sample_index.csv").is_file())
            self.assertFalse((output / "moving_mnist_sample_index.csv").exists())
            summary = (output / "audit_summary.md").read_text(encoding="utf-8")
            self.assertIn("Moving MNIST audit did not complete", summary)
            self.assertIn("evidence/data/derived/split.jsonl", summary)

    def test_author_absent_part_is_reported_without_stale_2mib_current_csv_claim(self) -> None:
        raw_source = real_raw_root() / "moving_mnist"
        with tempfile.TemporaryDirectory() as directory:
            raw_root = Path(directory) / "raw"
            moving = raw_root / "moving_mnist"
            (moving / "mnist").mkdir(parents=True)
            for name in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"):
                shutil.copy2(raw_source / "mnist" / name, moving / "mnist" / name)
            shutil.copy2(raw_source / "raw_manifest.json", moving / "raw_manifest.json")

            def fail_kth(**kwargs):
                raise audit.AuditFailure(
                    "kth",
                    "test",
                    "simulated_kth_failure",
                    None,
                    None,
                    "simulated KTH failure for isolated moving-MNIST output check",
                    file="evidence/kth_selection.json",
                )

            output = Path(directory) / "out"
            with mock.patch.object(audit, "run_verify", side_effect=simulated_run_verify), mock.patch.object(
                audit, "audit_kth", side_effect=fail_kth
            ):
                code = quiet_main(
                    [
                        "--code-root", str(CODE_ROOT),
                        "--raw-root", str(raw_root),
                        "--moving-mnist-evidence", str(B3_EVIDENCE),
                        "--kth-evidence", str(B4_EVIDENCE),
                        "--output", str(output),
                        "--verify-python", "simulated-interpreter",
                    ]
                )
            self.assertEqual(code, 1)
            coverage = read_csv_rows(output / "coverage.csv")
            author_row = next(row for row in coverage if row["scope"] == "author standard test")
            self.assertIn("state=partial_missing_conflict", author_row["note"])
            self.assertIn("current_partial_bytes=None", author_row["note"])
            self.assertIn("historical_partial_bytes=2097152", author_row["note"])
            self.assertIn("conflicts=partial_missing_vs_manifest", author_row["note"])
            self.assertNotIn("current_partial_bytes=2097152", author_row["note"])
            byte_row = next(row for row in coverage if row["scope"] == "author partial bytes vs historical manifest")
            self.assertEqual(byte_row["expected"], "2097152")
            self.assertEqual(byte_row["actual"], "")
            self.assertEqual(byte_row["complete"], "False")
            test_rows = read_csv_rows(output / "test_access.csv")
            part_row = next(row for row in test_rows if row["content"] == "author test .part")
            self.assertEqual(part_row["status"], "ABSENT_VS_MANIFEST")
            self.assertIn("current partial_present=False", part_row["note"])
            split_rows = read_csv_rows(output / "split_audit.csv")
            presence = next(row for row in split_rows if row["level"] == "author_test_partial_presence")
            self.assertEqual(presence["status"], "CONFLICT")
            self.assertEqual(presence["actual"], "0")
            byte_split = next(row for row in split_rows if row["level"] == "author_test_partial_bytes")
            self.assertEqual(byte_split["actual"], "")
            self.assertEqual(byte_split["status"], "CONFLICT")
            report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
            author = report["datasets"]["moving_mnist"]["author_record"]
            self.assertFalse(author["current"]["partial_path_present"])
            self.assertEqual(author["state"], "partial_missing_conflict")
            self.assertIn("partial_missing_vs_manifest", [item["code"] for item in author["conflicts"]])
            self.assertFalse(author["author_test_complete"])
            self.assertFalse(author["sealed_established"])

    def test_required_nonzero_intersection_is_retained_in_final_disk_report(self) -> None:
        modules = audit.load_code_modules(CODE_ROOT)
        raw = real_raw_root()
        moving = audit.audit_moving_mnist(
            modules=modules,
            raw_base=raw,
            evidence_dir=B3_EVIDENCE,
            verify=None,
        )
        kth = audit.audit_kth(
            modules=modules,
            raw_base=raw,
            evidence_dir=B4_EVIDENCE,
            verify=None,
            config_path=CODE_ROOT / "configs" / "kth_subjects.json",
        )
        fixture_rows = [
            semantic_row("train", "fresh-train-id"),
            semantic_row("dev", "fresh-dev-id"),
        ]
        sets = audit.moving_semantic_sets(fixture_rows)
        maps = audit._moving_conflict_maps(fixture_rows)
        common = sets["train"]["source_image_digests"] & sets["dev"]["source_image_digests"]
        self.assertEqual(len(common), 2)
        value = sorted(common)[0]
        conflict = audit._intersection_conflict(
            value,
            maps["train"].get("used_source_image_digests", {}).get(value, []),
            maps["dev"].get("used_source_image_digests", {}).get(value, []),
        )
        self.assertIn("fresh-train-id", conflict["left_samples"])
        self.assertIn("fresh-dev-id", conflict["right_samples"])
        injected = {
            "dataset": "moving_mnist",
            "key": "used_source_image_digest",
            "left_split": "train",
            "right_split": "dev",
            "left_count": len(sets["train"]["source_image_digests"]),
            "right_count": len(sets["dev"]["source_image_digests"]),
            "intersection_count": len(common),
            "status": "REQUIRED_ZERO",
            "required": True,
            "conflict_example": audit._conflict_example_text(conflict),
            "conflict": conflict,
            "note": "synthetic same-source injection at the summary layer",
        }
        moving["intersections"] = [
            row for row in moving["intersections"]
            if row.get("key") != "used_source_image_digest"
        ] + [injected]
        failure = audit.AuditFailure(
            "moving_mnist",
            "required_intersection",
            "used_source_image_digest",
            0,
            len(common),
            "synthetic required intersection",
            exception_type="RequiredIntersectionError",
        ).as_dict()
        moving["required_intersection_failures"] = list(
            moving.get("required_intersection_failures", [])
        ) + [failure]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            with mock.patch.object(audit, "run_verify", side_effect=simulated_run_verify), mock.patch.object(
                audit, "audit_moving_mnist", return_value=moving
            ), mock.patch.object(audit, "audit_kth", return_value=kth):
                code = quiet_main(
                    [
                        "--code-root", str(CODE_ROOT),
                        "--raw-root", str(raw),
                        "--moving-mnist-evidence", str(B3_EVIDENCE),
                        "--kth-evidence", str(B4_EVIDENCE),
                        "--output", str(output),
                        "--verify-python", "simulated-interpreter",
                    ]
                )
            self.assertEqual(code, 1)
            intersection_rows = read_csv_rows(output / "intersections.csv")
            self.assertNotIn("conflict", intersection_rows[0])
            injected_csv = next(row for row in intersection_rows if row["key"] == "used_source_image_digest")
            self.assertEqual(injected_csv["required"], "True")
            self.assertEqual(injected_csv["intersection_count"], "2")
            self.assertIn("fresh-train-id", injected_csv["conflict_example"])
            self.assertIn("fresh-dev-id", injected_csv["conflict_example"])
            report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
            self.assertFalse(report["conclusion"]["engineering_sample_audit_passed"])
            required = next(
                item for item in report["required_intersection_failures"]
                if item["key"] == "used_source_image_digest"
            )
            self.assertEqual(required["intersection_count"], 2)
            self.assertEqual(required["conflict"]["left_samples"], ["fresh-train-id"])
            self.assertEqual(required["conflict"]["right_samples"], ["fresh-dev-id"])
            self.assertIsNotNone(report["datasets"]["moving_mnist"])
            self.assertIsNotNone(report["datasets"]["kth"])
            moving_required = report["datasets"]["moving_mnist"]["required_intersection_failures"]
            self.assertTrue(any(item["field"] == "used_source_image_digest" for item in moving_required))
            # The allowed single-digit label-category diagnostic remains non-required.
            diagnostic = next(
                row for row in report["datasets"]["moving_mnist"]["intersections"]
                if row["key"] == "single_digit_label_category"
            )
            self.assertFalse(diagnostic["required"])
            summary = (output / "audit_summary.md").read_text(encoding="utf-8")
            self.assertIn("Required-zero failures in this run", summary)
            self.assertIn("fresh-train-id", summary)

    def test_verify_launch_failure_keeps_data_reports(self) -> None:
        raw = real_raw_root()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"

            def mixed_verify(command, *, label, command_display, cwd):
                if label == "moving_mnist":
                    return audit.VerifyResult(
                        label=label,
                        command_display=command_display,
                        exit_code=None,
                        stdout="",
                        stderr="",
                        passed=False,
                        simulated=True,
                        launch_error="simulated OSError: cannot spawn verify interpreter",
                    )
                return simulated_run_verify(command, label=label, command_display=command_display, cwd=cwd)

            with mock.patch.object(audit, "run_verify", side_effect=mixed_verify):
                code = quiet_main(
                    [
                        "--code-root", str(CODE_ROOT),
                        "--raw-root", str(raw),
                        "--moving-mnist-evidence", str(B3_EVIDENCE),
                        "--kth-evidence", str(B4_EVIDENCE),
                        "--output", str(output),
                        "--verify-python", "simulated-interpreter",
                    ]
                )
            self.assertEqual(code, 1)
            report = json.loads((output / "audit_report.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(report["datasets"]["moving_mnist"])
            self.assertIsNotNone(report["datasets"]["kth"])
            self.assertIsNone(report["verify"]["moving_mnist"]["exit_code"])
            self.assertTrue(report["verify"]["moving_mnist"]["simulated"])
            self.assertIn("simulated OSError", report["verify"]["moving_mnist"]["launch_error"])
            self.assertTrue(any(
                item["dataset"] == "moving_mnist" and item["check"] == "verify"
                for item in report["failures"]
            ))
            self.assertIn("LAUNCH_ERROR", (output / "verify_moving_mnist.log").read_text(encoding="utf-8"))
            self.assertIn("## KTH", (output / "audit_summary.md").read_text(encoding="utf-8"))


class VerifierLaunchTests(unittest.TestCase):
    def test_run_verify_launch_error_is_structured(self) -> None:
        with mock.patch.object(audit.subprocess, "run", side_effect=OSError("simulated spawn failure")):
            result = audit.run_verify(
                ["not-a-real-interpreter", "-c", "pass"],
                label="simulated",
                command_display="simulated command",
                cwd=B6_DIR,
            )
        self.assertFalse(result.passed)
        self.assertIsNone(result.exit_code)
        self.assertFalse(result.simulated)
        self.assertIn("simulated spawn failure", result.launch_error or "")
        self.assertEqual(result.as_dict()["execution"], "real")

class KthTableAndAcquisitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.table = audit.parse_kth_table_text(KTH_FIXTURE_TEXT, require_complete=False)

    def test_fixture_window_counts_match_engineering_reference(self) -> None:
        windows = audit.selected_source_windows(self.table)
        self.assertEqual(
            {key: len(value) for key, value in windows.items()},
            {
                "person11_boxing_d1": 15,
                "person12_boxing_d1": 27,
                "person19_boxing_d1": 16,
                "person20_boxing_d1": 17,
            },
        )
        self.assertEqual(sum(len(value) for value in windows.values()), 75)
        self.assertEqual(
            sum(len(file.segments) for file in self.table.files.values() if file.source_key in audit.KTH_SELECTED_KEYS),
            16,
        )
        self.assertFalse(
            any(
                issue.get("source_key") in set(audit.KTH_SELECTED_KEYS)
                for issue in self.table.issues
            )
        )

    def test_swapped_current_source_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "kth"
            raw.mkdir()
            table_path = raw / "00sequences.txt"
            table_path.write_text(KTH_FIXTURE_TEXT, encoding="utf-8")
            table = audit.parse_kth_table_text(KTH_FIXTURE_TEXT, require_complete=False)
            fake_acquisition(raw, table, table_path)
            videos = raw / "videos"
            first = videos / table.files["person11_boxing_d1"].filename
            second = videos / table.files["person12_boxing_d1"].filename
            first_bytes = first.read_bytes()
            second_bytes = second.read_bytes()
            first.write_bytes(second_bytes)
            second.write_bytes(first_bytes)
            with self.assertRaises(audit.AuditFailure) as context:
                audit.validate_kth_acquisition(
                    raw_base=Path(directory),
                    table=table,
                    selection=selection(),
                )
            self.assertEqual(context.exception.field, "person11_boxing_d1.length_sha256")
            self.assertIn("current AVI", context.exception.message)
            self.assertIn("source_identity", context.exception.check)


if __name__ == "__main__":
    unittest.main(verbosity=2)
