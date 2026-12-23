"""No archive, external executable, model or images required."""
import hashlib
import unittest
from dataclasses import replace

from temporal_review.ucf_eligibility import KEYS, Pick, audit, timeline
from temporal_review.ucf_engineering import Member


def sample():
    picks, rows = [], []
    for g, role in enumerate(["train", "selection", "evaluation", "evaluation", "engineering"], 1):
        name = f"UCF-101/Test/v_Test_g{g:02d}_c01.avi"
        unit = Member(name, g*100, 50, 41, 45, f"{g:08x}", 51)
        picks.append(Pick("Test", g, role, unit))
        row = dict(name=name, role=role, crc=unit.crc, eligible=True, declared=25,
                   decoded=25, lo=2, gaps=[], fps="25/1")
        row.update({k: hashlib.sha256((name+k).encode()).hexdigest() for k in KEYS})
        rows.append(row)
    return picks, rows


def gap(row):
    for k in KEYS[1:]:
        del row[k]
    del row["lo"]
    row.update(eligible=False, decoded=24, gaps=[[3, 2]], reason="source_pts_gap")


class TimelineChecks(unittest.TestCase):
    def test_shifted_clock(self):
        self.assertEqual(timeline(22, list(range(2, 24))), [])

    def test_early_gap_also_excludes(self):
        self.assertEqual(timeline(40, [0]+list(range(2, 40))), [[1, 2]])

    def test_multiple_gaps(self):
        self.assertEqual(timeline(40, [2, 3, 5]+list(range(9,42))), [[2, 2], [3, 4]])

    def test_time_failures_require_review(self):
        for ticks in [[], list(range(19)), [0]+list(range(20)), [1, 0]+list(range(2, 20)),
                      [False]+list(range(1, 20)), list(range(19))+[20]]:
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                timeline(20, ticks)


class Eligibility(unittest.TestCase):
    def test_exact_coverage(self):
        p, r = sample()
        self.assertEqual(audit(p, r), audit(p, reversed(r)))
        self.assertEqual(audit(p, r)["status"], "eligible")

    def test_preserve_all_failure_denominators(self):
        p, r = sample()
        gap(r[4])
        s = audit(p, r)
        self.assertEqual(s["status"], "eligible")
        self.assertIn(["Test", "engineering", 1, 0], s["counts"])
        gap(r[2])
        s = audit(p, r)
        self.assertIn(["Test", "evaluation", 2, 1], s["counts"])
        self.assertEqual(s["status"], "descriptive_only")
        gap(r[3])
        self.assertEqual(audit(p, r)["status"], "hold_missing")

    def test_no_selection(self):
        p, r = sample()
        gap(r[1])
        self.assertEqual(audit(p, r)["missing"], [("Test", "selection")])

    def test_full_sequence_or_one_fragment_duplicate(self):
        for k in KEYS:
            p, r = sample()
            r[2][k] = r[0][k]
            self.assertEqual(audit(p, r)["status"], "hold_overlap")

    def test_history_can_match_target_of_another_group(self):
        p, r = sample()
        r[2]["hist_sha"] = r[0]["future_sha"]
        self.assertEqual(audit(p, r)["status"], "hold_overlap")

    def test_identical_file_in_rejected_engineering(self):
        p, r = sample()
        gap(r[4])
        r[4]["avi_sha"] = r[1]["avi_sha"]
        self.assertEqual(audit(p, r)["status"], "hold_overlap")

    def test_invalid_records_fail_closed(self):
        for field, value in (("lo", 3), ("eligible", 1), ("role", "evaluation"),
                             ("decoded", 24), ("fps", "30/1"), ("crc", "00000002"),
                             ("hist_sha", "bad")):
            p, r = sample()
            r[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit(p, r)

    def test_cannot_call_a_software_failure_a_source_gap(self):
        p, r = sample()
        gap(r[0])
        for edit in [dict(reason="decoder_failure"), dict(gaps=[]), dict(gaps=[[2, 3]]),
                     dict(gaps=[[24, 2]]), dict(gaps=[[2, 2], [2, 2]], decoded=23)]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                audit(p, [{**r[0], **edit}, *r[1:]])

    def test_cannot_pad_roster_or_rebind_names(self):
        p, r = sample()
        for records in [r[:-1], [r[0]]+r[:-1], r+r]:
            with self.assertRaises(ValueError):
                audit(p, records)
        with self.assertRaises(ValueError):
            audit([*p[:-1], replace(p[-1], member=p[0].member)], r)
