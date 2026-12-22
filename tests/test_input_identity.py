"""Tests for batch identity auditing."""

import copy
import json
import unittest

from temporal_review.input_identity import audit_identity

def rec(sid, role="test", w="0", t="1", f="2"):
    return {"sample_id": sid, "role": role, "whole": w * 64, "tail": t * 64, "future": f * 64}

class AuditIdentityTests(unittest.TestCase):
    def test_cross_repeats_and_components(self):
        rows = [rec("s0", w="a", t="b", f="c"), rec("s1", w="a", t="b", f="c"),
                rec("s2", w="a", t="d", f="e"), rec("s3", w="f", t="d", f="c"),
                rec("s4", w="1", t="3", f="e")]
        prior = [rec("p0", "train", "a", "b", "9"), rec("p1", "train", "a", "b", "9"),
                 rec("p2", "train", "f", "d", "9"), rec("p3", "select", "a", "d", "c"),
                 rec("p4", "select", "1", "3", "e"), rec("p5", "assess", "f", "b", "c"),
                 rec("p6", "assess", "9", "9", "9")]
        result = audit_identity([f"s{i}" for i in range(5)], rows, prior)
        self.assertEqual(result["cross"], {
            "train": {"whole": 2, "tail": 2, "future": 0},
            "select": {"whole": 2, "tail": 2, "future": 2},
            "assess": {"whole": 1, "tail": 1, "future": 1}})
        self.assertEqual(result["repeats"], {"whole": 1, "tail": 2, "future": 2})
        self.assertEqual(result["components"], [0, 0, 0, 0, 0])

    def test_transitive_chain_and_field_isolation(self):
        rows = [rec("s0", w="a", t="b", f="c"), rec("s1", w="a", t="d", f="e"),
                rec("s2", w="f", t="d", f="1"), rec("s3", w="2", t="3", f="4"),
                rec("s4", w="5", t="a", f="6"), rec("s5", w="7", t="8", f="9"),
                rec("s6", w="0", t="8", f="0")]
        result = audit_identity([f"s{i}" for i in range(7)], rows,
                                [rec("p0", "train", "a", "a", "a")])
        self.assertEqual(result["components"], [0, 0, 0, 3, 4, 5, 5])

    def test_inputs_unchanged_and_result_json_safe(self):
        expected, rows = ["s0", "s1"], [rec("s0", w="a"), rec("s1", w="a", t="c")]
        prior = [rec("p0", "assess", "a", "b", "c")]
        before = copy.deepcopy((expected, rows, prior))
        result = audit_identity(expected, rows, prior)
        self.assertEqual(repr((expected, rows, prior)), repr(before))
        self.assertEqual(result, audit_identity(expected, rows, prior))
        self.assertEqual(set(result), {"cross", "repeats", "components"})
        self.assertIsInstance(json.dumps(result, allow_nan=False), str)

    def test_rejects_bad_inputs(self):
        class SubList(list): pass
        class SubDict(dict): pass
        class SubStr(str): pass
        row, p_row = rec("s0"), rec("p0", "train")
        missing = {k: v for k, v in row.items() if k != "future"}
        cases = [
            ([], [], []), (["s0", "s1"], [row], []), (["s0"], [row, row], []), (["s0"], [dict(row, extra="x")], []),
            (["s0", "s1"], [rec("s1"), rec("s0")], []), (["s0"], [row], [rec("s0", "train")]),
            (["s0"], [row], [p_row, rec("p0", "select")]), (tuple(["s0"]), [row], []),
            (SubList(["s0"]), [row], []), (["s0"], SubList([row]), []), (["s0"], [row], SubList()),
            (["s0"], [SubDict(row)], []), ([SubStr("s0")], [row], []), (["s0"], [rec(SubStr("s0"))], []),
            (["s0"], [rec("s0", role=SubStr("test"))], []), (["s0"], [dict(row, whole=SubStr(row["whole"]))], []),
            (["s0"], [dict(row, whole="A" * 64)], []), (["s0"], [dict(row, tail="0" * 63)], []),
            (["s0"], [dict(row, future="g" * 64)], []), (["s0"], [dict(row, sample_id="")], []),
            (["s0"], [dict(row, sample_id="s 0")], []), (["s0"], [dict(row, sample_id=9)], []),
            (["s0"], [dict(row, role="train")], []), (["s0"], [row], [dict(p_row, role="test")]),
            (["s0"], [row], [dict(p_row, whole="g" * 64)]), (["s0"], [row], [dict(p_row, sample_id="s0")]),
            (["s0"], [{**missing, "renamed": row["future"]}], []), (["s0"], [[row]], [])]
        for index, args in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError) as caught:
                audit_identity(*args)
            self.assertNotIn("s0", str(caught.exception))
