"""Tests for temporal_review.public_components."""

import copy
import hashlib
import json
import unittest

from temporal_review.public_components import assign_components

_MOVING = "MovingMNIST"


def _digest(label):
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _unit(sample_ids):
    payload = json.dumps(
        sorted(sample_ids),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _dev_roles(dataset, units):
    ordered = sorted(
        units,
        key=lambda unit: (
            hashlib.sha256(
                f"public-v2.0|{dataset}|CR20261221A|{unit}".encode("utf-8")
            ).hexdigest(),
            unit,
        ),
    )
    middle = len(ordered) // 2
    return {
        unit: ("select" if index < middle else "assess")
        for index, unit in enumerate(ordered)
    }


def _mm_row(sample_id, split, images, trajectories):
    return {
        "sample_id": sample_id,
        "split": split,
        "parameters": {
            "source_images": [
                {"digest_sha256": _digest(label)} for label in images
            ],
            "trajectory_key": trajectories,
        },
    }


def _kth_row(sample_id, split, subject_id):
    return {
        "sample_id": sample_id,
        "split": split,
        "subject_id": subject_id,
    }


def _valid_mm_rows():
    return [
        _mm_row("s", "train", ["i1", "i2"], ["t1", "t2"]),
        _mm_row("d1", "dev", ["i3", "i4"], ["t3", "t4"]),
        _mm_row("d2", "dev", ["i5", "i6"], ["t5", "t6"]),
    ]


def _valid_kth_rows():
    return [
        _kth_row("t1", "train", "person11"),
        _kth_row("d1", "dev", "person21"),
        _kth_row("d2", "dev", "person22"),
    ]


class PublicComponentsTests(unittest.TestCase):
    def test_transitive_chain_merges_components(self):
        rows = [
            _mm_row("s1", "train", ["a", "b"], ["t1", "t2"]),
            _mm_row("s2", "train", ["c", "d"], ["t2", "t3"]),
            _mm_row("s3", "train", ["d", "e"], ["t4", "t5"]),
            _mm_row("s4", "train", ["e", "f"], ["t6", "t7"]),
            _mm_row("s5", "train", ["g", "h"], ["t8", "t9"]),
            _mm_row("d1", "dev", ["x1", "x2"], ["u1", "u2"]),
            _mm_row("d2", "dev", ["x3", "x4"], ["u3", "u4"]),
        ]
        result = assign_components(rows, _MOVING)
        chain_unit = _unit(["s1", "s2", "s3", "s4"])
        for sample_id in ("s1", "s2", "s3", "s4"):
            self.assertEqual(result[sample_id], (chain_unit, "train"))
        self.assertEqual(result["s5"], (_unit(["s5"]), "train"))
        self.assertNotEqual(chain_unit, result["s5"][0])
        self.assertEqual(len(result), len(rows))

    def test_non_ascii_ids_and_trajectory_canonical_order(self):
        rows = [
            _mm_row(
                "样本β",
                "train",
                ["图甲", "图乙"],
                [{"动作": "跳", "次数": 1}, "左"],
            ),
            _mm_row(
                "a",
                "train",
                ["图丙", "图丁"],
                [{"次数": 1, "动作": "跳"}, "右"],
            ),
            _mm_row("é", "train", ["图戊", "图己"], ["上", "下"]),
            _mm_row("开发一", "dev", ["图庚", "图辛"], ["前", "后"]),
            _mm_row("开发二", "dev", ["图壬", "图癸"], ["左二", "右二"]),
        ]
        result = assign_components(rows, _MOVING)
        shared = _unit(["a", "样本β"])
        self.assertEqual(result["样本β"], (shared, "train"))
        self.assertEqual(result["a"], (shared, "train"))
        self.assertEqual(result["é"], (_unit(["é"]), "train"))
        self.assertNotEqual(shared, _unit(["a"]))
        ascii_payload = json.dumps(
            sorted(["a", "样本β"]),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        self.assertNotEqual(
            shared,
            hashlib.sha256(ascii_payload.encode("utf-8")).hexdigest(),
        )

    def test_component_hash_uses_sorted_ids_compact_json(self):
        rows = [
            _mm_row("b", "train", ["a1", "a2"], ["p1", "p2"]),
            _mm_row("a", "train", ["a2", "a3"], ["p2", "p3"]),
            _mm_row("é", "train", ["a3", "a4"], ["p4", "p5"]),
            _mm_row("dev-一", "dev", ["d1", "d2"], ["q1", "q2"]),
            _mm_row("dev-二", "dev", ["d3", "d4"], ["q3", "q4"]),
        ]
        payload = json.dumps(
            ["a", "b", "é"],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        result = assign_components(rows, _MOVING)
        for sample_id in ("a", "b", "é"):
            self.assertEqual(result[sample_id], (expected, "train"))

    def test_reordering_and_extra_fields_do_not_change_result(self):
        rows = [
            _mm_row("s1", "train", ["img-a", "img-b"], ["tr-a", "tr-b"]),
            _mm_row("s2", "train", ["img-c", "img-d"], ["tr-b", "tr-a"]),
            _mm_row("s3", "train", ["img-e", "img-f"], ["tr-c", "tr-d"]),
            _mm_row("s4", "train", ["img-f", "img-e"], ["tr-e", "tr-f"]),
            _mm_row("d1", "dev", ["dev-a", "dev-b"], ["dtr-a", "dtr-b"]),
            _mm_row("d2", "dev", ["dev-c", "dev-d"], ["dtr-c", "dtr-d"]),
        ]
        reordered = [
            {**_mm_row("s4", "train", ["img-e", "img-f"], ["tr-f", "tr-e"]), "extra": 1},
            _mm_row("d2", "dev", ["dev-d", "dev-c"], ["dtr-d", "dtr-c"]),
            {**_mm_row("s2", "train", ["img-d", "img-c"], ["tr-a", "tr-b"]), "note": "x"},
            _mm_row("s1", "train", ["img-b", "img-a"], ["tr-b", "tr-a"]),
            _mm_row("d1", "dev", ["dev-b", "dev-a"], ["dtr-b", "dtr-a"]),
            _mm_row("s3", "train", ["img-f", "img-e"], ["tr-d", "tr-c"]),
        ]
        before_rows = copy.deepcopy(rows)
        before_reordered = copy.deepcopy(reordered)
        result = assign_components(rows, _MOVING)
        reordered_result = assign_components(reordered, _MOVING)
        self.assertEqual(result, reordered_result)
        self.assertEqual(rows, before_rows)
        self.assertEqual(reordered, before_reordered)
        self.assertEqual(result["s1"][0], result["s2"][0])
        self.assertEqual(result["s3"][0], result["s4"][0])
        self.assertNotEqual(result["s1"][0], result["s3"][0])

    def test_cross_split_duplicates_raise_value_error(self):
        cases = [
            (
                "shared image",
                [
                    _mm_row("t", "train", ["shared", "ti"], ["t1", "t2"]),
                    _mm_row("d1", "dev", ["shared", "di"], ["t3", "t4"]),
                    _mm_row("d2", "dev", ["di2", "di3"], ["t5", "t6"]),
                ],
                _MOVING,
            ),
            (
                "shared trajectory",
                [
                    _mm_row("t", "train", ["ti1", "ti2"], ["shared", "t1"]),
                    _mm_row("d1", "dev", ["di1", "di2"], ["shared", "t2"]),
                    _mm_row("d2", "dev", ["di3", "di4"], ["t3", "t4"]),
                ],
                _MOVING,
            ),
            (
                "transitive leakage",
                [
                    _mm_row("t1", "train", ["i1", "i2"], ["x1", "x2"]),
                    _mm_row("t2", "train", ["i3", "i4"], ["x2", "x3"]),
                    _mm_row("d1", "dev", ["i5", "i6"], ["x3", "x4"]),
                    _mm_row("d2", "dev", ["i7", "i8"], ["x5", "x6"]),
                ],
                _MOVING,
            ),
            (
                "KTH subject leakage",
                [
                    _kth_row("t1", "train", "person11"),
                    _kth_row("d1", "dev", "person11"),
                    _kth_row("d2", "dev", "person22"),
                ],
                "KTH",
            ),
        ]
        for label, rows, dataset in cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    assign_components(rows, dataset)

    def test_invalid_inputs_raise_value_error(self):
        def check(label, rows, dataset=_MOVING):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    assign_components(rows, dataset)

        check("bad dataset value", _valid_mm_rows(), "movingmnist")
        check("bad dataset type", _valid_mm_rows(), None)
        check("bad dataset container", _valid_mm_rows(), [_MOVING])
        check("rows not list", tuple(_valid_mm_rows()))
        check("row not dict", ["bad"])
        check("empty rows", [])

        rows = _valid_mm_rows()
        rows[0]["sample_id"] = ""
        check("empty sample_id", rows)
        rows = _valid_mm_rows()
        del rows[0]["sample_id"]
        check("missing sample_id", rows)
        rows = _valid_mm_rows()
        rows[0]["sample_id"] = 7
        check("non-string sample_id", rows)
        rows = _valid_mm_rows()
        rows[1]["sample_id"] = "s"
        check("duplicate sample_id", rows)
        rows = _valid_mm_rows()
        rows[0]["split"] = "test"
        check("bad split", rows)
        rows = _valid_mm_rows()
        del rows[0]["split"]
        check("missing split", rows)
        rows = _valid_mm_rows()
        rows[0]["split"] = 1
        check("non-string split", rows)
        rows = _valid_mm_rows()
        del rows[0]
        check("missing train split", rows)
        check("missing dev split", _valid_mm_rows()[:1])

        rows = _valid_kth_rows()
        del rows[0]["subject_id"]
        check("missing subject_id", rows, "KTH")
        rows = _valid_kth_rows()
        rows[0]["subject_id"] = ""
        check("empty subject_id", rows, "KTH")
        rows = _valid_kth_rows()
        rows[0]["subject_id"] = 3
        check("non-string subject_id", rows, "KTH")

        rows = _valid_mm_rows()
        del rows[0]["parameters"]
        check("missing parameters", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"] = []
        check("parameters not dict", rows)
        rows = _valid_mm_rows()
        del rows[0]["parameters"]["source_images"]
        check("missing source_images", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"] = {"digest_sha256": _digest("i1")}
        check("source_images not list", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"] = [
            {"digest_sha256": _digest("i1")}
        ]
        check("one source image", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"][0] = "bad"
        check("source image not dict", rows)
        rows = _valid_mm_rows()
        del rows[0]["parameters"]["source_images"][0]["digest_sha256"]
        check("missing digest", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"][0]["digest_sha256"] = "A" * 64
        check("uppercase digest", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"][0]["digest_sha256"] = "a" * 63
        check("short digest", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["source_images"][0]["digest_sha256"] = 123
        check("non-string digest", rows)
        rows = _valid_mm_rows()
        del rows[0]["parameters"]["trajectory_key"]
        check("missing trajectory_key", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["trajectory_key"] = ("a", "b")
        check("trajectory_key not list", rows)
        rows = _valid_mm_rows()
        rows[0]["parameters"]["trajectory_key"] = ["only-one"]
        check("one trajectory", rows)

        for label, bad_value in (
            ("empty string trajectory", ""),
            ("none trajectory", None),
            ("empty list trajectory", []),
            ("empty dict trajectory", {}),
            ("unencodable trajectory", object()),
            ("set trajectory", set()),
            ("nan trajectory", float("nan")),
        ):
            rows = _valid_mm_rows()
            rows[0]["parameters"]["trajectory_key"][0] = bad_value
            check(label, rows)

    def test_kth_subject_units_and_dev_roles(self):
        rows = [
            {**_kth_row("t1", "train", "person11"), "extra": "ignored"},
            _kth_row("t2", "train", "person11"),
            _kth_row("t3", "train", "person12"),
            _kth_row("d1", "dev", "person21"),
            _kth_row("d2", "dev", "person21"),
            _kth_row("d3", "dev", "person22"),
        ]
        result = assign_components(rows, "KTH")
        self.assertEqual(result["t1"], ("person11", "train"))
        self.assertEqual(result["t2"], ("person11", "train"))
        self.assertEqual(result["t3"], ("person12", "train"))
        roles = _dev_roles("KTH", ["person21", "person22"])
        self.assertEqual(result["d1"], ("person21", roles["person21"]))
        self.assertEqual(result["d2"], ("person21", roles["person21"]))
        self.assertEqual(result["d3"], ("person22", roles["person22"]))
        self.assertEqual(
            {roles["person21"], roles["person22"]},
            {"select", "assess"},
        )

    def test_dev_requires_positive_even_unit_count(self):
        def moving_rows(dev_count):
            rows = [_mm_row("train-1", "train", ["ti1", "ti2"], ["tt1", "tt2"])]
            for index in range(dev_count):
                rows.append(
                    _mm_row(
                        f"dev-{index}",
                        "dev",
                        [f"di-{index}-1", f"di-{index}-2"],
                        [f"dt-{index}-1", f"dt-{index}-2"],
                    )
                )
            return rows

        for count in (0, 1, 3):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    assign_components(moving_rows(count), _MOVING)

        result = assign_components(moving_rows(4), _MOVING)
        dev_units = [_unit([f"dev-{index}"]) for index in range(4)]
        roles = _dev_roles(_MOVING, dev_units)
        for index, unit in enumerate(dev_units):
            self.assertEqual(result[f"dev-{index}"], (unit, roles[unit]))
        self.assertEqual(
            sorted(result[f"dev-{index}"][1] for index in range(4)),
            ["assess", "assess", "select", "select"],
        )


if __name__ == "__main__":
    unittest.main()
