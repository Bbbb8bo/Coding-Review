"""Artificial fixtures only. Do not consult a benchmark or historical file."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import struct
import tempfile
import unittest

import numpy as np

from temporal_review import input_audit as audit
from temporal_review.kth import preprocess_gray_frame


def code(n):
    return hashlib.sha256(str(n).encode()).hexdigest()


class InputAuditTest(unittest.TestCase):
    def test_bytes_and_slices(self):
        x = np.random.default_rng(7).random((20, 1, 64, 64), dtype=np.float32)
        result = audit.identity("i", x)
        for key, view in (("whole", x), ("tail", x[-12:-10]), ("future", x[-10:])):
            raw = view.astype("<f4").tobytes()
            self.assertEqual(result[key], hashlib.sha256(raw).hexdigest())
        for other in (x[:-1], x.astype("f8"), x + 2, x * float("nan")):
            with self.assertRaises(ValueError):
                audit.identity("i", other)

    def test_moving_layout(self):
        frames = np.arange(20 * 3 * 64 * 64, dtype="uint8").reshape(20, 3, 64, 64)
        frames[:, :, 1, 1] = np.arange(60).reshape(20, 3)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.npy"
            np.save(p, frames)
            got = list(audit.moving_rows(p, 3))
            self.assertEqual(len(got), 3)
            self.assertEqual(got[2], audit.identity("author-00002", frames[:, 2, None].astype("f4") / 255))
            with p.open("ab") as f:
                f.write(b"\x00")
            with self.assertRaises(ValueError):
                list(audit.moving_rows(p, 3))
            for payload in (frames.swapaxes(0, 1), frames.astype("f4"), frames[:, :-1], frames[:-1]):
                np.save(p, payload)
                with self.assertRaises(ValueError):
                    list(audit.moving_rows(p, 3))

    def test_area(self):
        for raw in (bytes(19200), bytes([255])*19200, np.random.default_rng(8).bytes(19200)):
            result = audit.gray(raw)
            self.assertEqual(result.tobytes(), preprocess_gray_frame(raw).tobytes())
            self.assertFalse(result[:, :8].any() or result[:, -8:].any())

    def test_hold_priority(self):
        one = dict(sample_id="a", unit="p", role="test", whole=code(1), tail=code(2), future=code(3))
        two = dict(one, sample_id="b", whole=code(4), future=code(5))
        ids = ["a", "b"]
        result = audit.evidence(ids, [one, two], [], by_person=True)
        self.assertEqual(result["flags"], [])
        self.assertEqual(result["components"], [0, 0])
        two["unit"] = "q"
        prior = {k: v for k, v in one.items() if k != "unit"}
        prior.update(role="assess", sample_id="c")
        result = audit.evidence(ids, [one, two], [prior], by_person=True)
        self.assertEqual(result["flags"], ["historical_overlap", "different_subjects_tail"])
        two["whole"] = one["whole"]
        self.assertIn("duplicate_window", audit.evidence(ids, [one, two], [], by_person=False)["flags"])

    def test_source_and_segment(self):
        keys = sorted(audit.keys("test"))
        self.assertEqual(len(keys), 216)
        self.assertEqual(len({audit.subject(k) for k in keys}), 9)
        sources = [dict(source=k, unit=audit.subject(k), file_sha=code(k),
                        segments=[dict(digest=code(k+"x"))]) for k in keys]
        prior = dict(train=dict(source=set(), unit=set(), file=set(), segment={code(0)}))
        self.assertFalse(audit.source_checks(sources, prior)["flags"])
        sources[0]["segments"][0]["digest"] = code(0)
        sources[-1]["segments"][0]["digest"] = code(0)
        sources[0]["file_sha"] = sources[-1]["file_sha"]
        self.assertCountEqual(audit.source_checks(sources, prior)["flags"],
                              ["different_subjects_segment", "identical_media", "train_segment"])

    def test_segment_remainder(self):
        n = 24
        raw = bytearray(100)
        raw[0:4], raw[8:16], raw[20:28] = b"RIFF", b"AVI LIST", b"hdrlavih"
        struct.pack_into("<10I", raw, 32, 40000, 0, 0, 0, n, 0, 0, 0, 160, 120)
        src = SimpleNamespace(source_key="person02_boxing_d1", action="boxing", missing_media=False)
        src.segments = [SimpleNamespace(start_0=1, start_1=2, end_1=23, end_0_exclusive=23, segment_index=0)]
        info = SimpleNamespace(width=160, height=120, fps=25, frame_count=n, decoder_version="artificial")
        frames = [bytes([i])*19200 for i in range(n)]
        x = audit.process_clip(src, raw, info, frames)
        frames[22] = bytes([200])*19200
        y = audit.process_clip(src, raw, info, frames)
        self.assertEqual(x["windows"], y["windows"])
        self.assertEqual(x["windows"][0]["origin"], 10)
        self.assertNotEqual(x["segments"], y["segments"])
        src.segments[0].end_1 = 25
        with self.assertRaises(ValueError):
            audit.process_clip(src, raw, info, frames)
