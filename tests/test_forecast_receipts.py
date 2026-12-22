"""Artificial export tests. No network, files, weights or video inputs."""

import hashlib
import json
import unittest

import numpy as np

from temporal_review.forecast_receipts import verify_forecasts


def wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


class ForecastReceipts(unittest.TestCase):
    def setUp(self):
        self.sizes = {"MovingMNIST": 16, "KTH": 8}
        channels = ["short", "long", "shuffle1", "shuffle2", "shuffle3", "shuffle4", "shuffle5", "reverse", "fill"]
        self.plan = {"channels": channels, "groups": {}, "weights": {}}
        self.cols = {}
        bindings = {}
        for ds, n in self.sizes.items():
            self.plan["groups"][ds] = {"ids": [ds[0] + str(j).zfill(5) for j in range(n)]}
            bindings[ds] = {}
            for model in ("convlstm", "simvp_lite_v1"):
                for seed in range(2024, 2027):
                    pair = f"{ds}_{model}_{seed}"
                    for window in (2, 10):
                        tag = f"{pair}-{window}"
                        spec = dict(dataset=ds, family=model, seed=seed, window=window)
                        self.plan["weights"][tag] = dict(spec=spec, checkpoint=sha(tag.encode()))
                    for i, channel in enumerate(channels):
                        key = pair + "-" + channel
                        bindings[ds][key] = sha((pair + ("-10" if i else "-2")).encode())
                        v = np.empty((n, 10, 3), dtype="<f8")
                        v[:] = (0.05, 0.2, 0.9)
                        v[:, :, 2] -= np.arange(n)[:, None] * 0.01
                        self.cols[key] = v
        self.data = wire(self.plan)
        self.digest = sha(self.data)
        self.lines = []
        for ds, cols in bindings.items():
            for start in range(0, self.sizes[ds], 8):
                for key, checkpoint in cols.items():
                    for index in range(start, start + 8):
                        sid = self.plan["groups"][ds]["ids"][index]
                        prefix = wire([self.digest, key, sid, checkpoint])
                        self.lines.append(wire([key, sid, sha(prefix + self.cols[key][index].tobytes())]))

    def check_export(self):
        return verify_forecasts(self.data, self.digest, self.sizes, self.cols, iter(self.lines))

    def test_all_models_and_batches(self):
        self.assertEqual(self.check_export(), 24 * 54)

    def test_wrong_external_digest(self):
        self.data += b" "
        with self.assertRaisesRegex(ValueError, "schedule digest"):
            self.check_export()

    def test_receipts_reordered_or_missing_or_extra(self):
        original = self.lines
        for variant in (original[::-1], original[:-1], original + original[-1:]):
            self.lines = variant
            with self.assertRaises(ValueError):
                self.check_export()

    def test_last_metric_changed_even_one_bit(self):
        cell = self.cols["KTH_simvp_lite_v1_2026-fill"][-1, -1]
        cell[2] = np.nextafter(cell[2], 0.0)
        with self.assertRaisesRegex(ValueError, "K00007"):
            self.check_export()

    def test_two_rows_swapped_across_batches(self):
        values = self.cols["MovingMNIST_convlstm_2024-long"]
        values[[0, 8]] = values[[8, 0]]
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            self.check_export()

    def test_wrong_checkpoint_with_rehashed_plan(self):
        self.plan["weights"]["KTH_convlstm_2024-2"]["spec"]["window"] = 10
        self.data = wire(self.plan)
        self.digest = sha(self.data)
        with self.assertRaisesRegex(ValueError, "binding"):
            self.check_export()

    def test_missing_column(self):
        self.cols.popitem()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.check_export()

    def test_bad_numerical_values(self):
        row = next(iter(self.cols.values()))[0, 0]
        for values in [(0.1, 0.05, 0.5), (0.05, 0.7, 0.8), (0.05, 0.2, np.nan)]:
            row[:] = values
            with self.assertRaisesRegex(ValueError, "inconsistent|invalid metric"):
                self.check_export()
