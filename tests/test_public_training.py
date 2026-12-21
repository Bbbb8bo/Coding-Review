"""CPU-only regression tests on deterministic artificial videos."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from temporal_review.public_loader import pixel_hash
from temporal_review.public_models import ModelSpec, Predictor, state_hash, optimizer_for, check_optim
from temporal_review.public_training import aggregate, train_case, update, score


def synthetic(role, n):
    a = np.random.default_rng(42 if role == "train" else 33).random((n, 20, 1, 64, 64), dtype=np.float32)
    rows = [dict(dataset="fixture", sample_id=f"{role}{i}", position=i, role=role,
                 source_sha256=pixel_hash(x), protected_tail_sha256=pixel_hash(x[8:10]),
                 target_sha256=pixel_hash(x[10:]), unit=("u1" if i < 8 else "u2"))
            for i, x in enumerate(a)]
    return rows, a


class TestTraining(unittest.TestCase):
    def test_weighting(self):
        e = np.zeros((9, 10))
        e[-1] = 1
        self.assertEqual(aggregate(e, ["a"] * 8 + ["b"]), .5)
        with self.assertRaises(ValueError):
            aggregate(e, ["a"] * 8)

    def test_alignment(self):
        a, b = synthetic("train", 8), synthetic("select", 9)
        spec = ModelSpec("convlstm", 2, 2024, "fixture", "1"*64, "2"*64, 0.2)
        model = Predictor(spec)
        initial = state_hash(model)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for i, (train, select, order, init, field) in enumerate([
                (a, a, list(range(8)), initial, "scope"),
                (a, b, list(range(7)), initial, "budget"),
                (a, b, list(range(8)), "0"*64, "initial"),
                (a, b, [False]*8, initial, "indices"),
            ]):
                with self.assertRaisesRegex(ValueError, field):
                    train_case(spec, train, select, order, init, path / str(i), torch.device("cpu"), interval=1)
            a[0][0]["target_sha256"] = "0"*64
            with self.assertRaisesRegex(ValueError, "pixels"):
                train_case(spec, a, b, list(range(8)), initial, path/"bad", torch.device("cpu"), interval=1)

    def test_endpoints_and_optimizer_replay(self):
        torch.set_num_threads(1)
        train, select = synthetic("train", 8), synthetic("select", 9)
        dev = torch.device("cpu")
        order = list(range(8)) + list(reversed(range(8)))
        for family in ("convlstm", "simvp_lite_v1"):
            first = None
            for width in (2, 10):
                spec = ModelSpec(family, width, 2024, "fixture", "1"*64, "2"*64, 0.2)
                baseline = Predictor(spec)
                initial = state_hash(baseline)
                first = first or initial
                self.assertEqual(first, initial)
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp)/"run"
                    records = train_case(spec, train, select, order, initial, p, dev, interval=1)
                    self.assertEqual([r["step"] for r in records], [0, 1, 2])
                    self.assertEqual(records[0]["model_sha256"], initial)
                    self.assertEqual(len((p/"train.csv").read_text().splitlines()), 3)
                    self.assertEqual([json.loads(x) for x in (p/"ready.jsonl").read_text().splitlines()], records)
                    scores, mse = score(baseline, select, dev)
                    self.assertAlmostEqual(mse, records[0]["mse"], places=12)
                    self.assertEqual(scores.shape, (9, 10))
                    s = torch.load(p/"0001.pt", map_location="cpu", weights_only=True)
                    self.assertEqual(s["next_position"], 8)
                    self.assertEqual(s["binding"], json.loads((p/"binding.json").read_bytes()))
                    baseline.load_state_dict(s["model"])
                    opt = optimizer_for(baseline)
                    opt.load_state_dict(s["optimizer"])
                    check_optim(baseline, opt, 1)
                    update(baseline, opt, train, order[s["next_position"]:], dev)
                    self.assertEqual(state_hash(baseline), records[2]["model_sha256"])
                    self.assertTrue(np.array_equal(score(baseline, select, dev)[0], np.load(p/"0002.npy")))
                    ref = torch.load(p/"0002.pt", map_location="cpu", weights_only=True)
                    for k, state in opt.state_dict()["state"].items():
                        for name, value in state.items():
                            self.assertTrue(torch.equal(value, ref["optimizer"]["state"][k][name]))
                    with self.assertRaises(FileExistsError):
                        train_case(spec, train, select, order, initial, p, dev, interval=1)


if __name__ == "__main__":
    unittest.main()
