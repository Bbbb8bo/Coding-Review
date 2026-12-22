"""CPU-only, with generated arrays and configuration metadata."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from temporal_review import kth_io
from temporal_review.public_models import Predictor, state_hash
from temporal_review.public_training import train_case
from temporal_review.reproduction import data, training


def toy(role, n, seed=90, ds="MovingMNIST"):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 20, 1, 64, 64), dtype=np.float32)
    rows = [dict(data.describe(ds, role, f"{role}-{i:03}", f"{role}-{i:03}", 9, "", v),
                 position=i) for i, v in enumerate(x)]
    return rows, x


def train_pair(root, family, seed=2024):
    cfg = training.configuration(seed)
    tr, sel = toy("train", 8), toy("select", 3, 21)
    ds = "MovingMNIST"
    models, prior, steps = {}, {}, []
    for w in (2, 10):
        spec = training.specification(cfg, ds, family, w)
        init = cfg["server_init"][f"{ds}/{family}"]
        folder = root / f"{family}-{w}"
        chain = train_case(spec, tr, sel, list(range(8)), init, folder, torch.device("cpu"),
                           interval=1, initial_state=training.initial_state(spec, init))
        prior[w] = training.restore(folder, chain[0], spec)
        best = training.select_best(chain)
        models[w] = training.restore(folder, best, spec)
        steps.append(best["step"])
    probe = root / f"{family}.npy"
    # Only the initialization is on the original 150-update candidate grid.
    rule = training.probe_rule(sel, prior, (0, 0), 0.15, probe)
    return models, steps, rule


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        training.configure(torch.device("cpu"))

    def test_authors_time_axis_and_bounds(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "toy.npy"
            a = np.zeros((20, 2, 64, 64), dtype=np.uint8)
            a[10, 1] = 255
            np.save(p, a)
            rows = list(data.author_sequences(p, 2))
            self.assertEqual(rows[1][0]["sample_id"], "author-00001")
            self.assertTrue(np.all(rows[1][1][10] == 1))
            self.assertEqual(rows[1][1][:10].max(), 0)
            with self.assertRaises(ValueError):
                list(data.author_sequences(p, 4))

    def test_train_and_selection_files_are_separate(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            sizes = {("MovingMNIST", k): (2, 2) for k in ("train", "select")}
            tr, sel = toy("train", 2), toy("select", 2, 12)
            records = list(zip(*tr)) + list(zip(*sel)) + list(zip(*toy("assess", 1, 44)))
            data.write_block(p, "MovingMNIST", records, sizes)
            self.assertEqual(len(list(p.iterdir())), 4)
            self.assertTrue(np.array_equal(np.load(p / "MovingMNIST-select.npy"), sel[1]))
            self.assertIn(b"\r\n", data.manifest([], {}))
            self.assertFalse(data.manifest([], {}).endswith(b"\n"))

    def test_reject_cross_role_pixels(self):
        with TemporaryDirectory() as tmp:
            sizes = {("MovingMNIST", k): (2, 2) for k in ("train", "select")}
            with self.assertRaisesRegex(ValueError, "role overlap"):
                data.write_block(Path(tmp), "MovingMNIST",
                                 list(zip(*toy("train", 2))) + list(zip(*toy("select", 2))), sizes)

    def test_kth_absolute_start_and_annotated_overrun(self):
        roles, index = data.subject_roles(), data.source_map()
        self.assertEqual(len(roles), 383)
        self.assertNotIn("person13_handclapping_d3", index)
        self.assertEqual(sum("_boxing_" in k for k in index), 64)
        for role, size in (("train", 3415), ("select", 1657), ("assess", 1634)):
            self.assertEqual(sum(index[k][2] for k in roles if roles[k] == role), size)
        def ann(person, start, end):
            key = person + "_boxing_d4"
            seg = kth_io.KthSegment(person, "boxing", "d4", key, 3, start, end,
                                     start-1, end, "")
            return SimpleNamespace(source_key=key, segments=[seg], action="boxing")
        blank = bytes(160 * 120)
        media = [blank] * 305
        r, x = next(data.windows(ann("person01", 3, 22), "assess", media))
        self.assertEqual(r["sample_id"], "kth-dev-person01_boxing_d4-seg03-s000002")
        self.assertEqual(r["origin"], 11)
        self.assertEqual(x.shape, (20, 1, 64, 64))
        self.assertFalse(list(data.windows(ann("person01", 246, 370), "assess", media)))
        with self.assertRaises(ValueError):
            list(data.windows(ann("person04", 246, 370), "assess", media))

    def test_all_24_initial_states(self):
        for seed in training.PINS:
            cfg = training.configuration(seed)
            for ds, family, w in training.GRID:
                spec = training.specification(cfg, ds, family, w)
                net = Predictor(spec)
                initial = cfg["server_init"][ds + "/" + family]
                state = training.initial_state(spec, initial)
                if state is not None:
                    net.load_state_dict(state)
                self.assertEqual(state_hash(net), initial)

    def test_initial_state_cannot_override_digest(self):
        cfg = training.configuration(2024)
        spec = training.specification(cfg, "KTH", "convlstm", 2)
        with self.assertRaises(ValueError):
            training.initial_state(spec, "0" * 64)

    def test_tie_break_and_one_update_per_window(self):
        tied = [dict(step=k, mse=0.4) for k in (150, 0)]
        self.assertEqual(training.select_best(tied)["step"], 0)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for family in training.FAMILIES:
                nets, steps, rule = train_pair(p, family)
                self.assertEqual(rule.steps, (0, 0))
                self.assertIn(rule.window(), (2, 10))
                self.assertEqual(len(steps), 2)
                self.assertTrue(set(steps).issubset({0, 1}))
                self.assertEqual(np.load(p / (family + ".npy")).shape, (3, 10, 10))
                self.assertEqual({w: m.spec.window for w, m in nets.items()}, {2: 2, 10: 10})
