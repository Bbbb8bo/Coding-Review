"""Exercise the raw rerun's decision, scoring and transport boundary without study inputs."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from temporal_review import heldout_io as logs, heldout_summary as summary
from temporal_review.public_loader import file_hash
from temporal_review.public_training import write_json
from temporal_review.policy_evaluation import Rule
from temporal_review.reproduction import scoring as sc
from temporal_review.reproduction.data import describe
from temporal_review.reproduction.training import configure
from tests.test_public_reproduction import train_pair


def examples():
    rng = np.random.default_rng(322)
    for i in range(3):
        x = rng.random((20, 1, 64, 64), dtype=np.float32)
        if i == 0:
            x[:8] = 0
        name = f"author-{i:05d}"
        yield describe("MovingMNIST", "test", name, name, 9, "", x), x


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        configure(torch.device("cpu"))
        self.ds = "MovingMNIST"
        self.rule = Rule(self.ds, "convlstm", 2024, (0, 0), 0.1, 0.0, 0.2).record()

    def test_cpu_forecast_transport_and_paired_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            nets, rules = {}, []
            for family in ("convlstm", "simvp_lite_v1"):
                _, _, rule = train_pair(p, family)
                # Restore the two actual step-zero models used to compute this fixture rule.
                from temporal_review.reproduction import training as t
                cfg = t.configuration(2024)
                models = {}
                for w in (2, 10):
                    q = p / f"{family}-{w}"
                    first = json.loads((q / "ready.jsonl").read_bytes().splitlines()[0])
                    models[w] = t.restore(q, first, t.specification(cfg, self.ds, family, w))
                nets[family + "_2024"] = models
                rules.append(rule.record())
            bundle = sc.cache(examples(), 3, p, self.ds)
            paths, rows, _ = bundle
            lock = sc.lock_history(self.ds, rows, np.load(paths[0]), rules)
            path = p / "policy.json"
            write_json(path, lock)
            result = sc.score_set(self.ds, bundle, path, file_hash(path), nets, torch.device("cpu"), p)
            u, _, mask = logs.read_units(p, result["units"], self.ds, 3)
            def read(key, count):
                return logs.read_block(p, result["blocks"][key],
                                       self.ds + "-" + key + ".csv.gz", 3, count)
            controls = read("controls", 2)
            for k in nets:
                score = read(k, 9)
                self.assertEqual(score.shape, (3, 9, 10, 3))
                np.testing.assert_allclose(score[0, 1:7], np.tile(score[0, 1], (6, 1, 1)),
                                           atol=1e-9, rtol=1e-7)
                paired = summary.components(score[..., 0], controls[..., 0], u, mask)
                self.assertEqual(paired.shape, (3, 9))
            self.assertEqual(json.loads((p / "MovingMNIST-changes.json").read_bytes())[0][:5],
                             [0] * 5)

    def test_tampering_fails_before_forecasts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            bundle = sc.cache(examples(), 3, p, self.ds)
            paths, rows, _ = bundle
            x = np.load(paths[0])
            lock = sc.lock_history(self.ds, rows, x, [self.rule])
            path = p / "policy.json"
            write_json(path, lock)
            digest = file_hash(path)
            paths[1].write_bytes(paths[0].read_bytes())
            self.assertEqual(lock, sc.lock_history(self.ds, rows, x, [self.rule]))
            args = self.ds, bundle, path, digest, {"convlstm_2024": None}, torch.device("cpu"), p
            with self.assertRaisesRegex(ValueError, "changed sequence"):
                sc.score_set(*args)
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "changed actions"):
                sc.score_set(*args)

    def test_missing_seed_has_no_test_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with self.assertRaises(FileNotFoundError) as err:
                sc.score(p / "no-images", p / "no-bundle", p / "no-fits", p / "out",
                         torch.device("cpu"))
            self.assertIn("no-bundle", str(err.exception))
            self.assertFalse((p / "out").exists())

    def test_whole_decision_set_from_another_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for run in ("a", "b"):
                base = root / run
                base.mkdir()
                write_json(base / "rules.json", {"id": run})
                files = {}
                for ds in sc.DATASETS:
                    path = base / f"{ds}-actions.json"
                    write_json(path, {"id": run})
                    files[ds] = file_hash(path)
                write_json(base / "lock.json", dict(files=files, rules=file_hash(base / "rules.json")))
                write_json(base / "fit-comparison.json", {})
                write_json(base / "manifest.json", dict(
                    run="independent-rerun", lock_sha256=file_hash(base / "lock.json"),
                    fit_sha256=file_hash(base / "fit-comparison.json")))
            digest = file_hash(root / "a/manifest.json")
            sc.validate_run(root / "a", digest)
            for name in ("rules.json", "lock.json", "MovingMNIST-actions.json", "KTH-actions.json"):
                (root / "a" / name).write_bytes((root / "b" / name).read_bytes())
            with self.assertRaisesRegex(ValueError, "mixed run"):
                sc.validate_run(root / "a", digest)

    def test_selection_evidence_binds_the_rule(self):
        probe = np.full((3, 10, 10), 0.2)
        rule = Rule(self.ds, "convlstm", 2024, (0, 0), 0.02277688419644619, 0.0, 0.2)
        sc.check_rule(rule, probe, ["a", "b", "c"])
        probe[0, 6] += 0.1
        with self.assertRaisesRegex(ValueError, "selection signal"):
            sc.check_rule(rule, probe, ["a", "b", "c"])

    def test_wrong_tail_or_missing_record_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            paths, rows, _ = sc.cache(examples(), 3, p, self.ds)
            x = np.load(paths[0])
            x[1, 9] = 1
            with self.assertRaises(ValueError):
                sc.lock_history(self.ds, rows, x, [self.rule])
            with self.assertRaisesRegex(ValueError, "roster"):
                sc.cache(examples(), 4, p, self.ds)
