"""C4c-BCE v3 tests: logits, BCE, identity/record protection and legacy-prefix round trips."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from temporal_review import pilot_data, pilot_loss, pilot_training
from temporal_review.c4b_calibration import state_digest
from temporal_review.convlstm import ConvLSTM
from temporal_review.pilot_loss import PilotLossError
from temporal_review.trainer import make_model


class TinyLogitsModel(torch.nn.Module):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.1))
        self.projection = torch.nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            self.projection.weight.fill_(1.0)
            self.projection.bias.zero_()

    def forward_with_logits(self, x):
        last = x[:, -1]
        feature = self.projection(last)
        logits = feature.unsqueeze(1).expand(-1, 10, -1, -1, -1).clone() + self.bias
        prediction = torch.sigmoid(logits)
        return logits, prediction

    def forward(self, x):
        return self.forward_with_logits(x)[1]


class NaNTinyLogits(TinyLogitsModel):
    def forward_with_logits(self, x):
        logits, prediction = super().forward_with_logits(x)
        return logits * float("nan"), prediction


class CountingAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.step_count = 0

    def step(self, *args, **kwargs):
        self.step_count += 1
        return super().step(*args, **kwargs)


def tiny_logits_factory(seed: int) -> TinyLogitsModel:
    torch.manual_seed(seed)
    return TinyLogitsModel(seed)


def tiny_logits_optimizer(model, config):
    return CountingAdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


class PilotBCETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan2 = pilot_data.build_plan("SYN-01", fixture=True, planned_updates=4)
        cls.real_plan = pilot_data.build_plan("SYN-01", fixture=False, planned_updates=1500)

    def _config(self, *, loss: str = "bce_logits", target: int = 1, eval_every: int = 1) -> pilot_training.PilotTrainingConfig:
        return pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=3,
            target_updates=target,
            eval_every=eval_every,
            device="cpu",
            destination=target,
            train_loss=loss,
        )

    def _window(self, *, loss: str = "bce_logits", target: int = 1, eval_every: int = 1, root: Path) -> pilot_training.PilotWindow:
        return pilot_training.PilotWindow(
            self.plan2,
            2,
            self._config(loss=loss, target=target, eval_every=eval_every),
            pilot_data.PilotDataset(self.plan2),
            root,
            model_factory=tiny_logits_factory,
            optimizer_factory=tiny_logits_optimizer,
        )

    def test_bce_zero_logit_hand_loss_and_gradient(self) -> None:
        logits = torch.zeros((1, 10, 1, 2, 2), dtype=torch.float32, requires_grad=True)
        base = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float32).view(1, 1, 1, 2, 2)
        target = base.expand(1, 10, 1, 2, 2).clone()
        loss = pilot_loss.bce_logits_loss(logits, target)
        self.assertAlmostEqual(float(loss), math.log(2.0), places=6)
        loss.backward()
        expected = (0.5 - target) / float(target.numel())
        torch.testing.assert_close(logits.grad, expected, rtol=0.0, atol=1e-7)

    def test_bce_extreme_logits_soft_labels_and_invalid_targets(self) -> None:
        target = torch.tensor([0.0, 1.0], dtype=torch.float32).view(1, 1, 1, 1, 2)
        target = target.expand(1, 10, 1, 1, 2).clone()
        logits = torch.tensor([100.0, -100.0], dtype=torch.float32).view(1, 1, 1, 1, 2)
        logits = logits.expand(1, 10, 1, 1, 2).clone().requires_grad_(True)
        loss = pilot_loss.bce_logits_loss(logits, target)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        soft = torch.full_like(target, 0.001)
        soft[..., 1] = 0.999
        soft_loss = pilot_loss.bce_logits_loss(logits.detach().requires_grad_(True), soft)
        self.assertTrue(bool(torch.isfinite(soft_loss)))
        soft_loss.backward()
        for bad in (
            torch.full_like(target, float("nan")),
            torch.full_like(target, -0.01),
            torch.full_like(target, 1.01),
            target[:, :9],
            target.to(torch.float64),
        ):
            with self.assertRaises(PilotLossError):
                pilot_loss.bce_logits_loss(logits.detach(), bad)

    def test_forward_with_logits_and_initial_digest(self) -> None:
        model = make_model(seed=2024)
        self.assertIsInstance(model, ConvLSTM)
        self.assertEqual(state_digest(model), "6db1c4024e8ce02c3a6d483da10da4f989ae9d6458ef33242f29ffddd794d36e")
        self.assertEqual(
            list(model.state_dict()),
            ["cell.conv.weight", "cell.conv.bias", "output_head.weight", "output_head.bias"],
        )
        x = torch.rand((2, 2, 1, 64, 64), generator=torch.Generator().manual_seed(31))
        logits, prediction = model.forward_with_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 10, 1, 64, 64))
        self.assertEqual(tuple(prediction.shape), (2, 10, 1, 64, 64))
        self.assertTrue(torch.equal(prediction, torch.sigmoid(logits)))
        self.assertTrue(torch.equal(model(x), prediction))
        x10 = torch.rand((2, 10, 1, 64, 64), generator=torch.Generator().manual_seed(32))
        logits10, prediction10 = model.forward_with_logits(x10)
        self.assertTrue(torch.equal(prediction10, torch.sigmoid(logits10)))
        self.assertTrue(torch.equal(model(x10), prediction10))

    def test_last_step_bce_gradient_survives_recursive_feedback(self) -> None:
        model = make_model(seed=2024)
        history = torch.rand((1, 2, 1, 64, 64), generator=torch.Generator().manual_seed(41), requires_grad=True)
        target = torch.rand((1, 10, 1, 64, 64), generator=torch.Generator().manual_seed(42))
        logits, _ = model.forward_with_logits(history)
        last_loss = torch.nn.BCEWithLogitsLoss(reduction="mean")(logits[:, 9:10], target[:, 9:10])
        parameter = model.cell.conv.weight
        gradient_parameter, gradient_history = torch.autograd.grad(last_loss, (parameter, history))
        self.assertTrue(bool(torch.isfinite(gradient_parameter).all()))
        self.assertTrue(bool(torch.isfinite(gradient_history).all()))
        self.assertGreater(float(torch.linalg.vector_norm(gradient_parameter)), 0.0)
        self.assertGreater(float(torch.linalg.vector_norm(gradient_history)), 0.0)

    def test_full_batch_and_3_3_2_bce_match_with_one_update(self) -> None:
        torch.manual_seed(51)
        x = torch.rand((8, 2, 1, 8, 8))
        y = torch.rand((8,10,1,8,8))
        whole = TinyLogitsModel().eval()
        chunked = TinyLogitsModel().eval()
        whole_optimizer = CountingAdamW(whole.parameters(), lr=0.001, weight_decay=0.01)
        chunked_optimizer = CountingAdamW(chunked.parameters(), lr=0.001, weight_decay=0.01)
        full = pilot_loss.accumulate_bce_update(
            whole,
            whole_optimizer,
            [(x, y)],
            effective_batch=8,
        )
        pieces = [(x[:3], y[:3]), (x[3:6], y[3:6]), (x[6:], y[6:])]
        split = pilot_loss.accumulate_bce_update(
            chunked,
            chunked_optimizer,
            pieces,
            effective_batch=8,
        )
        self.assertEqual(whole_optimizer.step_count, 1)
        self.assertEqual(chunked_optimizer.step_count, 1)
        self.assertAlmostEqual(full["loss"], split["loss"], places=6)
        self.assertAlmostEqual(full["train_mse"], split["train_mse"], places=6)
        self.assertAlmostEqual(full["gradient_norm"], split["gradient_norm"], places=5)
        for left, right in zip(whole.parameters(), chunked.parameters()):
            torch.testing.assert_close(left, right, rtol=0.0, atol=1e-7)

    def test_run_pilot_bce_two_windows_logs_identity_and_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = self._config(target=1, eval_every=1)
            manifest = pilot_training.run_pilot(
                self.plan2,
                config,
                root / "bce",
                model_factory=tiny_logits_factory,
                optimizer_factory=tiny_logits_optimizer,
            )
            self.assertEqual(manifest["train_loss"], "bce_logits")
            self.assertEqual(manifest["protocol_version"], "v1.1")
            self.assertEqual(set(manifest["windows"]), {"T2", "T10"})
            for window_name in ("T2", "T10"):
                self.assertEqual(manifest["windows"][window_name]["train_loss"], "bce_logits")
                self.assertEqual(manifest["windows"][window_name]["protocol_version"], "v1.1")
                window_manifest = json.loads(
                    (root / "bce" / "windows" / window_name / "window.json").read_text(encoding="utf-8")
                )
                self.assertEqual(window_manifest["train_loss"], "bce_logits")
                self.assertEqual(window_manifest["protocol_version"], "v1.1")
                train = json.loads(
                    (root / "bce" / "windows" / window_name / "train_log.jsonl").read_text(encoding="utf-8").splitlines()[0]
                )
                self.assertEqual(train["train_loss"], "bce_logits")
                self.assertEqual(train["loss_name"], "bce_logits")
                self.assertEqual(train["protocol_version"], "v1.1")
                self.assertIn("train_mse", train)
                self.assertNotEqual(train["loss"], train["train_mse"])
                for role in ("best", "latest"):
                    checkpoint = torch.load(
                        root / "bce" / "windows" / window_name / f"{role}.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    self.assertEqual(checkpoint["selector"], role)
                    self.assertEqual(checkpoint["train_loss"], "bce_logits")
                    self.assertEqual(checkpoint["protocol_version"], "v1.1")
                    self.assertEqual(checkpoint["identity"]["train_loss"], "bce_logits")
                    self.assertEqual(checkpoint["identity"]["protocol_version"], "v1.1")
                    self.assertEqual(checkpoint["config"]["train_loss"], "bce_logits")
                    self.assertEqual(checkpoint["config"]["protocol_version"], "v1.1")

    def test_bce_resume_matches_continuous(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            continuous = self._window(target=4, eval_every=2, root=root / "continuous")
            continuous.train(4)
            interrupted = self._window(target=2, eval_every=2, root=root / "interrupted")
            interrupted.train(2)
            resumed = pilot_training.PilotWindow(
                self.plan2,
                2,
                self._config(target=4, eval_every=2),
                pilot_data.PilotDataset(self.plan2),
                root / "resumed",
                model_factory=tiny_logits_factory,
                optimizer_factory=tiny_logits_optimizer,
                source_checkpoint=interrupted.checkpoint_path,
            )
            resumed.train(4)
            self.assertEqual(state_digest(resumed.model), state_digest(continuous.model))
            self.assertEqual(resumed.sample_order, continuous.sample_order)
            self.assertEqual(len(resumed.train_history), len(continuous.train_history))
            for left, right in zip(resumed.train_history, continuous.train_history):
                self.assertAlmostEqual(left["loss"], right["loss"], places=10)
                self.assertAlmostEqual(left["train_mse"], right["train_mse"], places=10)
            self.assertEqual(resumed.best_update, continuous.best_update)

    def test_new_record_fields_and_legacy_record_rules(self) -> None:
        for loss in ("mse", "bce_logits"):
            protocol = pilot_loss.protocol_version(loss)
            expected = (loss, protocol)

            def record(**changes):
                base = {
                    "update": 1,
                    "batch_id": "fixture-b1",
                    "train_loss": loss,
                    "protocol_version": protocol,
                    "loss_name": loss,
                    "loss_definition": pilot_loss.loss_definition(loss),
                    "loss": 0.5,
                    "train_mse": 0.2,
                }
                base.update(changes)
                return base

            valid = [record()]
            clean = pilot_training._validate_train_history_records(
                valid,
                expected_updates=1,
                expected_loss=expected,
                label="fixture T2",
                stage="resume",
            )
            self.assertEqual(clean, valid)
            other_loss = "bce_logits" if loss == "mse" else "mse"
            mutations = [
                ("missing", lambda item: item.pop("train_mse", None)),
                ("train_loss", lambda item: item.update(train_loss=other_loss)),
                ("protocol", lambda item: item.update(protocol_version=pilot_loss.protocol_version(other_loss))),
                ("loss_name", lambda item: item.update(loss_name=other_loss)),
                ("definition", lambda item: item.update(loss_definition="wrong")),
                ("bool_loss", lambda item: item.update(loss=True)),
                ("negative", lambda item: item.update(loss=-0.1)),
                ("nonfinite", lambda item: item.update(train_mse=float("nan"))),
                ("sequence", lambda item: item.update(update=2)),
            ]
            for label, mutate in mutations:
                candidate = copy.deepcopy(valid)
                mutate(candidate[0])
                with self.assertRaisesRegex(pilot_training.PilotTrainingError, "fixture T2 record 1"):
                    pilot_training._validate_train_history_records(
                        candidate,
                        expected_updates=1,
                        expected_loss=expected,
                        label="fixture T2",
                        stage="resume",
                    )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_train_history_records(
                    [],
                    expected_updates=1,
                    expected_loss=expected,
                    label="fixture T2",
                    stage="resume",
                )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_train_history_records(
                    [record(update=1), record(update=2)],
                    expected_updates=1,
                    expected_loss=expected,
                    label="fixture T2",
                    stage="resume",
                )
            # The old v1.0 train record has ``loss`` but no new-format fields.
            legacy = [{"update": 1, "loss": 0.5, "gradient_norm": 0.1}]
            self.assertEqual(
                pilot_training._validate_train_history_records(
                    legacy,
                    expected_updates=1,
                    expected_loss=None,
                    label="legacy T2",
                    stage="resume",
                    allow_missing_legacy=True,
                ),
                legacy,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_train_history_records(
                    [{"update": 1, "loss": 0.5, "loss_name": loss}],
                    expected_updates=1,
                    expected_loss=None,
                    label="legacy T2",
                    stage="resume",
                    allow_missing_legacy=True,
                )
            self.assertEqual(
                pilot_training._validate_train_history_records(
                    None,
                    expected_updates=0,
                    expected_loss=None,
                    label="legacy best T2",
                    stage="resume",
                    allow_missing_legacy=True,
                ),
                [],
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_train_history_records(
                    None,
                    expected_updates=0,
                    expected_loss=None,
                    label="legacy latest T2",
                    stage="resume",
                    allow_missing_legacy=False,
                )

    def test_direct_resume_rejects_bad_history_both_losses_without_update(self) -> None:
        for loss in ("mse", "bce_logits"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = self._window(loss=loss, target=1, root=root / "source")
                source.train(1)
                base = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
                other = "bce_logits" if loss == "mse" else "mse"
                other_protocol = pilot_loss.protocol_version(other)

                def outer_swap(item):
                    for part in (item, item["identity"], item["config"]):
                        part.update(train_loss=other, protocol_version=other_protocol)

                def outer_strip(item):
                    for part in (item, item["identity"]):
                        part.pop("train_loss", None)
                        part.pop("protocol_version", None)

                mutations = [
                    ("wrong_history", loss, lambda item: item["train_history"][0].update(train_loss=other, protocol_version=other_protocol)),
                    ("missing_protocol", loss, lambda item: item["train_history"][0].pop("protocol_version", None)),
                    ("missing_name", loss, lambda item: item["train_history"][0].pop("loss_name", None)),
                    ("conflicting_name", loss, lambda item: item["train_history"][0].update(loss_name=other)),
                    ("missing_history", loss, lambda item: item.update(train_history=[])),
                    ("bool_numeric", loss, lambda item: item["train_history"][0].update(train_mse=True)),
                    ("bad_sequence", loss, lambda item: item["train_history"][0].update(update=2)),
                    ("outer_swap", other, outer_swap),
                    ("outer_stripped", loss, outer_strip),
                ]
                for mode, current_loss, mutate in mutations:
                    candidate = copy.deepcopy(base)
                    mutate(candidate)
                    path = source.window_dir / f"{mode}.pt"
                    torch.save(candidate, path)
                    created = []

                    def factory(model, config):
                        optimizer = CountingAdamW(
                            model.parameters(),
                            lr=config.learning_rate,
                            weight_decay=config.weight_decay,
                        )
                        created.append(optimizer)
                        return optimizer

                    with self.assertRaises(pilot_training.PilotTrainingError):
                        self._window_resume(
                            path,
                            loss=current_loss,
                            root=root / mode,
                            optimizer_factory=factory,
                        )
                    self.assertTrue(all(optimizer.step_count == 0 for optimizer in created))
                control = self._window_resume(
                    source.checkpoint_path,
                    loss=loss,
                    root=root / "control",
                )
                self.assertEqual(control.updates_done, 1)

    def test_best_earlier_than_latest_prefix_both_losses(self) -> None:
        for loss in ("mse", "bce_logits"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                window = self._window(loss=loss, target=2, eval_every=1, root=root / "source")
                values = {0: 0.8, 1: 0.1, 2: 0.9}

                def fake_evaluate(test_window):
                    value = values[test_window.updates_done]
                    return {
                        "update": test_window.updates_done,
                        "dev_mse": value,
                        "per_step_mse": [value] * 10,
                        "all_black": {"dev_mse": 0.25},
                        "last_frame_copy": {"dev_mse": 0.25},
                        "sample_count": 3,
                        "group_count": 3,
                        "selection": False,
                        "device": test_window.device.describe(),
                        "seconds": 0.001,
                        "peak_memory": test_window.device.memory_stats(),
                    }

                original = window.evaluate
                window.evaluate = lambda: fake_evaluate(window)
                try:
                    window.train(2)
                finally:
                    window.evaluate = original
                self.assertEqual(window.best_update, 1)
                self.assertEqual(window.updates_done, 2)
                best = torch.load(window.best_path, map_location="cpu", weights_only=False)
                latest = torch.load(window.checkpoint_path, map_location="cpu", weights_only=False)
                self.assertEqual(len(best["train_history"]), 1)
                self.assertEqual(len(latest["train_history"]), 2)
                self.assertEqual(best["train_history"], latest["train_history"][:1])
                resumed = self._window_resume(window.checkpoint_path, loss=loss, root=root / "resume")
                self.assertEqual(resumed.updates_done, 2)
                # A still-valid numeric record in latest that disagrees with the
                # earlier best must fail the best-prefix comparison.
                bad = copy.deepcopy(latest)
                bad["train_history"][0]["loss"] = 0.25
                bad_path = window.window_dir / "bad_prefix.pt"
                torch.save(bad, bad_path)
                created = []

                def factory(model, config):
                    optimizer = CountingAdamW(
                        model.parameters(),
                        lr=config.learning_rate,
                        weight_decay=config.weight_decay,
                    )
                    created.append(optimizer)
                    return optimizer

                with self.assertRaisesRegex(pilot_training.PilotTrainingError, "best embedded records"):
                    self._window_resume(
                        bad_path,
                        loss=loss,
                        root=root / "bad-prefix",
                        optimizer_factory=factory,
                    )
                self.assertTrue(all(optimizer.step_count == 0 for optimizer in created))

    def test_legacy_prefix_roundtrip_best_inherited_and_replaced(self) -> None:
        for keep_best in (True, False):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source, legacy_path = self._true_legacy_source(root / "source")
                source_snapshot = self._snapshot(source.run_dir)
                with self.assertRaises(pilot_training.PilotTrainingError):
                    self._window_resume(legacy_path, loss="bce_logits", root=root / "forbidden")
                b = self._window_resume(legacy_path, loss="mse", root=root / "b")
                old_best_metric = b.best_metric
                self.assertIsNotNone(old_best_metric)
                original = b.evaluate

                def fake_evaluate():
                    return self._fake_evaluate(
                        b,
                        float(old_best_metric) + (0.1 if keep_best else -0.01),
                    )

                b.evaluate = fake_evaluate
                try:
                    b.train(2)
                finally:
                    b.evaluate = original
                self.assertEqual(self._snapshot(source.run_dir), source_snapshot)
                self.assertEqual(b.updates_done, 2)
                self.assertEqual(b.best_update, 1 if keep_best else 2)
                best = torch.load(b.best_path, map_location="cpu", weights_only=False)
                latest = torch.load(b.checkpoint_path, map_location="cpu", weights_only=False)
                prefix = latest["legacy_history_prefix"]
                self.assertEqual(prefix["count"], 1)
                self.assertEqual(len(latest["train_history"]), 2)
                self.assertNotIn("train_loss", latest["train_history"][0])
                self.assertEqual(latest["train_history"][1]["train_loss"], "mse")
                if keep_best:
                    self.assertNotIn("train_loss", best)
                    self.assertNotIn("legacy_history_prefix", best)
                else:
                    self.assertEqual(best["legacy_history_prefix"], prefix)
                    self.assertEqual(len(best["train_history"]), 2)
                    self.assertEqual(best["updates_done"], 2)
                # Re-read the newly saved latest, continue, and compare against
                # one continuous resume from the same old checkpoint.
                c = pilot_training.PilotWindow(
                    self.plan2,
                    2,
                    self._config(loss="mse", target=3, eval_every=1),
                    pilot_data.PilotDataset(self.plan2),
                    root / "c",
                    model_factory=tiny_logits_factory,
                    optimizer_factory=tiny_logits_optimizer,
                    source_checkpoint=b.checkpoint_path,
                )
                self.assertEqual(c.legacy_history_prefix, prefix)
                self.assertEqual(c.best_update, 1 if keep_best else 2)
                c.train(3)
                direct = pilot_training.PilotWindow(
                    self.plan2,
                    2,
                    self._config(loss="mse", target=3, eval_every=1),
                    pilot_data.PilotDataset(self.plan2),
                    root / "direct",
                    model_factory=tiny_logits_factory,
                    optimizer_factory=tiny_logits_optimizer,
                    source_checkpoint=legacy_path,
                )
                direct.train(3)
                self.assertEqual(c.updates_done, 3)
                self.assertEqual(c._model_digest(), direct._model_digest())
                self.assertEqual(self._snapshot(source.run_dir), source_snapshot)
                self.assertNotIn("train_loss", torch.load(legacy_path, map_location="cpu", weights_only=False)["train_history"][0])

    def test_damaged_mixed_new_format_still_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, legacy_path = self._true_legacy_source(root / "source")
            b = self._window_resume(legacy_path, loss="mse", root=root / "b")
            original = b.evaluate
            b.evaluate = lambda: self._fake_evaluate(b, float(b.best_metric) + 0.1)
            try:
                b.train(2)
            finally:
                b.evaluate = original
            base = torch.load(b.checkpoint_path, map_location="cpu", weights_only=False)
            self.assertEqual(base["legacy_history_prefix"]["count"], 1)
            self.assertNotIn("train_loss", base["train_history"][0])

            def drop_prefix(item):
                item.pop("legacy_history_prefix", None)

            def bad_digest(item):
                item["legacy_history_prefix"]["records_sha256"] = "0" * 64

            def mark_prefix_new(item):
                item["train_history"][0]["train_loss"] = "mse"

            def drop_suffix_field(item):
                item["train_history"][1].pop("loss_name", None)

            def strip_outer_but_keep_prefix(item):
                for part in (item, item["identity"]):
                    part.pop("train_loss", None)
                    part.pop("protocol_version", None)

            for name, mutate in (
                ("drop_prefix", drop_prefix),
                ("wrong_window", lambda p: p["legacy_history_prefix"].update(window="T10")),
                ("wrong_mechanism", lambda p: p["legacy_history_prefix"].update(mechanism="SYN-03")),
                ("bool_source_count", lambda p: p["legacy_history_prefix"].update(source_updates_done=True)),
                ("float_count", lambda p: p["legacy_history_prefix"].update(updates_done=1.0)),
                ("bad_digest", bad_digest),
                ("mark_prefix_new", mark_prefix_new),
                ("drop_suffix_field", drop_suffix_field),
                ("strip_outer_but_keep_prefix", strip_outer_but_keep_prefix),
            ):
                candidate = copy.deepcopy(base)
                mutate(candidate)
                path = b.window_dir / f"{name}.pt"
                torch.save(candidate, path)
                created = []

                def factory(model, config):
                    optimizer = CountingAdamW(
                        model.parameters(),
                        lr=config.learning_rate,
                        weight_decay=config.weight_decay,
                    )
                    created.append(optimizer)
                    return optimizer

                with self.assertRaises(pilot_training.PilotTrainingError):
                    self._window_resume(
                        path,
                        loss="mse",
                        root=root / f"resume-{name}",
                        optimizer_factory=factory,
                    )
                self.assertTrue(all(optimizer.step_count == 0 for optimizer in created))

    def test_new_mse_source_and_old_partial_fixture(self) -> None:
        from tests.test_pilot_training import PilotTrainingTests

        old = PilotTrainingTests()
        old.setUpClass()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "new-mse").mkdir()
            (root / "old-partial").mkdir()
            source = old._construct_valid_source(root / "new-mse")
            self._convert_source_to_new_format(source, "mse")
            mse_config = old._source_config(target=3000, device="cuda")
            result = pilot_training._validate_extension_source(
                source,
                plan=self.real_plan,
                config=mse_config,
            )
            self.assertTrue(result["source_decision"]["need_extension"])
            partial = old._construct_valid_source(root / "old-partial")
            self._convert_source_to_new_format(
                partial,
                "bce_logits",
                complete_records=False,
                add_best_history=False,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(
                    partial,
                    plan=self.real_plan,
                    config=replace(mse_config, train_loss="bce_logits"),
                )

    def test_mixed_prefix_source_extension_preserves_or_converts_old_best(self) -> None:
        from tests.test_pilot_training import PilotTrainingTests

        old = PilotTrainingTests()
        old.setUpClass()
        for best_mode in ("old", "new"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = old._construct_valid_source(root)
                self._convert_source_to_mixed_prefix(source, best_mode=best_mode)
                config = old._source_config(target=3000, device="cuda")
                result = pilot_training._validate_extension_source(
                    source,
                    plan=self.real_plan,
                    config=config,
                )
                self.assertTrue(result["source_decision"]["need_extension"])
                for window_name in ("T2", "T10"):
                    latest = torch.load(
                        source / "windows" / window_name / "latest.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    best = torch.load(
                        source / "windows" / window_name / "best.pt",
                        map_location="cpu",
                        weights_only=False,
                    )
                    self.assertEqual(latest["legacy_history_prefix"]["count"], 1500)
                    self.assertNotIn("train_loss", latest["train_history"][0])
                    if best_mode == "old":
                        self.assertNotIn("train_loss", best)
                    else:
                        self.assertEqual(best["legacy_history_prefix"], latest["legacy_history_prefix"])
                        self.assertEqual(best["train_history"], latest["train_history"])
                        self.assertNotIn("train_loss", best["train_history"][0])

    def test_cross_loss_and_cross_protocol_resume_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bce = self._window(loss="bce_logits", target=1, root=root / "bce")
            bce.train(1)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(bce.checkpoint_path, loss="mse", root=root / "mse-from-bce")
            mse = self._window(loss="mse", target=1, root=root / "mse")
            mse.train(1)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(mse.checkpoint_path, loss="bce_logits", root=root / "bce-from-mse")

    def _window_resume(self, source: Path, *, loss: str, root: Path, optimizer_factory=None) -> pilot_training.PilotWindow:
        return pilot_training.PilotWindow(
            self.plan2,
            2,
            self._config(loss=loss, target=2, eval_every=1),
            pilot_data.PilotDataset(self.plan2),
            root,
            model_factory=tiny_logits_factory,
            optimizer_factory=optimizer_factory or tiny_logits_optimizer,
            source_checkpoint=source,
        )

    def _strip_new_checkpoint_fields(self, payload: dict, *, history_fields: bool = True) -> None:
        for part in (payload, payload.get("identity", {}), payload.get("config", {})):
            part.pop("train_loss", None)
            part.pop("protocol_version", None)
        if history_fields:
            for record in payload.get("train_history", []):
                for field in pilot_training.NEW_TRAIN_RECORD_MARKERS:
                    record.pop(field, None)

    def _snapshot(self, root: Path) -> dict[str, str]:
        return {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*")
            if path.is_file()
        }

    def _true_legacy_source(self, root: Path, *, updates: int = 1) -> tuple[pilot_training.PilotWindow, Path]:
        """Build a synthetic true old-format MSE source (no new fields)."""

        source = self._window(loss="mse", target=updates, eval_every=1, root=root)
        source.train(updates)
        best = torch.load(source.best_path, map_location="cpu", weights_only=False)
        legacy_best = copy.deepcopy(best)
        self._strip_new_checkpoint_fields(legacy_best)
        torch.save(legacy_best, source.best_path)
        best_sha = pilot_training._sha256_file(source.best_path)
        payload = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
        legacy = copy.deepcopy(payload)
        self._strip_new_checkpoint_fields(legacy)
        legacy["best"]["sha256"] = best_sha
        legacy["best"]["metadata"]["sha256"] = best_sha
        legacy_path = source.window_dir / "legacy-latest.pt"
        torch.save(legacy, legacy_path)
        return source, legacy_path

    def _fake_evaluate(self, window, value: float) -> dict:
        return {
            "update": window.updates_done,
            "dev_mse": value,
            "per_step_mse": [value] * 10,
            "all_black": {"dev_mse": 0.25},
            "last_frame_copy": {"dev_mse": 0.25},
            "sample_count": 3,
            "group_count": 3,
            "selection": False,
            "device": window.device.describe(),
            "seconds": 0.001,
            "peak_memory": window.device.memory_stats(),
        }

    def test_legacy_checkpoint_only_old_mse_and_missing_fields_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._window(loss="mse", target=1, root=root / "mse")
            source.train(1)
            # Reproduce the v1 incomplete old-file fixture: only outer fields
            # were removed while the embedded history still has new fields.
            outer_only = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
            self._strip_new_checkpoint_fields(outer_only, history_fields=False)
            outer_path = source.window_dir / "outer_only.pt"
            torch.save(outer_only, outer_path)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(outer_path, loss="mse", root=root / "outer-only-mse")
            # A true old v1.0 record has no new fields in outer, identity,
            # config or embedded train_history; it remains usable only for MSE.
            best = torch.load(source.best_path, map_location="cpu", weights_only=False)
            legacy_best = copy.deepcopy(best)
            self._strip_new_checkpoint_fields(legacy_best)
            torch.save(legacy_best, source.best_path)
            best_sha = pilot_training._sha256_file(source.best_path)
            payload = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
            legacy = copy.deepcopy(payload)
            self._strip_new_checkpoint_fields(legacy)
            legacy["best"]["sha256"] = best_sha
            legacy["best"]["metadata"]["sha256"] = best_sha
            legacy = copy.deepcopy(legacy)
            legacy_path = source.window_dir / "legacy.pt"
            torch.save(legacy, legacy_path)
            resumed = self._window_resume(legacy_path, loss="mse", root=root / "legacy-mse")
            self.assertEqual(resumed.updates_done, 1)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(legacy_path, loss="bce_logits", root=root / "legacy-bce")
            missing = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
            missing.pop("train_loss", None)
            missing_path = source.window_dir / "missing.pt"
            torch.save(missing, missing_path)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(missing_path, loss="mse", root=root / "missing-mse")
            conflict = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
            conflict["identity"]["train_loss"] = "bce_logits"
            conflict["identity"]["protocol_version"] = "v1.1"
            conflict_path = source.window_dir / "conflict.pt"
            torch.save(conflict, conflict_path)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window_resume(conflict_path, loss="mse", root=root / "conflict-mse")

    def test_dev_mse_not_training_bce_loss_selects_best(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window = self._window(loss="bce_logits", target=2, eval_every=1, root=root / "rank")
            # Deliberately opposite rankings: update 1 has the lower BCE
            # loss, update 2 has the lower dev MSE.  Dev MSE must win.
            def fake_train_one(update_index, scheduled):
                return {
                    "update": update_index,
                    "batch_id": scheduled["batch_id"],
                    "sample_ids": list(scheduled["sample_ids"]),
                    "loss": 0.05 if update_index == 1 else 0.50,
                    "loss_name": "bce_logits",
                    "train_loss": "bce_logits",
                    "protocol_version": "v1.1",
                    "train_mse": 0.9 if update_index == 1 else 0.2,
                }

            def fake_evaluate(window):
                value = {0: 0.8, 1: 0.9, 2: 0.1}[window.updates_done]
                return {
                    "update": window.updates_done,
                    "dev_mse": value,
                    "per_step_mse": [value] * 10,
                    "all_black": {"dev_mse": 0.25},
                    "last_frame_copy": {"dev_mse": 0.25},
                    "sample_count": 3,
                    "group_count": 3,
                    "selection": False,
                    "device": window.device.describe(),
                    "seconds": 0.001,
                    "peak_memory": window.device.memory_stats(),
                }

            original_train_one = window._train_one
            original_evaluate = window.evaluate
            window._train_one = fake_train_one
            window.evaluate = lambda: fake_evaluate(window)
            try:
                window.train(2)
            finally:
                window._train_one = original_train_one
                window.evaluate = original_evaluate
            self.assertEqual(window.best_update, 2)
            self.assertAlmostEqual(window.best_metric, 0.1)
            self.assertEqual([entry["loss"] for entry in window.train_history], [0.05, 0.50])

    def test_extension_exact_five_percent_and_above(self) -> None:
        def history(value_1200: float, value_1500: float) -> list[dict]:
            return [
                {"update": update, "dev_mse": value_1200 if update == 1200 else value_1500}
                for update in range(0, 1501, 150)
            ]

        exact = pilot_training.extension_decision_from_histories(
            {2: history(0.01, 0.0095), 10: history(0.01, 0.0095)}
        )
        self.assertFalse(exact["need_extension"])
        above = pilot_training.extension_decision_from_histories(
            {2: history(0.01, 0.0094), 10: history(0.01, 0.0095)}
        )
        self.assertTrue(above["need_extension"])
        self.assertTrue(above["both_windows_extend"])

    def test_legacy_v1_source_mse_accepted_but_bce_rejected(self) -> None:
        from tests.test_pilot_training import PilotTrainingTests

        old = PilotTrainingTests()
        old.setUpClass()
        with tempfile.TemporaryDirectory() as temporary:
            source = old._construct_valid_source(Path(temporary))
            mse_config = old._source_config(target=3000, device="cuda")
            result = pilot_training._validate_extension_source(
                source, plan=self.real_plan, config=mse_config
            )
            self.assertTrue(result["source_decision"]["need_extension"])
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(
                    source,
                    plan=self.real_plan,
                    config=replace(mse_config, train_loss="bce_logits"),
                )

    def test_new_bce_source_identity_and_single_window_mutation(self) -> None:
        from tests.test_pilot_training import PilotTrainingTests

        old = PilotTrainingTests()
        old.setUpClass()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = old._construct_valid_source(root)
            self._convert_source_to_bce(source)
            bce_config = replace(old._source_config(target=3000, device="cuda"), train_loss="bce_logits")
            result = pilot_training._validate_extension_source(
                source, plan=self.real_plan, config=bce_config
            )
            self.assertEqual(result["source_decision"]["need_extension"], True)
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(
                    source,
                    plan=self.real_plan,
                    config=replace(bce_config, train_loss="mse"),
                )
            window_path = source / "windows" / "T10" / "window.json"
            window_manifest = json.loads(window_path.read_text(encoding="utf-8"))
            window_manifest["train_loss"] = "mse"
            window_manifest["protocol_version"] = "v1.0"
            window_path.write_text(json.dumps(window_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=bce_config)

    def _convert_source_to_new_format(
        self,
        source: Path,
        loss: str,
        *,
        complete_records: bool = True,
        add_best_history: bool = True,
    ) -> None:
        """Turn the old helper's synthetic 1500 source into a new-format source.

        This is a synthetic fixture only.  It can also reproduce the v1
        partial-loss fixture for a negative test.
        """

        protocol = pilot_loss.protocol_version(loss)
        run_path = source / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        config = run["config"]
        config["train_loss"] = loss
        config["protocol_version"] = protocol
        run["train_loss"] = loss
        run["protocol_version"] = protocol
        for window_name in ("T2", "T10"):
            window_dir = source / "windows" / window_name
            best_path = window_dir / "best.pt"
            latest_path = window_dir / "latest.pt"
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            latest = torch.load(latest_path, map_location="cpu", weights_only=False)
            for payload in (best, latest):
                payload["config"]["train_loss"] = loss
                payload["config"]["protocol_version"] = protocol
                payload["identity"]["train_loss"] = loss
                payload["identity"]["protocol_version"] = protocol
                payload["train_loss"] = loss
                payload["protocol_version"] = protocol
            record_values = {
                "train_loss": loss,
                "protocol_version": protocol,
                "loss_name": loss,
                "loss_definition": pilot_loss.loss_definition(loss),
                "loss": 0.5,
                "train_mse": 0.2,
            }
            if complete_records:
                latest["train_history"] = [
                    {**entry, **record_values} for entry in latest["train_history"]
                ]
            else:
                latest["train_history"] = [
                    {**entry, "train_loss": loss, "protocol_version": protocol}
                    for entry in latest["train_history"]
                ]
            if add_best_history:
                best_update = int(best.get("updates_done"))
                best["train_history"] = copy.deepcopy(
                    [entry for entry in latest["train_history"] if int(entry["update"]) <= best_update]
                )
            torch.save(best, best_path)
            best_sha = pilot_training._sha256_file(best_path)
            best_info = {
                "role": "best",
                "relative_path": f"windows/{window_name}/best.pt",
                "sha256": best_sha,
                "metric": best["best_metric"],
                "update": best["best_update"],
            }
            latest["best"]["metadata"] = copy.deepcopy(best_info)
            latest["best"]["sha256"] = best_sha
            latest["save_history"] = [
                {**entry, "sha256": best_sha} if entry["selector"] == "best" else entry
                for entry in latest["save_history"]
            ]
            torch.save(latest, latest_path)
            latest_sha = pilot_training._sha256_file(latest_path)
            latest_info = {
                "role": "latest",
                "relative_path": f"windows/{window_name}/latest.pt",
                "sha256": latest_sha,
            }
            (window_dir / "train_log.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in latest["train_history"]),
                encoding="utf-8",
            )
            window_manifest_path = window_dir / "window.json"
            window_manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
            window_manifest["train_loss"] = loss
            window_manifest["protocol_version"] = protocol
            window_manifest["best"] = copy.deepcopy(best_info)
            window_manifest["latest"] = latest_info
            window_manifest["save_history"] = [
                {**entry, "sha256": best_sha} if entry["selector"] == "best" else {**entry, "sha256": latest_sha}
                for entry in window_manifest["save_history"]
            ]
            window_manifest_path.write_text(
                json.dumps(window_manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            run["windows"][window_name]["best"] = copy.deepcopy(best_info)
            run["windows"][window_name]["latest"] = latest_info
            run["windows"][window_name]["save_history"] = copy.deepcopy(window_manifest["save_history"])
            run["windows"][window_name]["train_loss"] = loss
            run["windows"][window_name]["protocol_version"] = protocol
        run_path.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _convert_source_to_mixed_prefix(self, source: Path, *, best_mode: str = "old") -> None:
        """Turn a synthetic old MSE source into a v3 new-outer/old-prefix source.

        With best_mode='old' the best file remains an old-stage best.  With
        best_mode='new' the best is an explicit new-format output whose history
        is still the validated old prefix (at the old best's update).
        """

        run_path = source / "run.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        run["train_loss"] = "mse"
        run["protocol_version"] = "v1.0"
        for window_name in ("T2", "T10"):
            window_dir = source / "windows" / window_name
            best_path = window_dir / "best.pt"
            latest_path = window_dir / "latest.pt"
            latest = torch.load(latest_path, map_location="cpu", weights_only=False)
            old_latest_sha = pilot_training._sha256_file(latest_path)
            prefix = pilot_training._build_legacy_prefix(
                latest["train_history"],
                source_checkpoint_sha256=old_latest_sha,
                source_updates_done=int(latest["updates_done"]),
                source_run_id=latest.get("run_id"),
                mechanism="SYN-01",
                window=window_name,
            )
            for part in (latest, latest["identity"], latest["config"]):
                part["train_loss"] = "mse"
                part["protocol_version"] = "v1.0"
            latest["legacy_history_prefix"] = prefix
            if best_mode == "new":
                best = torch.load(best_path, map_location="cpu", weights_only=False)
                for part in (best, best["identity"], best["config"]):
                    part["train_loss"] = "mse"
                    part["protocol_version"] = "v1.0"
                best["legacy_history_prefix"] = copy.deepcopy(prefix)
                best["train_history"] = copy.deepcopy(latest["train_history"])
                best["updates_done"] = int(latest["updates_done"])
                torch.save(best, best_path)
            best_sha = pilot_training._sha256_file(best_path)
            best_info = copy.deepcopy(latest["best"]["metadata"])
            best_info["sha256"] = best_sha
            latest["best"]["metadata"] = copy.deepcopy(best_info)
            latest["best"]["sha256"] = best_sha
            latest["save_history"] = [
                {**entry, "sha256": best_sha} if entry["selector"] == "best" else entry
                for entry in latest["save_history"]
            ]
            torch.save(latest, latest_path)
            latest_sha = pilot_training._sha256_file(latest_path)
            latest_info = {
                "role": "latest",
                "relative_path": f"windows/{window_name}/latest.pt",
                "sha256": latest_sha,
            }
            (window_dir / "train_log.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in latest["train_history"]),
                encoding="utf-8",
            )
            window_manifest_path = window_dir / "window.json"
            window_manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
            window_manifest["train_loss"] = "mse"
            window_manifest["protocol_version"] = "v1.0"
            window_manifest["legacy_history_prefix"] = prefix
            window_manifest["best"] = copy.deepcopy(best_info)
            window_manifest["latest"] = latest_info
            window_manifest["save_history"] = [
                {**entry, "sha256": best_sha} if entry["selector"] == "best" else {**entry, "sha256": latest_sha}
                for entry in window_manifest["save_history"]
            ]
            window_manifest_path.write_text(
                json.dumps(window_manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            run["windows"][window_name]["best"] = copy.deepcopy(best_info)
            run["windows"][window_name]["latest"] = latest_info
            run["windows"][window_name]["save_history"] = copy.deepcopy(window_manifest["save_history"])
            run["windows"][window_name]["train_loss"] = "mse"
            run["windows"][window_name]["protocol_version"] = "v1.0"
            run["windows"][window_name]["legacy_history_prefix"] = prefix
        run_path.write_text(json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _convert_source_to_bce(self, source: Path) -> None:
        self._convert_source_to_new_format(source, "bce_logits")

    def test_cli_train_loss_default_and_no_cuda_fallback(self) -> None:
        from tools import c4b_pilot

        parser = c4b_pilot.build_parser()
        self.assertEqual(parser.parse_args(["--output", "x"]).train_loss, "mse")
        self.assertEqual(parser.parse_args(["--output", "x", "--train-loss", "bce_logits"]).train_loss, "bce_logits")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(
                c4b_pilot.main(
                    [
                        "--mode", "pilot-train", "--mechanism", "SYN-01", "--device", "cpu",
                        "--train-loss", "bce_logits", "--output", str(root / "cpu"),
                    ]
                ),
                1,
            )
            self.assertFalse((root / "cpu").exists())

    def test_bce_failure_record_carries_loss_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window = pilot_training.PilotWindow(
                self.plan2,
                2,
                self._config(loss="bce_logits", target=1, eval_every=1),
                pilot_data.PilotDataset(self.plan2),
                root / "fail",
                model_factory=lambda seed: NaNTinyLogits(seed),
                optimizer_factory=tiny_logits_optimizer,
            )
            with self.assertRaises(Exception):
                window.train(1)
            failure = json.loads((root / "fail" / "windows" / "T2" / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["train_loss"], "bce_logits")
            self.assertEqual(failure["protocol_version"], "v1.1")
            self.assertEqual(failure["stage"], "training")


if __name__ == "__main__":
    unittest.main()
