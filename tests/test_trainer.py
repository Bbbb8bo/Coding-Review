"""C2 ConvLSTM/trainer interface tests.

Torch tests are skipped when PyTorch is unavailable so upstream standard-library
test discovery remains usable. The no-torch test at the end verifies that C2
code fails with a clear dependency error when directly used.
"""

from __future__ import annotations

import inspect
import json
import math
import random
import tempfile
import unittest
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover - exercised in the no-torch env
    torch = None

from temporal_review import convlstm, trainer
from temporal_review.convlstm import ConvLSTM, ConvLSTMError
from temporal_review.trainer import (
    TrainConfig,
    Trainer,
    TrainingError,
    make_batches,
    make_model,
    make_optimizer,
    seed_training,
)

HAS_TORCH = torch is not None
DATA_ID = {"dataset": "unit-fixture", "sample_ids": ["s0", "s1"], "window": 2}
SOURCE_INFO = {"upstream_commit": "292c0472d2d3f503aa933e7b07dd0773dcde9423", "new_code": ["trainer.py"]}


def _x(batch: int = 1, steps: int = 2, seed: int = 11) -> "torch.Tensor":
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((batch, steps, 1, 64, 64), generator=generator, dtype=torch.float32)


def _y(batch: int = 1, seed: int = 12) -> "torch.Tensor":
    generator = torch.Generator().manual_seed(seed)
    return torch.rand((batch, 10, 1, 64, 64), generator=generator, dtype=torch.float32)


def _assert_nested_equal(test: unittest.TestCase, first, second) -> None:
    if torch is not None and torch.is_tensor(first) and torch.is_tensor(second):
        test.assertTrue(torch.equal(first, second))
        return
    if isinstance(first, Mapping) and isinstance(second, Mapping):
        test.assertEqual(set(first), set(second))
        for key in first:
            _assert_nested_equal(test, first[key], second[key])
        return
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for left, right in zip(first, second):
            _assert_nested_equal(test, left, right)
        return
    test.assertEqual(first, second)


def _make_trainer(
    *,
    context_length: int = 2,
    seed: int = 2024,
    max_updates: int = 2,
    eval_every: int = 1,
    data_identity: dict | None = None,
) -> Trainer:
    config = TrainConfig(
        seed=seed,
        max_updates=max_updates,
        eval_every=eval_every,
        batch_size=2,
        num_threads=1,
    )
    model = make_model(seed=seed)
    optimizer = make_optimizer(model, config)
    return Trainer(
        model,
        optimizer,
        config=config,
        data_identity=DATA_ID if data_identity is None else data_identity,
        context_length=context_length,
        source_info=SOURCE_INFO,
    )


@unittest.skipUnless(HAS_TORCH, "PyTorch is not available in this interpreter")
class ModelContractTests(unittest.TestCase):
    def test_default_config_and_model_architecture(self):
        defaults = TrainConfig()
        self.assertEqual(defaults.seed, 2024)
        self.assertEqual(defaults.max_updates, 1500)
        self.assertEqual(defaults.eval_every, 150)
        self.assertEqual(defaults.learning_rate, 0.001)
        self.assertEqual(defaults.weight_decay, 0.01)
        self.assertEqual(defaults.batch_size, 8)
        self.assertEqual(defaults.horizon, 10)
        self.assertEqual(defaults.device, "cpu")
        model = make_model(seed=2024)
        architecture = model.architecture()
        self.assertEqual(architecture["class"], "ConvLSTM")
        self.assertEqual(architecture["layers"], 1)
        self.assertEqual(architecture["hidden_channels"], 32)
        self.assertEqual(architecture["kernel_size"], 3)
        self.assertEqual(architecture["output_channels"], 1)
        self.assertEqual(
            architecture["gate_order"],
            ["input", "forget", "output", "cell_candidate"],
        )
        self.assertEqual(architecture["initial_state"], "zeros, newly allocated for every forward call")
        self.assertIn("final encoder hidden state", architecture["decoder_first"])
        self.assertIn("never feed a target", architecture["decoder_recurrence"])
        self.assertFalse(architecture["uses_target_during_forward"])
        self.assertFalse(architecture["teacher_forcing"])
        self.assertFalse(architecture["augmentation"])
        self.assertFalse(architecture["random_inference"])
        self.assertEqual(len(list(model.cell.parameters())), 2)
        self.assertEqual(len(list(model.output_head.parameters())), 2)
        self.assertGreater(model.parameter_count(), 32 * 32 * 9)

    def test_forward_shape_range_window_and_output_head(self):
        model = make_model(seed=2024)
        for steps in (2, 10):
            x = _x(batch=2, steps=steps)
            prediction = model(x)
            self.assertEqual(prediction.shape, (2, 10, 1, 64, 64))
            self.assertEqual(prediction.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(prediction).all()))
            self.assertGreaterEqual(float(prediction.min()), 0.0)
            self.assertLessEqual(float(prediction.max()), 1.0)
        signature = inspect.signature(ConvLSTM.forward)
        self.assertEqual(list(signature.parameters), ["self", "history", "horizon"])
        self.assertNotIn("target", signature.parameters)
        self.assertNotIn("y", signature.parameters)

    def test_batch_independence_and_state_reset_between_forward_calls(self):
        model = make_model(seed=2024)
        x = _x(batch=2, steps=2, seed=31)
        first = model(x)
        second = model(x)
        self.assertTrue(torch.equal(first, second))
        single = torch.cat((model(x[:1]), model(x[1:2])), dim=0)
        self.assertTrue(torch.allclose(first, single, atol=1e-6, rtol=0.0))

    def test_same_seed_same_parameters_but_no_weight_sharing(self):
        first = make_model(seed=2024)
        second = make_model(seed=2024)
        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]))
        with torch.no_grad():
            first.output_head.bias.add_(0.25)
        self.assertFalse(torch.equal(first.output_head.bias, second.output_head.bias))
        self.assertIsNot(first.output_head.weight, second.output_head.weight)

    def test_forward_validation_rejects_shape_and_nonfinite_and_range(self):
        model = make_model(seed=2024)
        for bad in (
            _x(steps=3),
            _x()[:, :, :, :32, :],
            _x() * float("nan"),
            _x() * 2.0,
            _x(batch=0, steps=2),
        ):
            with self.assertRaises(ConvLSTMError):
                model(bad)


@unittest.skipUnless(HAS_TORCH, "PyTorch is not available in this interpreter")
class TrainerContractTests(unittest.TestCase):
    def test_optimizer_contract_and_single_step(self):
        training = _make_trainer()
        self.assertIsInstance(training.optimizer, torch.optim.AdamW)
        before = [parameter.detach().clone() for parameter in training.model.parameters()]
        record = training.train_step({"x": _x(), "y": _y(), "sample_ids": ["s0"]})
        self.assertEqual(record["update"], 1)
        self.assertEqual(training.updates_done, 1)
        self.assertEqual(training.batches_consumed, 1)
        self.assertEqual(training.samples_seen, 1)
        self.assertEqual(training.sample_order, ["s0"])
        self.assertTrue(math.isfinite(record["loss"]))
        self.assertTrue(math.isfinite(record["gradient_norm"]))
        self.assertTrue(any(not torch.equal(a, b.detach()) for a, b in zip(before, training.model.parameters())))
        self.assertTrue(training.optimizer.state_dict()["state"])
        with self.assertRaises(TrainingError):
            bad_config = TrainConfig(learning_rate=0.002, max_updates=1)
            bad_model = make_model(seed=2024)
            Trainer(
                bad_model,
                torch.optim.AdamW(bad_model.parameters(), lr=0.001, weight_decay=0.01),
                config=bad_config,
                data_identity=DATA_ID,
                context_length=2,
            )
        with self.assertRaises(TrainingError):
            bad_model = make_model(seed=2024)
            Trainer(
                bad_model,
                torch.optim.SGD(bad_model.parameters(), lr=0.001),
                config=TrainConfig(max_updates=1),
                data_identity=DATA_ID,
                context_length=2,
            )

    def test_replacing_target_does_not_change_the_prediction_before_the_update(self):
        first = _make_trainer()
        second = _make_trainer()
        x = _x()
        y_first = _y(seed=81)
        y_second = torch.zeros_like(y_first)
        captured_first = []
        captured_second = []
        hook_first = first.model.register_forward_hook(
            lambda module, inputs, output: captured_first.append(output.detach().clone())
        )
        hook_second = second.model.register_forward_hook(
            lambda module, inputs, output: captured_second.append(output.detach().clone())
        )
        try:
            first.train_step({"x": x, "y": y_first})
            second.train_step({"x": x, "y": y_second})
        finally:
            hook_first.remove()
            hook_second.remove()
        self.assertTrue(torch.equal(captured_first[0], captured_second[0]))
        self.assertFalse(torch.equal(y_first, y_second))

    def test_dev_evaluate_has_no_updates_and_batch_order_does_not_change_mse(self):
        training = _make_trainer()
        training.train_step({"x": _x(), "y": _y()})
        snapshot = [parameter.detach().clone() for parameter in training.model.parameters()]
        update_before = training.updates_done
        batch_a = {"x": _x(batch=2, seed=51), "y": _y(batch=2, seed=52)}
        batch_b = {"x": _x(batch=1, seed=53), "y": _y(batch=1, seed=54)}
        first = training.evaluate([batch_a, batch_b])
        second = training.evaluate([batch_b, batch_a])
        self.assertEqual(training.updates_done, update_before)
        self.assertEqual(first["samples"], 3)
        self.assertEqual(first["batches"], 2)
        self.assertAlmostEqual(first["mse"], second["mse"], places=7)
        self.assertAlmostEqual(first["mae"], second["mae"], places=7)
        for old, new in zip(snapshot, training.model.parameters()):
            self.assertTrue(torch.equal(old, new.detach()))

    def test_tail_batch_is_kept_and_fit_counts_real_updates(self):
        samples = [
            {"x": _x(seed=61), "y": _y(seed=62), "sample_id": "s0"},
            {"x": _x(seed=63), "y": _y(seed=64), "sample_id": "s1"},
            {"x": _x(seed=65), "y": _y(seed=66), "sample_id": "s2"},
        ]
        batches = make_batches(samples, batch_size=2)
        self.assertEqual([batch["x"].shape[0] for batch in batches], [2, 1])
        training = _make_trainer(max_updates=2, data_identity={"sample_ids": ["s0", "s1", "s2"]})
        result = training.fit(batches, max_updates=2)
        self.assertEqual(result["updates_done"], 2)
        self.assertEqual(result["samples_seen"], 3)
        self.assertEqual(result["batches_consumed"], 2)
        self.assertEqual(training.batch_sizes, [2, 1])
        self.assertEqual(training.sample_order, ["s0", "s1", "s2"])

    def test_invalid_batches_empty_eval_and_target_alignment(self):
        training = _make_trainer()
        with self.assertRaises(TrainingError):
            training.train_step({"x": _x(steps=3), "y": _y()})
        with self.assertRaises(TrainingError):
            training.train_step({"x": _x(steps=10), "y": _y()[:, :9]})
        with self.assertRaises(TrainingError):
            training.train_step({"x": _x() * float("nan"), "y": _y()})
        with self.assertRaises(TrainingError):
            training.train_step({"x": _x(), "y": _y() * 2.0})
        with self.assertRaises(TrainingError):
            training.train_step({"x": _x(batch=0), "y": _y(batch=0)})
        with self.assertRaises(TrainingError):
            training.evaluate([])
        with self.assertRaises(TrainingError):
            training.train_step(
                {"x": _x(batch=2), "y": _y(batch=2), "sample_ids": ["only-one"]}
            )

    def test_best_tie_keeps_earlier_and_run_directory_is_not_overwritten(self):
        training = _make_trainer()
        self.assertTrue(training.consider_best(0.5, update=0))
        self.assertFalse(training.consider_best(0.5, update=99))
        self.assertEqual(training.best_update, 0)
        self.assertTrue(training.consider_best(0.4, update=99))
        self.assertEqual(training.best_update, 99)
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "run"
            fresh = _make_trainer(max_updates=1)
            result = fresh.fit(
                [{"x": _x(), "y": _y(), "sample_ids": ["s0"]}],
                max_updates=1,
                dev_batches=[{"x": _x(seed=71), "y": _y(seed=72)}],
                eval_every=1,
                run_dir=run_dir,
            )
            self.assertTrue((run_dir / "latest.pt").is_file())
            self.assertTrue((run_dir / "best.pt").is_file())
            self.assertEqual(result["updates_done"], 1)
            with self.assertRaises(TrainingError):
                fresh.fit(
                    [{"x": _x(), "y": _y()}],
                    max_updates=2,
                    run_dir=run_dir,
                )

    def test_b1_and_b2_samples_can_feed_the_same_trainer(self):
        from temporal_review.occlusion import generate_fixed_group as generate_fixed_syn03
        from temporal_review.synthetic import generate_fixed_group as generate_fixed_syn01

        def sample_batch(sample):
            frames = torch.tensor(list(sample.frames), dtype=torch.float32).reshape(20, 1, 64, 64)
            return {"x": frames[:10][None].clone(), "y": frames[10:20][None].clone()}

        syn01 = generate_fixed_syn01("SYN-01").members[0]
        syn03 = generate_fixed_syn03().members[0]
        for sample in (syn01, syn03):
            training = _make_trainer(context_length=10, max_updates=1)
            batch = sample_batch(sample)
            record = training.train_step(batch)
            self.assertEqual(record["update"], 1)
            self.assertTrue(math.isfinite(record["loss"]))


    def test_short_budget_fails_and_records_completed_expected(self):
        batch = {"x": _x(), "y": _y(), "sample_ids": ["short"]}
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "short"
            training = _make_trainer(max_updates=4, eval_every=2)
            with self.assertRaises(TrainingError) as captured:
                training.fit([], max_updates=4, run_dir=run_dir)
            self.assertEqual(captured.exception.field, "max_updates")
            self.assertIn("0 completed", str(captured.exception))
            self.assertIn("expected 4", str(captured.exception))
            failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["completed_updates"], 0)
            self.assertEqual(failure["expected_updates"], 4)
            self.assertEqual(failure["updates_done"], 0)
        training = _make_trainer(max_updates=4, eval_every=2)
        with self.assertRaises(TrainingError) as captured:
            training.fit([batch], max_updates=4)
        self.assertEqual(captured.exception.field, "max_updates")
        self.assertEqual(training.updates_done, 1)
        self.assertIn("1 completed", str(captured.exception))

    def test_legal_zero_additional_updates_at_target(self):
        batch = {"x": _x(), "y": _y(), "sample_ids": ["zero"]}
        training = _make_trainer(max_updates=2, eval_every=1)
        training.fit([batch, batch], max_updates=2)
        result = training.fit([], max_updates=2)
        self.assertEqual(result["updates_done"], 2)
        self.assertEqual(result["samples_seen"], 2)
        self.assertEqual(training.batches_consumed, 2)

    def test_optimizer_parameter_identity_is_checked_in_new_and_restore_paths(self):
        config = TrainConfig(max_updates=1, eval_every=1, batch_size=1, num_threads=1)
        model = make_model(seed=2024)
        other = make_model(seed=2025)
        parameters = list(model.parameters())
        with self.assertRaises(TrainingError) as captured:
            Trainer(
                model,
                make_optimizer(other, config),
                config=config,
                data_identity=DATA_ID,
                context_length=2,
            )
        self.assertEqual(captured.exception.field, "optimizer.params")
        attempts = [
            ("missing", torch.optim.AdamW(parameters[:-1], lr=0.001, weight_decay=0.01)),
            ("extra", torch.optim.AdamW(parameters + [next(iter(other.parameters()))], lr=0.001, weight_decay=0.01)),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            attempts.append(
                (
                    "duplicate",
                    torch.optim.AdamW(parameters + [parameters[0]], lr=0.001, weight_decay=0.01),
                )
            )
        for label, optimizer in attempts:
            with self.subTest(label=label):
                with self.assertRaises(TrainingError) as captured:
                    Trainer(
                        model,
                        optimizer,
                        config=config,
                        data_identity=DATA_ID,
                        context_length=2,
                    )
                self.assertEqual(captured.exception.field, "optimizer.params")

        with tempfile.TemporaryDirectory() as temporary:
            valid = _make_trainer(max_updates=1, eval_every=1)
            valid.train_step({"x": _x(), "y": _y(), "sample_ids": ["s0"]})
            path = Path(temporary) / "valid.pt"
            valid.save_checkpoint(path)
            fresh_model = make_model(seed=2024)
            wrong_optimizer = make_optimizer(other, config)
            with self.assertRaises(TrainingError) as captured:
                Trainer.load_checkpoint(
                    path,
                    model=fresh_model,
                    optimizer=wrong_optimizer,
                    config=TrainConfig(max_updates=2, eval_every=1, batch_size=2, num_threads=1),
                    data_identity=DATA_ID,
                    context_length=2,
                )
            self.assertEqual(captured.exception.field, "optimizer.params")

    def test_nonfinite_and_bool_training_numbers_are_rejected(self):
        for value in (True, False, float("nan"), float("inf"), float("-inf"), 0, -1):
            with self.subTest(learning_rate=value):
                with self.assertRaises(TrainingError):
                    TrainConfig(learning_rate=value)
        for value in (True, False, float("nan"), float("inf"), float("-inf"), -1):
            with self.subTest(weight_decay=value):
                with self.assertRaises(TrainingError):
                    TrainConfig(weight_decay=value)
        legal = TrainConfig(learning_rate=0.001, weight_decay=0.0)
        model = make_model(seed=2024)
        optimizer = make_optimizer(model, legal)
        optimizer.param_groups[0]["lr"] = float("nan")
        with self.assertRaises(TrainingError) as captured:
            Trainer(model, optimizer, config=legal, data_identity=DATA_ID, context_length=2)
        self.assertEqual(captured.exception.field, "optimizer.lr")
        model = make_model(seed=2024)
        optimizer = make_optimizer(model, legal)
        optimizer.param_groups[0]["weight_decay"] = float("inf")
        with self.assertRaises(TrainingError) as captured:
            Trainer(model, optimizer, config=legal, data_identity=DATA_ID, context_length=2)
        self.assertEqual(captured.exception.field, "optimizer.weight_decay")
        model = make_model(seed=2024)
        optimizer = make_optimizer(model, legal)
        optimizer.param_groups[0]["lr"] = True
        with self.assertRaises(TrainingError):
            Trainer(model, optimizer, config=legal, data_identity=DATA_ID, context_length=2)

    def test_new_run_entry_seeds_python_random_and_torch_before_initialization(self):
        config = TrainConfig(max_updates=1, eval_every=1, batch_size=1, num_threads=1)
        first = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        first_python_state = random.getstate()
        first_torch_state = torch.get_rng_state().clone()
        first_model_state = {key: value.detach().clone() for key, value in first.model.state_dict().items()}
        first_python_draw = random.random()
        first_torch_draw = torch.rand(1).clone()
        second = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        self.assertEqual(first_python_state, random.getstate())
        self.assertTrue(torch.equal(first_torch_state, torch.get_rng_state()))
        self.assertEqual(first_python_draw, random.random())
        self.assertTrue(torch.equal(first_torch_draw, torch.rand(1)))
        for key, value in first_model_state.items():
            self.assertTrue(torch.equal(value, second.model.state_dict()[key]))

    def test_evaluate_rejects_nonfinite_predictions(self):
        training = _make_trainer(max_updates=1, eval_every=1)
        with torch.no_grad():
            next(training.model.parameters()).fill_(float("nan"))
        with self.assertRaises(TrainingError) as captured:
            training.evaluate([{"x": _x(), "y": _y()}])
        self.assertEqual(captured.exception.field, "prediction")


@unittest.skipUnless(HAS_TORCH, "PyTorch is not available in this interpreter")
class ContinuationTests(unittest.TestCase):
    def _batch(self, seed: int, sample_id: str) -> dict:
        return {"x": _x(seed=seed), "y": _y(seed=seed + 1), "sample_ids": [sample_id]}

    def test_exact_continuation_with_new_model_and_optimizer(self):
        batches = [self._batch(101, "a"), self._batch(102, "b"), self._batch(103, "c")]
        dev = [self._batch(104, "dev")]
        continuous = _make_trainer(max_updates=2, eval_every=1)
        continuous.fit(batches, max_updates=2, dev_batches=dev, eval_every=1)

        split = _make_trainer(max_updates=1, eval_every=1)
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "split"
            split.fit(batches[:1], max_updates=1, dev_batches=dev, eval_every=1, run_dir=run_dir)
            checkpoint = run_dir / "latest.pt"
            restored = _make_trainer(max_updates=2, eval_every=1)
            loaded = Trainer.load_checkpoint(
                checkpoint,
                model=restored.model,
                optimizer=restored.optimizer,
                config=restored.config,
                data_identity=DATA_ID,
                context_length=2,
                source_info=SOURCE_INFO,
            )
            result = loaded.fit(batches, max_updates=2, dev_batches=dev, eval_every=1)
            self.assertEqual(result["updates_done"], 2)
            self.assertEqual(loaded.sample_order, continuous.sample_order)
            self.assertEqual(loaded.samples_seen, continuous.samples_seen)
            self.assertEqual(loaded.batches_consumed, continuous.batches_consumed)
            self.assertEqual(loaded.records, continuous.records)
            for key, value in continuous.model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.model.state_dict()[key]))
            for first, second in zip(continuous.model.parameters(), loaded.model.parameters()):
                self.assertTrue(torch.equal(first, second))
            self.assertTrue(torch.equal(continuous.model(_x(batch=2, steps=10)), loaded.model(_x(batch=2, steps=10))))
            self.assertEqual(continuous.best_update, loaded.best_update)

    def test_checkpoint_mismatches_and_untrusted_payloads_fail(self):
        training = _make_trainer()
        training.train_step({"x": _x(), "y": _y(), "sample_ids": ["s0"]})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            training.save_checkpoint(path)
            model = make_model(seed=2024)
            config = TrainConfig(max_updates=2, eval_every=1, batch_size=2)
            optimizer = make_optimizer(model, config)
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(
                    path,
                    model=make_model(seed=2024),
                    optimizer=make_optimizer(model, config),
                    config=replace(config, learning_rate=0.002),
                    data_identity=DATA_ID,
                    context_length=2,
                )
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    data_identity={"different": True},
                    context_length=2,
                )
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    data_identity=DATA_ID,
                    context_length=10,
                )
            bad = torch.load(path, map_location="cpu", weights_only=False)
            bad["kind"] = "not-a-c2-checkpoint"
            bad_path = Path(temporary) / "bad.pt"
            torch.save(bad, bad_path)
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(
                    bad_path,
                    model=make_model(seed=2024),
                    optimizer=make_optimizer(model, config),
                    config=config,
                    data_identity=DATA_ID,
                    context_length=2,
                )

    def test_same_seed_replay_and_fit_budget_override(self):
        batches = [self._batch(201, "a"), self._batch(202, "b")]
        first = _make_trainer(max_updates=2)
        first.fit(batches, max_updates=2)
        second = _make_trainer(max_updates=2)
        second.fit(batches, max_updates=2)
        self.assertEqual(first.records, second.records)
        for key, value in first.model.state_dict().items():
            self.assertTrue(torch.equal(value, second.model.state_dict()[key]))
        no_train = _make_trainer(max_updates=2)
        result = no_train.fit([], max_updates=0)
        self.assertEqual(result["updates_done"], 0)
        self.assertEqual(result["samples_seen"], 0)


    def test_paused_run_uses_only_global_selection_grid(self):
        config = TrainConfig(max_updates=4, eval_every=2, batch_size=1, num_threads=1)
        x = torch.zeros((1, 2, 1, 64, 64))
        y = torch.zeros((1, 10, 1, 64, 64))
        batch = {"x": x, "y": y, "sample_ids": ["s1"]}

        def fresh() -> Trainer:
            return Trainer.new(config=config, data_identity=DATA_ID, context_length=2)

        reference = fresh()
        reference.train_step(batch)
        with torch.no_grad():
            dev = (x, reference.model(x).detach())
        full = fresh()
        full_result = full.fit(
            [batch] * 4,
            max_updates=4,
            dev_batches=dev,
            eval_initial=False,
        )
        with tempfile.TemporaryDirectory() as temporary:
            prefix_dir = Path(temporary) / "prefix"
            prefix = fresh()
            prefix_result = prefix.fit(
                [batch] * 4,
                max_updates=1,
                dev_batches=dev,
                eval_initial=False,
                run_dir=prefix_dir,
            )
            self.assertIsNone(prefix_result["best"])
            self.assertIsNone(prefix_result["best_update"])
            self.assertTrue((prefix_dir / "latest.pt").is_file())
            self.assertFalse((prefix_dir / "best.pt").exists())
            self.assertEqual(prefix_result["dev_evaluations"][-1]["update"], 1)
            self.assertFalse(prefix_result["dev_evaluations"][-1]["selection"])
            self.assertEqual(prefix_result["dev_evaluations"][-1]["mse"], 0.0)
            loaded_model = make_model(seed=2024)
            loaded_optimizer = make_optimizer(loaded_model, config)
            restored = Trainer.load_checkpoint(
                prefix_result["latest"],
                model=loaded_model,
                optimizer=loaded_optimizer,
                config=config,
                data_identity=DATA_ID,
                context_length=2,
            )
            restored_result = restored.fit(
                [batch] * 4,
                max_updates=4,
                dev_batches=dev,
                eval_initial=False,
            )
        self.assertEqual(full_result["best_update"], 2)
        self.assertEqual(restored_result["best_update"], 2)
        self.assertEqual(full_result["dev_evaluations"][0]["update"], 2)
        self.assertTrue(full_result["dev_evaluations"][0]["selection"])
        self.assertEqual(full_result["dev_evaluations"][1]["update"], 4)
        self.assertTrue(full_result["dev_evaluations"][1]["selection"])
        self.assertEqual(restored_result["dev_evaluations"][0]["update"], 2)
        self.assertTrue(restored_result["dev_evaluations"][0]["selection"])
        _assert_nested_equal(self, full.model.state_dict(), restored.model.state_dict())
        _assert_nested_equal(self, full.optimizer.state_dict(), restored.optimizer.state_dict())
        _assert_nested_equal(self, full.best_model_state, restored.best_model_state)
        _assert_nested_equal(self, full.best_optimizer_state, restored.best_optimizer_state)
        self.assertEqual(full.best_update, restored.best_update)
        with torch.no_grad():
            self.assertTrue(torch.equal(full.model(x), restored.model(x)))

    def test_resume_with_insufficient_remaining_batches_fails(self):
        batch = {"x": _x(), "y": _y(), "sample_ids": ["resume"]}
        config = TrainConfig(max_updates=2, eval_every=2, batch_size=1, num_threads=1)
        training = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        training.fit([batch, batch], max_updates=2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.pt"
            training.save_checkpoint(path)
            model = make_model(seed=2024)
            optimizer = make_optimizer(model, config)
            loaded = Trainer.load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                config=config,
                data_identity=DATA_ID,
                context_length=2,
            )
            run_dir = Path(temporary) / "insufficient"
            with self.assertRaises(TrainingError) as captured:
                loaded.fit([batch] * 3, max_updates=4, run_dir=run_dir)
            self.assertEqual(captured.exception.field, "max_updates")
            self.assertEqual(loaded.updates_done, 3)
            failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["completed_updates"], 3)
            self.assertEqual(failure["expected_updates"], 4)

    def test_eval_interval_mismatch_and_explicit_override_with_target_extension(self):
        batch = {"x": _x(), "y": _y(), "sample_ids": ["interval"]}
        config = TrainConfig(max_updates=1, eval_every=2, batch_size=1, num_threads=1)
        training = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        training.fit([batch], max_updates=1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "interval.pt"
            training.save_checkpoint(path)
            extended_config = replace(config, max_updates=2, eval_every=3)
            model = make_model(seed=2024)
            wrong_optimizer = make_optimizer(model, extended_config)
            with self.assertRaises(TrainingError) as captured:
                Trainer.load_checkpoint(
                    path,
                    model=model,
                    optimizer=wrong_optimizer,
                    config=extended_config,
                    data_identity=DATA_ID,
                    context_length=2,
                )
            self.assertEqual(captured.exception.field, "checkpoint.eval_every")
            model = make_model(seed=2024)
            optimizer = make_optimizer(model, extended_config)
            loaded = Trainer.load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                config=extended_config,
                data_identity=DATA_ID,
                context_length=2,
                eval_every_override=2,
            )
            self.assertEqual(loaded.eval_every, 2)
            result = loaded.fit([batch, batch], max_updates=2)
            self.assertEqual(result["updates_done"], 2)
            self.assertEqual(result["eval_every"], 2)

    def test_fit_eval_interval_override_is_saved_and_loaded_with_explicit_override(self):
        batch = {"x": _x(), "y": _y(), "sample_ids": ["override"]}
        config = TrainConfig(max_updates=1, eval_every=2, batch_size=1, num_threads=1)
        training = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        result = training.fit([batch], max_updates=1, eval_every=1)
        self.assertEqual(result["eval_every"], 1)
        self.assertEqual(training.eval_every, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "override.pt"
            training.save_checkpoint(path)
            model = make_model(seed=2024)
            optimizer = make_optimizer(model, config)
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(
                    path,
                    model=model,
                    optimizer=optimizer,
                    config=config,
                    data_identity=DATA_ID,
                    context_length=2,
                )
            model = make_model(seed=2024)
            optimizer = make_optimizer(model, config)
            loaded = Trainer.load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                config=config,
                data_identity=DATA_ID,
                context_length=2,
                eval_every_override=1,
            )
            self.assertEqual(loaded.eval_every, 1)

    def test_reject_nonfinite_lr_in_restored_optimizer(self):
        config = TrainConfig(eval_every=2)
        trainer = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save_checkpoint(Path(directory) / "original.pt")
            state = torch.load(path, map_location="cpu", weights_only=False)
            state["optimizer_state"]["param_groups"][0]["lr"] = float("nan")
            modified = Path(directory) / "modified.pt"
            torch.save(state, modified)
            model = make_model()
            with self.assertRaises(TrainingError) as error:
                Trainer.load_checkpoint(
                    modified, model=model, optimizer=make_optimizer(model, config),
                    config=config, data_identity=DATA_ID, context_length=2,
                )
            self.assertEqual(error.exception.field, "optimizer.lr")

    def test_recheck_optimizer_before_update(self):
        config = TrainConfig()
        trainer = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        trainer.optimizer.param_groups[0]["params"] = list(make_model().parameters())
        with self.assertRaises(TrainingError) as error:
            trainer.train_step((_x(), _y()))
        self.assertEqual(error.exception.field, "optimizer.params")
        self.assertEqual(trainer.updates_done, 0)

    def test_cannot_override_saved_selection_grid(self):
        config = TrainConfig(eval_every=2)
        trainer = Trainer.new(config=config, data_identity=DATA_ID, context_length=2)
        with tempfile.TemporaryDirectory() as directory:
            path = trainer.save_checkpoint(Path(directory) / "interval.pt")
            model = make_model()
            optimizer = make_optimizer(model, config)
            kwargs = dict(model=model, optimizer=optimizer, config=config,
                          data_identity=DATA_ID, context_length=2)
            with self.assertRaises(TrainingError):
                Trainer.load_checkpoint(path, **kwargs, eval_every_override=1)
            restored = Trainer.load_checkpoint(path, **kwargs)
            with self.assertRaises(TrainingError):
                restored.fit([], max_updates=0, eval_every=1)

    def test_python_random_state_roundtrip_and_same_seed_replay(self):
        training = _make_trainer(max_updates=1, eval_every=1)
        random.random()
        torch.rand(1)
        training.train_step({"x": _x(), "y": _y(), "sample_ids": ["rng"]})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rng.pt"
            training.save_checkpoint(path)
            expected_python = random.getstate()
            expected_torch = torch.get_rng_state().clone()
            model = make_model(seed=2024)
            optimizer = make_optimizer(model, training.config)
            loaded = Trainer.load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                config=training.config,
                data_identity=DATA_ID,
                context_length=2,
            )
            self.assertEqual(random.getstate(), expected_python)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_torch))
            seed_training(2024)
            first_draw = random.random()
            seed_training(2024)
            self.assertEqual(first_draw, random.random())


class MissingTorchTests(unittest.TestCase):
    @unittest.skipIf(HAS_TORCH, "This branch is for a no-torch interpreter")
    def test_no_torch_dependency_error_is_clear_and_no_model_is_built(self):
        with self.assertRaises(ConvLSTMError) as captured:
            ConvLSTM()
        self.assertEqual(captured.exception.field, "dependency")
        self.assertIn("PyTorch", captured.exception.problem)
        with self.assertRaises(ConvLSTMError):
            make_model(seed=2024)


if __name__ == "__main__":
    unittest.main()
