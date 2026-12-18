"""C4b-1 v2 calibration preflight, failure, batching and peak tests.

The only optional dependency for this module is torch. Missing torch skips
these tests; any missing required dependency or module import error is raised
rather than silently skipping the whole suite.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None
    TORCH_IMPORT_ERROR = str(error)
else:
    TORCH_IMPORT_ERROR = ""

if torch is not None:
    import numpy as np
    from temporal_review import c4b_calibration as cal
    from temporal_review.trainer import TrainConfig, make_model, make_optimizer
    from tools import c4b_calibrate as cli
else:  # pragma: no cover - dependency-free discovery only
    np = None
    cal = None
    cli = None


def _outputs(test: unittest.TestCase) -> Path:
    context = tempfile.TemporaryDirectory()
    test.addCleanup(context.cleanup)
    return Path(context.name) / "out"


if torch is not None:

    class Toy(torch.nn.Module):
        def __init__(self, seed: int = 2024, events: list | None = None):
            super().__init__()
            self.events = events
            self.p = torch.nn.Parameter(torch.tensor([0.05]))

        def forward(self, x):
            if self.events is not None:
                self.events.append(("train" if self.training else "inference", len(x)))
            return torch.sigmoid(self.p).view(1, 1, 1, 1, 1).expand(len(x), 10, 1, 64, 64)

    class OOMToy(Toy):
        def forward(self, x):
            raise torch.cuda.OutOfMemoryError("simulated CPU-side OOM")

    class ValidationNaNToy(Toy):
        def forward(self, x):
            output = super().forward(x)
            if not self.training:
                return output * float("nan")
            return output

    class RecordingDevice(cal.DeviceRuntime):
        def __init__(self) -> None:
            super().__init__("cpu")
            self.simulated = True
            self.memory_calls = 0
            self.events: list[str] = []

        def synchronize(self) -> None:
            self.events.append("sync")
            super().synchronize()

        def reset_peak_memory_stats(self) -> None:
            self.events.append("reset")
            super().reset_peak_memory_stats()

        def memory_stats(self):
            self.events.append("memory")
            self.memory_calls += 1
            return super().memory_stats()


def _toy_factory(cls=Toy, events=None):
    def factory(*, seed):
        return cls(seed=seed, events=events)
    return factory


def _toy_digest() -> str:
    return cal.state_digest(Toy())


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def test_plan_has_four_paired_conditions_and_explicit_metadata(self) -> None:
        plan, samples = cal.build_plan(
            mode="cpu-smoke",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        self.assertEqual([condition.name for condition in plan.conditions], [
            "SYN-01_T2", "SYN-01_T10", "SYN-03_T2", "SYN-03_T10",
        ])
        self.assertEqual(plan.max_updates, 1)
        self.assertEqual(plan.effective_batch, 8)
        self.assertEqual(plan.physical_batch, 3)
        self.assertEqual(plan.budget_formula["hand_worked_examples"]["four_start_segments"], 6080)
        for mechanism in ("SYN-01", "SYN-03"):
            short = next(c for c in plan.conditions if c.mechanism == mechanism and c.context_length == 2)
            long = next(c for c in plan.conditions if c.mechanism == mechanism and c.context_length == 10)
            self.assertEqual(short.initialization_digest, long.initialization_digest)
            self.assertEqual(short.sample_order, long.sample_order)
            self.assertEqual(
                [batch.sample_ids for batch in short.batches],
                [batch.sample_ids for batch in long.batches],
            )
            self.assertEqual(
                [batch.target_digest for batch in short.batches],
                [batch.target_digest for batch in long.batches],
            )
            for batch in short.batches:
                self.assertEqual(len(batch.sample_ids), 8)
                self.assertEqual(len(set(batch.sample_ids)), 8)
            for metadata in short.sample_metadata:
                self.assertEqual(metadata["split"], "train")
                self.assertEqual(metadata["origin"], 9)
                self.assertEqual(metadata["target_ids"], list(range(10, 20)))
        for sample in samples.values():
            self.assertEqual(sample.split, "train")
            self.assertEqual(sample.target_ids, tuple(range(sample.origin + 1, sample.origin + 11)))
            self.assertIn(sample.mechanism, ("SYN-01", "SYN-03"))

    def test_paired_validation_rejects_different_sample_order(self) -> None:
        plan, _ = cal.build_plan(
            mode="dry-run",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        changed = replace(
            plan.conditions[1],
            sample_order=tuple(reversed(plan.conditions[1].sample_order)),
        )
        conditions = (plan.conditions[0], changed, plan.conditions[2], plan.conditions[3])
        with self.assertRaises(cal.CalibrationError) as error:
            cal.validate_paired_plan(replace(plan, conditions=conditions))
        self.assertIn(error.exception.field, ("sample_order", "paired_plan"))

    def test_duplicate_output_and_dry_run_no_weights(self) -> None:
        plan, _ = cal.build_plan(
            mode="dry-run",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        root = _outputs(self)
        payload = cal.write_plan(plan, root)
        self.assertTrue(payload["dry_run_no_training"])
        self.assertEqual(list(root.rglob("*.pt")), [])
        with self.assertRaises(cal.CalibrationError) as error:
            cal.write_plan(plan, root)
        self.assertEqual(error.exception.field, "output_root")

    def test_missing_gpu_is_not_silently_cpu(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaises(cal.CalibrationError) as error:
                cal.DeviceRuntime("cuda")
        self.assertEqual(error.exception.field, "device")

    def test_gpu_cli_refuses_without_gpu(self) -> None:
        root = _outputs(self)
        stderr = io.StringIO()
        with mock.patch("torch.cuda.is_available", return_value=False):
            with contextlib.redirect_stderr(stderr):
                code = cli.main([
                    "--mode", "gpu-calibrate", "--device", "cuda",
                    "--output", str(root), "--train-group-limit", "8",
                ])
        self.assertNotEqual(code, 0)
        self.assertFalse(root.exists())
        self.assertIn("CUDA requested", stderr.getvalue())

    def test_default_cli_is_dry_run_without_training_weights(self) -> None:
        root = _outputs(self)
        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(["--device", "cpu", "--output", str(root)])
        self.assertEqual(code, 0)
        self.assertTrue((root / "calibration_plan.json").is_file())
        self.assertEqual(list(root.rglob("*.pt")), [])
        self.assertFalse((root / "SYN-01_T2").exists())

    def test_fresh_models_and_optimizers_share_digest_but_are_independent(self) -> None:
        first = make_model(seed=cal.SEED)
        second = make_model(seed=cal.SEED)
        self.assertIsNot(first, second)
        self.assertEqual(cal.state_digest(first), cal.state_digest(second))
        self.assertTrue(
            set(id(parameter) for parameter in first.parameters()).isdisjoint(
                set(id(parameter) for parameter in second.parameters())
            )
        )
        config = TrainConfig(
            seed=cal.SEED,
            max_updates=50,
            eval_every=50,
            learning_rate=cal.LEARNING_RATE,
            weight_decay=cal.WEIGHT_DECAY,
            batch_size=cal.EFFECTIVE_BATCH,
            horizon=cal.HORIZON,
            device="cpu",
            num_threads=1,
        )
        self.assertIsNot(make_optimizer(first, config), make_optimizer(second, config))


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def _base(self):
        return cal.build_plan(
            mode="cpu-smoke",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )

    def _preflight_failure(self, plan, samples, expected_fields, *, model_factory=None):
        root = _outputs(self)
        called: list[int] = []

        def no_model(*, seed):
            called.append(seed)
            raise AssertionError("model must not be constructed before preflight succeeds")

        result = cal.run_calibration(
            plan,
            samples,
            device=cal.DeviceRuntime("cpu"),
            output_root=root,
            model_factory=no_model if model_factory is None else model_factory,
            measure_validation=False,
            measure_save=False,
        )
        self.assertTrue(result["failed"])
        self.assertTrue(result["preflight_failed"])
        self.assertFalse(called)
        self.assertEqual(result["completed_conditions"], [])
        failure = result["failure"]
        self.assertIn(failure["field"], expected_fields)
        self.assertEqual(failure["attempted_updates"], 0)
        self.assertEqual(failure["completed_updates"], 0)
        self.assertEqual(failure["stage"], "preflight")
        self.assertTrue((root / "preflight_failure.json").is_file())
        self.assertTrue((root / "calibration_run.json").is_file())
        self.assertEqual(
            sorted(path.name for path in root.iterdir()),
            ["calibration_run.json", "preflight_failure.json"],
        )
        json.loads((root / "calibration_run.json").read_text(encoding="utf-8"))
        return result, root

    def _samples_with(self, samples, sample_id, replacement):
        mutated = dict(samples)
        mutated[sample_id] = replacement(samples[sample_id])
        return mutated

    def test_preflight_rejects_empty_missing_and_duplicate_conditions(self) -> None:
        plan, samples = self._base()
        cases = [
            replace(plan, conditions=()),
            replace(plan, conditions=plan.conditions[:3]),
            replace(plan, conditions=(
                plan.conditions[0],
                plan.conditions[1],
                plan.conditions[2],
                replace(plan.conditions[3], name=plan.conditions[2].name),
            )),
            replace(plan, conditions=(
                plan.conditions[0],
                plan.conditions[1],
                replace(plan.conditions[2], name="SYN-01_T3"),
                plan.conditions[3],
            )),
        ]
        for case in cases:
            self._preflight_failure(case, samples, {"conditions"})

    def test_preflight_rejects_mode_seed_batch_window_settings(self) -> None:
        plan, samples = self._base()
        cases = [
            (replace(plan, mode="dry-run"), "mode"),
            (replace(plan, seed=2025), "seed"),
            (replace(plan, effective_batch=7), "effective_batch"),
            (replace(plan, physical_batch=9), "physical_batch"),
            (replace(plan, max_updates=2), "max_updates"),
            (
                replace(
                    plan,
                    conditions=(
                        replace(plan.conditions[0], physical_batch=2),
                        *plan.conditions[1:],
                    ),
                ),
                "plan_condition",
            ),
        ]
        for case, field in cases:
            self._preflight_failure(case, samples, {field})

    def test_preflight_rejects_batch_order_count_and_pair_reorder(self) -> None:
        plan, samples = self._base()
        first = plan.conditions[0]
        cases = [
            (
                replace(
                    plan,
                    conditions=(
                        replace(first, batches=(replace(first.batches[0], update=2),)),
                        *plan.conditions[1:],
                    ),
                ),
                "batch_order",
            ),
            (
                replace(
                    plan,
                    conditions=(
                        replace(first, batches=(replace(first.batches[0], sample_ids=first.batches[0].sample_ids[:7]),)),
                        *plan.conditions[1:],
                    ),
                ),
                "accumulation",
            ),
            (
                replace(
                    plan,
                    conditions=(
                        replace(first, batches=(replace(first.batches[0], sample_ids=()),)),
                        *plan.conditions[1:],
                    ),
                ),
                "batch",
            ),
            (
                replace(
                    plan,
                    conditions=(
                        replace(first, batches=()),
                        *plan.conditions[1:],
                    ),
                ),
                "budget",
            ),
            (
                replace(
                    plan,
                    conditions=(
                        replace(first, sample_order=tuple(reversed(first.sample_order))),
                        *plan.conditions[1:],
                    ),
                ),
                "sample_order",
            ),
        ]
        for case, field in cases:
            self._preflight_failure(case, samples, {field})

        changed = plan.conditions[1]
        ids = tuple(reversed(changed.batches[0].sample_ids))
        batch = replace(
            changed.batches[0],
            sample_ids=ids,
            target_digest=cal._target_digest(ids, samples),
        )
        unpaired = replace(
            changed,
            batches=(batch,),
            sample_order=ids,
        )
        case = replace(
            plan,
            conditions=(plan.conditions[0], unpaired, plan.conditions[2], plan.conditions[3]),
        )
        self._preflight_failure(case, samples, {"paired_plan"})

    def test_preflight_rejects_coordinated_schedule_changes(self) -> None:
        plan, samples = self._base()
        short, long, *others = plan.conditions
        original = short.batches[0]
        ids = original.sample_ids[::-1]
        for batch in (
            replace(original, sample_ids=ids, target_digest=cal._target_digest(ids, samples)),
            replace(original, batch_id="wrong-batch"),
        ):
            paired = tuple(
                replace(window, batches=(batch,), sample_order=batch.sample_ids)
                for window in (short, long)
            )
            changed = replace(plan, conditions=(*paired, *others))
            self._preflight_failure(changed, samples, {"batch_schedule"})

    def test_preflight_rejects_origin_group_and_metadata(self) -> None:
        plan, samples = self._base()
        sample_id = plan.conditions[0].batches[0].sample_ids[0]
        origin = replace(samples[sample_id], origin=8, target_ids=tuple(range(9, 19)))
        mutated = dict(samples)
        mutated[sample_id] = origin
        self._preflight_failure(plan, mutated, {"sample_identity"})

        other = next(
            sample for sample in samples.values()
            if sample.mechanism == "SYN-03" and sample.sample_id != sample_id
        )
        wrong_group = dict(samples)
        wrong_group[sample_id] = other
        self._preflight_failure(plan, wrong_group, {"sample_identity"})

        source_changed = self._samples_with(
            samples, sample_id, lambda sample: replace(sample, source_id="wrong-source")
        )
        self._preflight_failure(plan, source_changed, {"sample_identity"})

        condition = plan.conditions[0]
        metadata = list(condition.sample_metadata)
        metadata[0] = {**metadata[0], "source_id": "wrong-source"}
        changed_conditions = list(plan.conditions)
        changed_conditions[0] = replace(condition, sample_metadata=tuple(metadata))
        changed_conditions[1] = replace(plan.conditions[1], sample_metadata=tuple(metadata))
        self._preflight_failure(
            replace(plan, conditions=tuple(changed_conditions)),
            samples,
            {"sample_metadata"},
        )

    def test_preflight_rejects_target_pixels_frame_shift_and_history_future(self) -> None:
        plan, samples = self._base()
        sample_id = plan.conditions[0].batches[0].sample_ids[0]
        original = samples[sample_id]

        pixel = original.frames.copy()
        pixel[10, 0, 0, 0] = 1.0 - pixel[10, 0, 0, 0]
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=pixel)),
            {"pixels"},
        )

        shifted = original.frames.copy()
        shifted[10:] = original.frames[9:19]
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=shifted)),
            {"pixels"},
        )

        future = original.frames.copy()
        future[9] = original.frames[10]
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=future)),
            {"pixels"},
        )

        dtype_changed = original.frames.astype(np.float64)
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=dtype_changed)),
            {"pixels"},
        )
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=original.frames[:-1])),
            {"pixels"},
        )
        out_of_range = original.frames.copy()
        out_of_range[0, 0, 0, 0] = 1.5
        self._preflight_failure(
            plan,
            self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=out_of_range)),
            {"pixels"},
        )

    def test_preflight_rejects_hash_and_batch_target_digest_mutations(self) -> None:
        plan, samples = self._base()
        sample_id = plan.conditions[0].batches[0].sample_ids[0]
        source_changed = self._samples_with(
            samples, sample_id, lambda sample: replace(sample, source_sha256="0" * 64)
        )
        self._preflight_failure(plan, source_changed, {"source_sha256"})
        target_changed = self._samples_with(
            samples, sample_id, lambda sample: replace(sample, target_sha256="0" * 64)
        )
        self._preflight_failure(plan, target_changed, {"target_sha256"})

        condition = plan.conditions[0]
        bad_batch = replace(condition.batches[0], target_digest="0" * 64)
        changed_conditions = list(plan.conditions)
        changed_conditions[0] = replace(condition, batches=(bad_batch,))
        changed_conditions[1] = replace(plan.conditions[1], batches=(bad_batch,))
        self._preflight_failure(
            replace(plan, conditions=tuple(changed_conditions)),
            samples,
            {"target_digest"},
        )

    def test_preflight_failure_has_no_model_no_state_no_condition_dir(self) -> None:
        plan, samples = self._base()
        sample_id = plan.conditions[0].batches[0].sample_ids[0]
        pixel = samples[sample_id].frames.copy()
        pixel[10, 0, 0, 0] = 1.0 - pixel[10, 0, 0, 0]
        mutated = self._samples_with(samples, sample_id, lambda sample: replace(sample, frames=pixel))
        result, root = self._preflight_failure(plan, mutated, {"pixels"})
        self.assertEqual(result["failure"]["expected_updates"], 4)
        self.assertEqual(result["failure"]["planned_updates"], 4)
        self.assertEqual(list(root.rglob("*.pt")), [])

    def test_preflight_duplicate_output_is_not_overwritten(self) -> None:
        plan, samples = self._base()
        digest = _toy_digest()
        plan = replace(
            plan,
            initialization_digest=digest,
            conditions=tuple(replace(condition, initialization_digest=digest) for condition in plan.conditions),
        )
        root = _outputs(self)
        first = cal.run_calibration(
            plan,
            samples,
            device=cal.DeviceRuntime("cpu"),
            output_root=root,
            model_factory=_toy_factory(),
        )
        self.assertFalse(first["failed"])
        with self.assertRaises(cal.CalibrationError) as error:
            cal.run_calibration(
                plan,
                samples,
                device=cal.DeviceRuntime("cpu"),
                output_root=root,
                model_factory=_toy_factory(),
            )
        self.assertEqual(error.exception.field, "output_root")


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)

    def _optimizer(self, model):
        return make_optimizer(
            model,
            TrainConfig(
                seed=cal.SEED,
                max_updates=50,
                eval_every=50,
                learning_rate=cal.LEARNING_RATE,
                weight_decay=cal.WEIGHT_DECAY,
                batch_size=cal.EFFECTIVE_BATCH,
                horizon=cal.HORIZON,
                device="cpu",
                num_threads=1,
            ),
        )

    def test_accumulation_matches_full_batch_with_unequal_chunks(self) -> None:
        torch.manual_seed(12345)
        x = torch.rand(8, 10, 1, 64, 64, dtype=torch.float32)
        y = torch.rand(8, 10, 1, 64, 64, dtype=torch.float32) * 0.05
        full_model = make_model(seed=2024)
        chunk_model = make_model(seed=2024)
        full_optimizer = self._optimizer(full_model)
        chunk_optimizer = self._optimizer(chunk_model)
        full_loss, full_grad = cal.accumulate_update(
            full_model, full_optimizer, [(x, y)], effective_batch=8, step=False,
        )
        chunk_loss, chunk_grad = cal.accumulate_update(
            chunk_model,
            chunk_optimizer,
            [(x[:3], y[:3]), (x[3:6], y[3:6]), (x[6:], y[6:])],
            effective_batch=8,
            step=False,
        )
        self.assertAlmostEqual(full_loss, chunk_loss, places=7)
        self.assertAlmostEqual(full_grad, chunk_grad, places=7)
        for left, right in zip(full_model.parameters(), chunk_model.parameters()):
            self.assertTrue(torch.allclose(left.grad, right.grad, atol=1e-7, rtol=1e-6))
        full_optimizer.step()
        chunk_optimizer.step()
        for left, right in zip(full_model.parameters(), chunk_model.parameters()):
            self.assertTrue(torch.allclose(left, right, atol=1e-7, rtol=1e-6))

    def test_wrong_accumulation_step_is_rejected(self) -> None:
        model = make_model(seed=2024)
        optimizer = self._optimizer(model)
        x = torch.zeros(7, 2, 1, 64, 64)
        y = torch.zeros(7, 10, 1, 64, 64)
        with self.assertRaises(cal.CalibrationError) as error:
            cal.accumulate_update(model, optimizer, [(x, y)], effective_batch=8, step=False)
        self.assertEqual(error.exception.field, "accumulation")

    def test_empty_and_bad_sample_batches_are_rejected(self) -> None:
        plan, samples = cal.build_plan(
            mode="dry-run",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        with self.assertRaises(cal.CalibrationError):
            cal._batch_arrays((), samples, 2)
        with self.assertRaises(cal.CalibrationError):
            cal._batch_arrays(("unknown-sample",), samples, 2)

    def test_post_step_model_nonfinite_is_rejected(self) -> None:
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        original = optimizer.step

        def bad_step():
            original()
            with torch.no_grad():
                model.p.fill_(float("nan"))

        optimizer.step = bad_step
        x = torch.zeros(8, 2, 1, 64, 64)
        y = torch.zeros(8, 10, 1, 64, 64)
        with self.assertRaises(cal.CalibrationError) as error:
            cal.accumulate_update(model, optimizer, [(x, y)], effective_batch=8)
        self.assertEqual(error.exception.field, "post_step_model")

    def test_post_step_optimizer_state_nonfinite_is_rejected(self) -> None:
        model = Toy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        original = optimizer.step

        def bad_step():
            original()
            optimizer.state[model.p]["bad"] = torch.tensor(float("nan"))

        optimizer.step = bad_step
        x = torch.zeros(8, 2, 1, 64, 64)
        y = torch.zeros(8, 10, 1, 64, 64)
        with self.assertRaises(cal.CalibrationError) as error:
            cal.accumulate_update(model, optimizer, [(x, y)], effective_batch=8)
        self.assertEqual(error.exception.field, "post_step_optimizer")
        self.assertTrue(bool(torch.isfinite(model.p).all()))


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bFailureTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def _toy_base(self):
        plan, samples = cal.build_plan(
            mode="cpu-smoke",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        digest = _toy_digest()
        plan = replace(
            plan,
            initialization_digest=digest,
            conditions=tuple(replace(condition, initialization_digest=digest) for condition in plan.conditions),
        )
        return plan, samples

    def _run(self, plan, samples, **kwargs):
        root = _outputs(self)
        result = cal.run_calibration(
            plan,
            samples,
            device=kwargs.pop("device", cal.DeviceRuntime("cpu")),
            output_root=root,
            model_factory=kwargs.pop("model_factory", _toy_factory()),
            **kwargs,
        )
        return result, root

    def _nan_model_optimizer(self, model, plan):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        original = optimizer.step

        def bad_step():
            original()
            with torch.no_grad():
                model.p.fill_(float("nan"))

        optimizer.step = bad_step
        return optimizer

    def _nan_state_optimizer(self, model, plan):
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        original = optimizer.step

        def bad_step():
            original()
            optimizer.state[model.p]["bad"] = torch.tensor(float("nan"))

        optimizer.step = bad_step
        return optimizer

    def test_simulated_oom_full_plan_stops_without_state(self) -> None:
        plan, samples = self._toy_base()
        result, root = self._run(plan, samples, model_factory=_toy_factory(OOMToy))
        self.assertTrue(result["failed"])
        self.assertFalse(result["preflight_failed"])
        self.assertEqual(result["failure"]["field"], "")
        self.assertEqual(result["attempted_updates"], 1)
        self.assertEqual(result["completed_updates"], 0)
        self.assertEqual(result["completed_conditions"], [])
        self.assertFalse((root / "SYN-01_T2" / "calibration_state.pt").exists())
        self.assertFalse((root / "SYN-01_T10").exists())
        json.loads((root / "calibration_run.json").read_text(encoding="utf-8"))

    def test_post_step_model_nonfinite_rejected_even_without_validation(self) -> None:
        plan, samples = self._toy_base()
        result, root = self._run(
            plan,
            samples,
            optimizer_factory=self._nan_model_optimizer,
            measure_validation=False,
        )
        self.assertTrue(result["failed"])
        self.assertFalse(result["preflight_failed"])
        self.assertEqual(result["failure"]["field"], "post_step_model")
        self.assertEqual(result["failure"]["stage"], "training")
        self.assertEqual(result["failure"]["attempted_updates"], 1)
        self.assertEqual(result["failure"]["completed_updates"], 0)
        self.assertFalse((root / "SYN-01_T2" / "calibration_state.pt").exists())

    def test_post_step_optimizer_state_nonfinite_rejected(self) -> None:
        plan, samples = self._toy_base()
        result, root = self._run(
            plan,
            samples,
            optimizer_factory=self._nan_state_optimizer,
            measure_validation=False,
        )
        self.assertTrue(result["failed"])
        self.assertEqual(result["failure"]["field"], "post_step_optimizer")
        self.assertEqual(result["failure"]["completed_updates"], 0)
        self.assertFalse((root / "SYN-01_T2" / "calibration_state.pt").exists())

    def test_validation_nonfinite_fails_separately(self) -> None:
        plan, samples = self._toy_base()
        result, root = self._run(
            plan,
            samples,
            model_factory=_toy_factory(ValidationNaNToy),
            measure_validation=True,
        )
        self.assertTrue(result["failed"])
        self.assertEqual(result["failure"]["field"], "validation")
        self.assertEqual(result["failure"]["stage"], "validation")
        self.assertEqual(result["failure"]["attempted_updates"], 1)
        self.assertEqual(result["failure"]["completed_updates"], 1)
        self.assertFalse((root / "SYN-01_T2" / "calibration_state.pt").exists())

    def test_cpu_tracemalloc_is_cleaned_after_failure(self) -> None:
        import tracemalloc
        plan, samples = self._toy_base()
        result, _ = self._run(plan, samples, model_factory=_toy_factory(OOMToy))
        self.assertTrue(result["failed"])
        self.assertFalse(tracemalloc.is_tracing())

    def test_multi_step_oom_progress_with_internal_condition_runner(self) -> None:
        plan, samples = cal.build_plan(
            mode="dry-run",
            device="cpu",
            max_updates=2,
            physical_batch=8,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        digest = _toy_digest()
        plan = replace(
            plan,
            initialization_digest=digest,
            conditions=tuple(replace(condition, initialization_digest=digest) for condition in plan.conditions),
        )
        condition = plan.conditions[0]
        calls = {"forward": 0}

        def factory(*, seed):
            model = Toy(seed=seed)
            original = model.forward

            def failing_forward(x):
                calls["forward"] += 1
                if calls["forward"] == 2:
                    raise torch.cuda.OutOfMemoryError("simulated second-step OOM")
                return original(x)

            model.forward = failing_forward
            return model

        root = _outputs(self)
        progress: dict[str, object] = {}
        with self.assertRaises(torch.cuda.OutOfMemoryError):
            cal._run_condition(
                condition,
                plan,
                samples,
                cal.DeviceRuntime("cpu"),
                root,
                progress=progress,
                model_factory=factory,
                measure_validation=False,
                measure_save=False,
            )
        self.assertEqual(progress["attempted_updates"], 2)
        self.assertEqual(progress["completed_updates"], 1)


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bSmokeTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)

    def _toy_smoke(self, *, physical_batch=3, warmup=0):
        plan, samples = cal.build_plan(
            mode="cpu-smoke",
            device="cpu",
            max_updates=1,
            physical_batch=physical_batch,
            train_group_limit=8,
            output_root=_outputs(self),
            warmup_forward_passes=warmup,
        )
        digest = _toy_digest()
        plan = replace(
            plan,
            initialization_digest=digest,
            conditions=tuple(replace(condition, initialization_digest=digest) for condition in plan.conditions),
        )
        return plan, samples

    def _run(self, plan, samples, *, device=None, model_factory=None, **kwargs):
        root = _outputs(self)
        result = cal.run_calibration(
            plan,
            samples,
            device=device or cal.DeviceRuntime("cpu"),
            output_root=root,
            model_factory=model_factory or _toy_factory(),
            **kwargs,
        )
        return result, root

    def test_cpu_smoke_real_model_one_update_and_blank_gpu_metrics(self) -> None:
        plan, samples = cal.build_plan(
            mode="cpu-smoke",
            device="cpu",
            max_updates=1,
            physical_batch=3,
            train_group_limit=8,
            output_root=_outputs(self),
        )
        result, root = self._run(plan, samples, model_factory=make_model)
        self.assertFalse(result["failed"])
        self.assertEqual(len(result["completed_conditions"]), 4)
        for row in result["completed_conditions"]:
            self.assertEqual(row["updates_done"], 1)
            self.assertTrue(row["parameter_changed"])
            self.assertEqual(row["initialization_digest"], plan.initialization_digest)
            self.assertEqual(row["validation_proxy"]["forward_sizes"], [3, 3, 2])
            self.assertEqual(row["validation_proxy"]["samples"], 8)
            self.assertFalse(row["memory"]["gpu_metrics_measured"])
            self.assertIsNone(row["memory"]["gpu_peak_allocated_bytes"])
            self.assertIsNone(row["memory"]["gpu_peak_reserved_bytes"])
            self.assertTrue(row["calibration_only"])
            self.assertTrue(row["not_for_pilot"])
            self.assertTrue(Path(row["save"]["path"]).is_file())
            state = torch.load(row["save"]["path"], map_location="cpu", weights_only=False)
            self.assertTrue(state["calibration_only"])
            self.assertTrue(state["not_for_pilot"])
            self.assertEqual(state["updates_done"], 1)
            self.assertIsNone(state["torch_cuda_rng_state"])
            self.assertIsNotNone(state["torch_cpu_rng_state"])

    def test_warmup_definition_is_effective_batch_chunked(self) -> None:
        plan, samples = self._toy_smoke(physical_batch=3, warmup=1)
        events: list[tuple[str, int]] = []
        result, _ = self._run(plan, samples, model_factory=_toy_factory(events=events))
        self.assertFalse(result["failed"])
        warmup = result["completed_conditions"][0]["warmup"]
        self.assertEqual(warmup["effective_batch_passes"], 1)
        self.assertEqual(warmup["forward_calls"], 3)
        self.assertEqual(warmup["samples"], 8)
        self.assertEqual(warmup["chunk_sizes"], [3, 3, 2])
        self.assertEqual(warmup["optimizer_updates"], 0)
        self.assertGreater(warmup["seconds"], 0.0)
        self.assertEqual(events[:3], [("inference", 3), ("inference", 3), ("inference", 2)])

    def test_physical_one_and_three_never_forward_eight(self) -> None:
        for physical in (1, 3):
            plan, samples = self._toy_smoke(physical_batch=physical, warmup=1)
            events: list[tuple[str, int]] = []
            result, _ = self._run(plan, samples, model_factory=_toy_factory(events=events))
            self.assertFalse(result["failed"])
            self.assertTrue(events)
            self.assertTrue(all(size <= physical for _, size in events))
            self.assertNotIn(("train", 8), events)
            self.assertNotIn(("inference", 8), events)
            for row in result["completed_conditions"]:
                self.assertTrue(all(size == physical for size in row["validation_proxy"]["forward_sizes"][:-1]))
                self.assertEqual(row["validation_proxy"]["forward_sizes"][-1], 8 % physical or physical)

    def test_validation_proxy_matches_same_weight_full_batch_baseline(self) -> None:
        plan, samples = self._toy_smoke(physical_batch=3)
        captured: list[Toy] = []

        def factory(*, seed):
            model = Toy(seed=seed)
            captured.append(model)
            return model

        result, _ = self._run(plan, samples, model_factory=factory, measure_save=False)
        self.assertFalse(result["failed"])
        first = result["completed_conditions"][0]
        model = captured[0]
        first_batch = plan.conditions[0].batches[0]
        x, y = cal._batch_arrays(first_batch.sample_ids, samples, 2)
        model.eval()
        with torch.no_grad():
            full_loss = float(torch.nn.functional.mse_loss(model(x), y).detach().cpu())
        self.assertAlmostEqual(
            first["validation_proxy"]["loss"],
            full_loss,
            places=6,
        )

    def test_training_and_whole_process_peaks_are_separate(self) -> None:
        plan, samples = self._toy_smoke(physical_batch=3)
        device = RecordingDevice()
        result, _ = self._run(plan, samples, device=device)
        self.assertFalse(result["failed"])
        first = result["completed_conditions"][0]
        self.assertIn("training_memory", first)
        self.assertIn("memory", first)
        self.assertIn("synchronize_seconds", first["per_step"][0])
        self.assertGreaterEqual(first["per_step"][0]["synchronize_seconds"], 0.0)
        self.assertLessEqual(
            first["training_memory"]["cpu_tracemalloc_peak_bytes"],
            first["memory"]["cpu_tracemalloc_peak_bytes"],
        )
        self.assertIsNone(first["training_memory"]["gpu_peak_allocated_bytes"])
        self.assertIsNone(first["memory"]["gpu_peak_allocated_bytes"])
        self.assertGreater(device.memory_calls, 0)

    def test_simulated_device_call_order_with_validation_and_save_flags(self) -> None:
        for validation in (False, True):
            for save in (False, True):
                plan, samples = self._toy_smoke(physical_batch=3)
                device = RecordingDevice()
                events: list[tuple[str, int]] = []
                result, _ = self._run(
                    plan,
                    samples,
                    device=device,
                    model_factory=_toy_factory(events=events),
                    measure_validation=validation,
                    measure_save=save,
                )
                self.assertFalse(result["failed"])
                first = result["completed_conditions"][0]
                self.assertEqual(first["validation_proxy"] is not None, validation)
                self.assertEqual(first["save"] is not None, save)
                self.assertEqual(device.memory_calls, 8)
                training_forwards = sum(1 for mode, _ in events if mode == "train")
                inference_forwards = sum(1 for mode, _ in events if mode == "inference")
                self.assertEqual(training_forwards, 12)
                self.assertEqual(inference_forwards, 12 if validation else 0)
                self.assertEqual(first["training_memory"]["gpu_metrics_measured"], False)
                self.assertIsNone(first["memory"]["gpu_peak_reserved_bytes"])


@unittest.skipIf(torch is None, f"torch optional dependency unavailable: {TORCH_IMPORT_ERROR}")
class C4bBudgetTests(unittest.TestCase):
    def test_budget_rejects_repeated_extension_of_one_pair(self) -> None:
        rates = {n: dict(t_update=1, t_validation=1, t_save=1) for n in cal.START_CONDITIONS}
        with self.assertRaisesRegex(cal.CalibrationError, "budget_extension"):
            cal.budget_total(rates, extension_mechanisms=("SYN-01", "SYN-01"))

    def test_hand_worked_examples_match_frozen_geometry(self) -> None:
        formula = cal.budget_formula()
        examples = formula["hand_worked_examples"]
        self.assertEqual(examples["four_start_segments"], 6080)
        self.assertEqual(examples["six_segments"], 9120)
        self.assertEqual(examples["six_segments_plus_one_extension_pair"], 12160)
        self.assertEqual(formula["itemized_segment_example"]["virtual_unit_total"], 1520)

    def test_condition_rates_can_differ_and_sum_per_segment(self) -> None:
        rates = {
            "SYN-01_T2": {"t_update": 1.0, "t_validation": 2.0, "t_save": 3.0},
            "SYN-01_T10": {"t_update": 4.0, "t_validation": 5.0, "t_save": 6.0},
            "SYN-03_T2": {"t_update": 7.0, "t_validation": 8.0, "t_save": 9.0},
            "SYN-03_T10": {"t_update": 10.0, "t_validation": 11.0, "t_save": 12.0},
            "SYN-02_T2": {"t_update": 13.0, "t_validation": 14.0, "t_save": 15.0},
            "SYN-02_T10": {"t_update": 16.0, "t_validation": 17.0, "t_save": 18.0},
        }
        total = cal.budget_total(rates, include_additions=True, extension_mechanisms=("SYN-01",))
        expected = (
            (1500 * 1 + 10 * 2 + 10 * 3)
            + (1500 * 4 + 10 * 5 + 10 * 6)
            + (1500 * 7 + 10 * 8 + 10 * 9)
            + (1500 * 10 + 10 * 11 + 10 * 12)
            + (1500 * 13 + 10 * 14 + 10 * 15)
            + (1500 * 16 + 10 * 17 + 10 * 18)
            + (1500 * 1 + 10 * 2 + 10 * 3)
            + (1500 * 4 + 10 * 5 + 10 * 6)
        )
        self.assertAlmostEqual(total["training_total"], expected)
        self.assertEqual(total["segment_count"], 8)

    def test_validation_save_terms_are_not_added_twice(self) -> None:
        rates = {
            condition: {"t_update": 1.0, "t_validation": 1.0, "t_save": 1.0}
            for condition in cal.ALL_BUDGET_CONDITIONS
        }
        total = cal.budget_total(rates, include_additions=True)
        self.assertAlmostEqual(total["training_total"], 6 * (1500 + 10 + 10))
        self.assertNotIn("validation_overhead", cal.budget_formula())
        self.assertNotIn("save_overhead", cal.budget_formula())

    def test_calibration_and_warmup_are_separate_and_counted_once(self) -> None:
        rates = {
            condition: {"t_update": 1.0, "t_validation": 1.0, "t_save": 1.0}
            for condition in cal.ALL_BUDGET_CONDITIONS
        }
        calibration = {
            condition: {
                "t_update": 1.0,
                "t_warmup": 2.0,
                "t_validation_proxy": 3.0,
                "t_calibration_save": 4.0,
            }
            for condition in cal.START_CONDITIONS
        }
        total = cal.budget_total(rates, include_additions=True, calibration=calibration)
        self.assertAlmostEqual(total["training_total"], 9120)
        self.assertAlmostEqual(total["calibration_total"], 4 * (50 + 2 + 3 + 4))
        self.assertAlmostEqual(total["total"], 9120 + 4 * 59)

    def test_extension_rule_is_five_percent_with_floor_and_no_old_wording(self) -> None:
        formula = cal.budget_formula()
        rule = formula["protocol"]["extension_rule"]
        self.assertIn("5%", rule)
        self.assertIn("1e-12", rule)
        self.assertIn("both windows", rule)
        rendered = json.dumps(formula)
        self.assertNotIn("validation_overhead", rendered)
        self.assertNotIn("save_overhead", rendered)


if __name__ == "__main__":
    unittest.main()
