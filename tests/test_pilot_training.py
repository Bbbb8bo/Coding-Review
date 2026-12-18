"""Offline C4b-3 pilot trainer regression tests.

Only torch is optional for the test module; all other import failures propagate.
Most tests use a lightweight stand-in model. The separate CLI evidence run is the
only real ConvLSTM CPU smoke.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "torch":
        raise
    torch = None

import numpy as np

from temporal_review import pilot_data
from temporal_review import pilot_training
from temporal_review import synthetic
from temporal_review.c4b_calibration import DeviceRuntime, accumulate_update, state_digest


class TinyModel(torch.nn.Module if torch is not None else object):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.1))
        self.projection = torch.nn.Conv2d(1, 1, 1)
        with torch.no_grad():
            self.projection.weight.fill_(1.0)
            self.projection.bias.zero_()

    def forward(self, x):
        last = x[:, -1]
        feature = self.projection(last)
        return torch.sigmoid(feature.unsqueeze(1).expand(-1, 10, -1, -1, -1).clone() + self.bias)


class NaNTiny(TinyModel):
    def forward(self, x):
        return super().forward(x) * float("nan")


class TrainNaNTiny(TinyModel):
    def forward(self, x):
        output = super().forward(x)
        if self.training:
            with torch.no_grad():
                self.bias.fill_(float("nan"))
        return output


class RecordingTiny(TinyModel):
    events: list = []

    def to(self, *args, **kwargs):
        if self.events is not None:
            self.events.append(("model_to", str(next(self.parameters()).device)))
        result = super().to(*args, **kwargs)
        if self.events is not None:
            device = next(self.parameters()).device
            self.events.append(("model_after_to", str(device)))
        return result

    def load_state_dict(self, *args, **kwargs):
        if self.events is not None:
            self.events.append(("model_load", str(next(self.parameters()).device)))
        return super().load_state_dict(*args, **kwargs)

    def forward(self, x):
        if self.events is not None:
            self.events.append(("forward_train" if self.training else "forward_eval", str(x.device)))
        return super().forward(x)


class RecordingAdamW(torch.optim.AdamW if torch is not None else object):
    events: list = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.events is not None:
            self.events.append(("optimizer_create", str(self.param_groups[0]["params"][0].device)))

    def load_state_dict(self, *args, **kwargs):
        if self.events is not None:
            self.events.append(("optimizer_load",))
        return super().load_state_dict(*args, **kwargs)

    def step(self, *args, **kwargs):
        if self.events is not None:
            self.events.append(("optimizer_step",))
        return super().step(*args, **kwargs)


class OOMTiny(TinyModel):
    def forward(self, x):
        raise RuntimeError("simulated OOM")


def tiny_factory(seed):
    torch.manual_seed(seed)
    return TinyModel(seed)


def nan_factory(seed):
    torch.manual_seed(seed)
    return TrainNaNTiny(seed)


@unittest.skipIf(torch is None, "torch is not installed")
class PilotTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan2 = pilot_data.build_plan("SYN-01", fixture=True, planned_updates=4)
        cls.plan10 = pilot_data.build_plan("SYN-02", fixture=True, planned_updates=4)
        cls.plan03 = pilot_data.build_plan("SYN-03", fixture=True, planned_updates=4)
        cls.real_plan = pilot_data.build_plan("SYN-01", fixture=False, planned_updates=1500)

    def _source_config(self, *, target=1500, device="cuda"):
        return pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=False,
            physical_batch=3,
            target_updates=target,
            eval_every=150,
            device=device,
            destination=target,
            smoke_kind="pilot",
        )

    def _construct_valid_source(self, root: Path) -> Path:
        """Construct a valid 1500-step source run without running 1500 updates.

        It is a deliberately small synthetic source used only to exercise the
        strict extension preflight; it is never used as a real training result.
        """
        plan = self.real_plan
        source = root / "source"
        source.mkdir()
        pilot_data.write_plan(plan, source / "plan.json")
        source_config = self._source_config().as_dict()
        schedule = pilot_data.PilotSchedule(plan)
        consumed = schedule.consumed(1500)
        extension = {
            "schema": pilot_training.PILOT_EXTENSION_SCHEMA,
            "rule": (
                "any window with (MSE1200-MSE1500)/max(MSE1200,1e-12) strictly greater "
                "than 5% marks both windows for extension"
            ),
            "threshold": 0.05,
            "denominator_floor": 1e-12,
            "windows": {},
            "need_extension": True,
            "both_windows_extend": True,
            "explicit_extension_required": True,
            "automatic_extension_performed": False,
        }
        curves = {
            2: [0.02 if update == 0 else (0.01 if update >= 1200 else 0.015) for update in range(0, 1501, 150)],
            10: [0.02 if update == 0 else (0.01 if update >= 1200 else 0.015) for update in range(0, 1501, 150)],
        }
        # T10 is exactly 5% lower at 1500; T2 is strictly above 5%.
        curves[2][-1] = 0.0094
        curves[10][-1] = 0.0095
        dev_curves = {}
        for context in (2, 10):
            mse = curves[context]
            dev = []
            for update, value in zip(range(0, 1501, 150), mse):
                dev.append(
                    {
                        "update": update,
                        "dev_mse": float(value),
                        "selection": update != 0,
                        "per_step_mse": [float(value)] * 10,
                        "all_black": {"dev_mse": 0.25},
                        "last_frame_copy": {"dev_mse": 0.25},
                        "sample_count": 3,
                        "group_count": 3,
                        "seconds": 0.001,
                        "peak_memory": {"cpu": None},
                    }
                )
            dev_curves[context] = dev
            best = min(
                (entry for entry in dev if entry["selection"]),
                key=lambda entry: (entry["dev_mse"], entry["update"]),
            )
            window_name = f"T{context}"
            window_dir = source / "windows" / window_name
            window_dir.mkdir(parents=True)
            now = "2026-12-18T00:00:00+00:00"
            identity = {
                "mechanism": "SYN-01",
                "window": window_name,
                "context_length": context,
                "fixture": False,
                "smoke_kind": "pilot",
                "record_type": plan.record_type,
                "training_seed": 2024,
                "effective_batch": 8,
                "plan_sha256": plan.plan_sha256,
                "split_sha256": plan.split_sha256,
                "schedule_sha256": plan.schedule_sha256,
            }
            best_payload = {
                "schema": pilot_training.PILOT_CHECKPOINT_SCHEMA,
                "kind": pilot_training.PILOT_CHECKPOINT_KIND,
                "selector": "best",
                "identity": {**identity, "run_id": "source"},
                "run_id": "source",
                "record_type": plan.record_type,
                "smoke_kind": "pilot",
                "plan_sha256": plan.plan_sha256,
                "data_identity": {
                    "mechanism": "SYN-01",
                    "fixture": False,
                    "train_groups": 1024,
                    "dev_groups": 128,
                    "train_base_seed": 1101,
                    "dev_base_seed": 1102,
                    "training_seed": 2024,
                    "plan_sha256": plan.plan_sha256,
                    "split_sha256": plan.split_sha256,
                    "schedule_sha256": plan.schedule_sha256,
                    "record_type": plan.record_type,
                },
                "config": source_config,
                "device": {"name": "cuda"},
                "updates_done": int(best["update"]),
                "best_metric": float(best["dev_mse"]),
                "best_update": int(best["update"]),
                "created_utc": now,
            }
            best_file = window_dir / "best.pt"
            torch.save(best_payload, best_file)
            best_sha = pilot_training._sha256_file(best_file)
            best_info = {
                "role": "best",
                "relative_path": f"windows/{window_name}/best.pt",
                "sha256": best_sha,
                "metric": float(best["dev_mse"]),
                "update": int(best["update"]),
            }
            best_entry = {
                "selector": "best",
                "relative_path": f"windows/{window_name}/best.pt",
                "sha256": best_sha,
                "updates_done": int(best["update"]),
                "save_seconds": 0.001,
                "bytes": best_file.stat().st_size,
            }
            latest_payload = {
                **best_payload,
                "selector": "latest",
                "updates_done": 1500,
                "samples_seen": 12000,
                "sample_order": consumed["sample_order"],
                "batch_ids": consumed["batch_ids"],
                "batch_target_digests": consumed["batch_target_digests"],
                "dev_history": dev,
                "train_history": [{"update": index} for index in range(1, 1501)],
                "save_history": [best_entry],
                "best": {
                    "metadata": best_info,
                    "relative_path": best_info["relative_path"],
                    "sha256": best_sha,
                },
                "best_metric": float(best["dev_mse"]),
                "best_update": int(best["update"]),
                "world": "constructed-test-source",
            }
            # The latest file is written only after the best SHA is fixed; its
            # save_history intentionally excludes its own final save.
            latest_file = window_dir / "latest.pt"
            torch.save(latest_payload, latest_file)
            latest_sha = pilot_training._sha256_file(latest_file)
            latest_entry = {
                "selector": "latest",
                "relative_path": f"windows/{window_name}/latest.pt",
                "sha256": latest_sha,
                "updates_done": 1500,
                "save_seconds": 0.001,
                "bytes": latest_file.stat().st_size,
            }
            full_save = [best_entry, latest_entry]
            (window_dir / "train_log.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in latest_payload["train_history"]),
                encoding="utf-8",
            )
            (window_dir / "dev_log.jsonl").write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in dev),
                encoding="utf-8",
            )
            latest_info = {
                "role": "latest",
                "relative_path": f"windows/{window_name}/latest.pt",
                "sha256": latest_sha,
            }
            window_manifest = {
                "schema": pilot_training.PILOT_WINDOW_SCHEMA,
                "run_id": "source",
                "window": window_name,
                "mechanism": "SYN-01",
                "fixture": False,
                "smoke_kind": "pilot",
                "record_type": plan.record_type,
                "context_length": context,
                "updates_done": 1500,
                "samples_seen": 12000,
                "latest": latest_info,
                "best": best_info,
                "save_history": full_save,
                "source": {},
                "created_utc": now,
            }
            (window_dir / "window.json").write_text(
                json.dumps(window_manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            source_window = {
                "context_length": context,
                "updates_done": 1500,
                "samples_seen": 12000,
                "latest": latest_info,
                "best": best_info,
                "dev_curve": dev,
                "train_count": 1500,
                "save_history": full_save,
                "timing": {},
                "best_role": "best",
                "latest_role": "latest",
            }
            if context == 2:
                source_windows = {"T2": source_window}
            else:
                source_windows["T10"] = source_window
        extension = pilot_training.extension_decision_from_histories(dev_curves)
        run_manifest = {
            "schema": pilot_training.PILOT_RUN_SCHEMA,
            "record_type": plan.record_type,
            "smoke_kind": "pilot",
            "fixture": False,
            "mechanism": "SYN-01",
            "run_id": "source",
            "status": "extension_required",
            "target_updates": 1500,
            "source_run": None,
            "plan_sha256": plan.plan_sha256,
            "data_identity": {
                "mechanism": "SYN-01",
                "fixture": False,
                "train_groups": 1024,
                "dev_groups": 128,
                "train_base_seed": 1101,
                "dev_base_seed": 1102,
                "training_seed": 2024,
                "plan_sha256": plan.plan_sha256,
                "split_sha256": plan.split_sha256,
                "schedule_sha256": plan.schedule_sha256,
                "record_type": plan.record_type,
            },
            "config": source_config,
            "environment": pilot_data.environment_info(),
            "backend": pilot_training.backend_info(),
            "windows": source_windows,
            "timing": {},
            "extension": extension,
            "budget_limited": None,
            "created_utc": now,
        }
        (source / "extension_decision.json").write_text(
            json.dumps(extension, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (source / "run.json").write_text(
            json.dumps(run_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return source
        config = pilot_training.PilotTrainingConfig(
            mechanism=plan.mechanism,
            fixture=plan.fixture,
            physical_batch=physical,
            target_updates=target,
            eval_every=eval_every,
            device="cpu",
            destination=target,
            learning_rate=lr,
        )
        return pilot_training.PilotWindow(
            plan,
            context,
            config,
            pilot_data.PilotDataset(plan),
            run_dir,
            model_factory=model_factory,
            device=DeviceRuntime("cpu"),
            source_checkpoint=source,
            source_best=source_best,
        )

    def _window(
        self,
        plan,
        context,
        run_dir,
        *,
        target,
        eval_every=1,
        lr=0.001,
        physical=3,
        source=None,
        source_best=None,
        model_factory=tiny_factory,
    ):
        config = pilot_training.PilotTrainingConfig(
            mechanism=plan.mechanism,
            fixture=plan.fixture,
            physical_batch=physical,
            target_updates=target,
            eval_every=eval_every,
            device="cpu",
            destination=target,
            learning_rate=lr,
        )
        return pilot_training.PilotWindow(
            plan,
            context,
            config,
            pilot_data.PilotDataset(plan),
            run_dir,
            model_factory=model_factory,
            device=DeviceRuntime("cpu"),
            source_checkpoint=source,
            source_best=source_best,
        )

    def test_fixture_plan_identity_counts_and_schedule(self) -> None:
        for plan, expected_samples in (
            (self.plan2, (8, 3)),
            (self.plan10, (16, 6)),
            (self.plan03, (16, 6)),
        ):
            with self.subTest(mechanism=plan.mechanism):
                self.assertEqual(len(plan.train_groups_list()), 8)
                self.assertEqual(len(plan.dev_groups_list()), 3)
                self.assertEqual((len(plan.train_samples()), len(plan.dev_samples())), expected_samples)
                pilot_data.verify_plan(plan)
                schedule = pilot_data.PilotSchedule(plan)
                first = schedule.batch(1)
                self.assertEqual(first["batch_size"], 8)
                self.assertEqual(schedule.batch(1), first)
                self.assertEqual(len(plan.schedule), 4)
                self.assertEqual(plan.schedule[0], first)
                self.assertEqual(len(plan.plan_sha256), 64)
                self.assertEqual(len(plan.split_sha256), 64)
                self.assertEqual(len(plan.schedule_sha256), 64)
                for group in plan.train_groups_list() + plan.dev_groups_list():
                    self.assertEqual(len(set(group.member_weights)), 1)
                    self.assertAlmostEqual(sum(group.member_weights), 1.0)
                    expected_members = 1 if plan.mechanism == "SYN-01" else 2
                    self.assertEqual(len(group.member_weights), expected_members)

    def test_real_plan_configuration_constants(self) -> None:
        self.assertEqual(pilot_data.TRAIN_GROUPS, 1024)
        self.assertEqual(pilot_data.DEV_GROUPS, 128)
        self.assertEqual(pilot_data.TRAIN_BASE_SEED, 1101)
        self.assertEqual(pilot_data.DEV_BASE_SEED, 1102)
        self.assertEqual(pilot_data.TRAINING_SEED, 2024)
        self.assertEqual(pilot_data.EFFECTIVE_BATCH, 8)
        self.assertEqual(pilot_data.INITIAL_MECHANISMS, ("SYN-01", "SYN-03"))

    def test_cross_split_duplicate_rejected(self) -> None:
        rows = [dict(sample.a4_row) for sample in self.plan2.samples]
        duplicate = copy.deepcopy(rows[0])
        duplicate["split"] = "dev"
        duplicate["sample_id"] = duplicate["sample_id"] + "-duplicate"
        with self.assertRaises(synthetic.SyntheticError):
            synthetic.validate_cross_split_trajectories(rows + [duplicate])

    def test_three_plus_three_plus_two_matches_full_batch(self) -> None:
        dataset = pilot_data.PilotDataset(self.plan2)
        batch = dataset.batch(list(self.plan2.train_sample_ids()[:8]), 2, split="train")
        self.assertEqual(tuple(batch["x"].shape), (8, 2, 1, 64, 64))
        torch.manual_seed(77)
        full_model = TinyModel()
        torch.manual_seed(77)
        chunk_model = TinyModel()
        full_optimizer = torch.optim.AdamW(full_model.parameters(), lr=0.001, weight_decay=0.01)
        chunk_optimizer = torch.optim.AdamW(chunk_model.parameters(), lr=0.001, weight_decay=0.01)
        full_loss, full_grad = accumulate_update(
            full_model,
            full_optimizer,
            [(batch["x"], batch["y"])],
            effective_batch=8,
        )
        device_chunks = [
            (batch["x"][start:stop], batch["y"][start:stop])
            for start, stop in ((0, 3), (3, 6), (6, 8))
        ]
        self.assertEqual([tuple(x.shape[0:1]) for x, _ in device_chunks], [(3,), (3,), (2,)])
        chunk_loss, chunk_grad = accumulate_update(
            chunk_model,
            chunk_optimizer,
            device_chunks,
            effective_batch=8,
        )
        self.assertAlmostEqual(full_loss, chunk_loss, places=6)
        self.assertAlmostEqual(full_grad, chunk_grad, places=5)
        full_state = full_model.state_dict()
        chunk_state = chunk_model.state_dict()
        for name in full_state:
            self.assertLess(
                float((full_state[name] - chunk_state[name]).abs().max()),
                1e-8,
                msg=name,
            )

    def test_dev_tail_group_equal_and_hand_mean(self) -> None:
        hand = pilot_training.group_equal_metric(
            {"a": 1.0, "b": 3.0, "c": 10.0},
            {"g1": ["a", "b"], "g2": ["c"]},
        )
        self.assertAlmostEqual(hand["metric"], 6.0)
        self.assertEqual(hand["sample_count"], 3)
        self.assertEqual(hand["group_count"], 2)
        model = TinyModel()
        dataset = pilot_data.PilotDataset(self.plan03)
        result = pilot_training.evaluate_dev(
            model,
            self.plan03,
            dataset,
            context_length=2,
            device=DeviceRuntime("cpu"),
            effective_batch=8,
            physical_batch=3,
        )
        self.assertEqual(result["sample_count"], 6)
        self.assertEqual(result["group_count"], 3)
        self.assertTrue(result["group_equal"])
        self.assertEqual(len(result["per_step_mse"]), 10)
        self.assertEqual(len(result["all_black"]["per_step_mse"]), 10)
        self.assertEqual(len(result["last_frame_copy"]["per_step_mse"]), 10)

    def test_same_initialization_is_object_independent(self) -> None:
        torch.manual_seed(2024)
        first = TinyModel()
        torch.manual_seed(2024)
        second = TinyModel()
        self.assertIsNot(first, second)
        self.assertEqual(state_digest(first), state_digest(second))
        before = state_digest(second)
        with torch.no_grad():
            next(first.parameters()).add_(1.0)
        self.assertNotEqual(state_digest(first), before)
        self.assertEqual(state_digest(second), before)

    def test_target_misalignment_rejected(self) -> None:
        missing = next(sample for sample in self.plan2.samples if sample.split == "train")
        bad_sample = replace(missing, target_sha256="0" * 64)
        bad_samples = tuple(
            bad_sample if sample.sample_id == missing.sample_id else sample
            for sample in self.plan2.samples
        )
        bad_plan = replace(self.plan2, samples=bad_samples)
        dataset = pilot_data.PilotDataset(bad_plan)
        with self.assertRaises(pilot_data.PilotDataError):
            dataset.sample_frames(missing.sample_id)

    def test_both_windows_reorder_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            windows = []
            for context in (2, 10):
                window = self._window(
                    self.plan2,
                    context,
                    root / f"run{context}",
                    target=1,
                    eval_every=1,
                )
                window.train(1)
                windows.append(window)
            for window in windows:
                payload = torch.load(window.checkpoint_path, map_location="cpu", weights_only=False)
                mutated = copy.deepcopy(payload)
                mutated["sample_order"] = list(mutated["sample_order"])
                mutated["sample_order"][0], mutated["sample_order"][1] = (
                    mutated["sample_order"][1],
                    mutated["sample_order"][0],
                )
                bad_path = window.window_dir / "bad_schedule.pt"
                torch.save(mutated, bad_path)
                with self.assertRaises(pilot_data.PilotDataError):
                    self._window(
                        self.plan2,
                        window.context_length,
                        root / f"retry{window.context_length}",
                        target=1,
                        eval_every=1,
                        source=bad_path,
                    )

    def test_nonfinite_update_rejected_and_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            window = self._window(
                self.plan2,
                2,
                Path(temporary) / "run",
                target=1,
                eval_every=1,
                model_factory=nan_factory,
            )
            with self.assertRaises(Exception):
                window.train(1)
            self.assertEqual(window.updates_done, 0)
            failure = json.loads((window.window_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["schema"], pilot_training.PILOT_FAILURE_SCHEMA)
            self.assertEqual(failure["stage"], "training")

    def test_oom_stops_pair_without_single_window_change(self) -> None:
        class OOMFirst:
            def __init__(self) -> None:
                self.calls = 0

            def __call__(self, seed):
                self.calls += 1
                torch.manual_seed(seed)
                return OOMTiny(seed) if self.calls == 1 else TinyModel(seed)

        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=3,
            target_updates=1,
            eval_every=1,
            device="cpu",
            destination=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "oom"
            with self.assertRaises(Exception):
                pilot_training.run_pilot(
                    self.plan2,
                    config,
                    output,
                    model_factory=OOMFirst(),
                )
            self.assertTrue((output / "windows" / "T2" / "failure.json").is_file())
            self.assertFalse((output / "windows" / "T10" / "latest.pt").exists())
            self.assertFalse((output / "run.json").exists())

    def test_overwrite_refused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing"
            output.mkdir()
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=1,
                device="cpu",
                destination=1,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(self.plan2, config, output)

    def test_extension_thresholds_and_denominator_floor(self) -> None:
        exact = pilot_training.extension_ratio(100.0, 95.0)
        self.assertFalse(exact["need_extension"])
        slightly_above = pilot_training.extension_ratio(100.0, 94.9)
        self.assertTrue(slightly_above["need_extension"])
        floor = pilot_training.extension_ratio(1e-13, 0.0)
        self.assertEqual(floor["denominator"], 1e-12)
        self.assertTrue(floor["need_extension"])
        zero = pilot_training.extension_ratio(0.0, 0.0)
        self.assertFalse(zero["need_extension"])
        budget = pilot_training.budget_limited_from_histories(
            {
                2: [{"update": 2700, "dev_mse": 100.0}, {"update": 3000, "dev_mse": 90.0}],
                10: [{"update": 2700, "dev_mse": 100.0}, {"update": 3000, "dev_mse": 99.0}],
            }
        )
        self.assertTrue(budget["budget_limited"])
        self.assertTrue(budget["still_improving"])

    def test_checkpoint_missing_and_nonfinite_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            missing = root / "missing.pt"
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    self.plan2,
                    2,
                    root / "missing-run",
                    target=1,
                    eval_every=1,
                    source=missing,
                )
            source = self._window(self.plan2, 2, root / "source", target=1, eval_every=1)
            source.train(1)
            payload = torch.load(source.checkpoint_path, map_location="cpu", weights_only=False)
            name = next(iter(payload["model_state"]))
            payload["model_state"][name] = torch.full_like(payload["model_state"][name], float("nan"))
            bad = root / "nonfinite.pt"
            torch.save(payload, bad)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    self.plan2,
                    2,
                    root / "nonfinite-run",
                    target=1,
                    eval_every=1,
                    source=bad,
                )

    def test_fixture_run_manifest_and_two_windows(self) -> None:
        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=3,
            target_updates=1,
            eval_every=150,
            device="cpu",
            destination=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "fixture-run"
            manifest = pilot_training.run_pilot(
                self.plan2,
                config,
                output,
                model_factory=tiny_factory,
            )
            self.assertEqual(manifest["status"], "fixture_complete")
            self.assertTrue(manifest["fixture"])
            self.assertEqual(manifest["record_type"], "pilot_fixture_plan")
            self.assertEqual(manifest["windows"]["T2"]["initial_digest"], manifest["windows"]["T10"]["initial_digest"])
            for window_name in ("T2", "T10"):
                window_manifest_path = output / "windows" / window_name / "window.json"
                window_manifest = json.loads(window_manifest_path.read_text(encoding="utf-8"))
                latest_path = output / window_manifest["latest"]["relative_path"]
                best_path = output / window_manifest["best"]["relative_path"]
                self.assertTrue(latest_path.is_file())
                self.assertTrue(best_path.is_file())
                self.assertEqual(
                    pilot_training._sha256_file(latest_path),
                    window_manifest["latest"]["sha256"],
                )
                self.assertEqual(
                    pilot_training._sha256_file(best_path),
                    window_manifest["best"]["sha256"],
                )
                checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
                self.assertEqual(checkpoint["schema"], pilot_training.PILOT_CHECKPOINT_SCHEMA)
                self.assertEqual(checkpoint["selector"], "latest")
                self.assertGreater(len(checkpoint["save_history"]), 0)
                self.assertEqual(checkpoint["identity"]["window"], window_name)
            self.assertTrue((output / "plan.json").is_file())
            self.assertTrue((output / "extension_decision.json").is_file())

    def test_single_window_triggers_both_extension(self) -> None:
        histories = {
            2: [{"update": 1200, "dev_mse": 100.0}, {"update": 1500, "dev_mse": 90.0}],
            10: [{"update": 1200, "dev_mse": 100.0}, {"update": 1500, "dev_mse": 99.0}],
        }
        decision = pilot_training.extension_decision_from_histories(histories)
        self.assertTrue(decision["need_extension"])
        self.assertTrue(decision["both_windows_extend"])
        self.assertTrue(decision["windows"]["T2"]["need_extension"])
        self.assertFalse(decision["windows"]["T10"]["need_extension"])

    def test_best_tie_keeps_earlier(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            window = self._window(
                self.plan2,
                2,
                Path(temporary) / "run",
                target=2,
                eval_every=1,
                lr=0.0,
            )
            window.train(2)
            self.assertEqual(window.best_update, 1)
            self.assertEqual(len(window.dev_history), 3)
            self.assertEqual(window.dev_history[1]["dev_mse"], window.dev_history[2]["dev_mse"])

    def test_resume_matches_continuous_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            continuous = self._window(
                self.plan2,
                2,
                root / "continuous",
                target=4,
                eval_every=2,
            )
            continuous.train(4)
            interrupted = self._window(
                self.plan2,
                2,
                root / "interrupted",
                target=2,
                eval_every=2,
            )
            interrupted.train(2)
            resumed = self._window(
                self.plan2,
                2,
                root / "resumed",
                target=4,
                eval_every=2,
                source=interrupted.checkpoint_path,
            )
            resumed.train(4)
            self.assertEqual(resumed.updates_done, continuous.updates_done)
            self.assertEqual(state_digest(resumed.model), state_digest(continuous.model))
            self.assertEqual(resumed.sample_order, continuous.sample_order)
            self.assertEqual(resumed.batch_ids, continuous.batch_ids)
            self.assertEqual(len(resumed.train_history), len(continuous.train_history))
            for left, right in zip(resumed.train_history, continuous.train_history):
                self.assertEqual(left["sample_ids"], right["sample_ids"])
                self.assertAlmostEqual(left["loss"], right["loss"], places=10)
            self.assertEqual(resumed.best_update, continuous.best_update)
            self.assertAlmostEqual(resumed.best_metric, continuous.best_metric, places=12)

    def test_wrong_window_calibration_and_best_selector_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            window2 = self._window(self.plan2, 2, root / "run", target=1, eval_every=1)
            window2.train(1)
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    self.plan2,
                    10,
                    root / "wrong-window",
                    target=1,
                    eval_every=1,
                    source=window2.checkpoint_path,
                )
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    self.plan2,
                    2,
                    root / "best-resume",
                    target=1,
                    eval_every=1,
                    source=window2.best_path,
                )
            calibration = root / "calibration_state.pt"
            torch.save(
                {
                    "schema": "c4b-calibration-state-v2",
                    "kind": "c4b-calibration-state",
                    "model": {},
                },
                calibration,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    self.plan2,
                    2,
                    root / "calibration-resume",
                    target=1,
                    eval_every=1,
                    source=calibration,
                )

    def _source_plan(self):
        return pilot_data.build_plan(
            "SYN-01",
            fixture=False,
            train_groups=8,
            dev_groups=3,
            planned_updates=1,
        )

    def _write_source(
        self,
        root: Path,
        plan,
        *,
        status: str,
        windows: dict,
        extension_need: bool = True,
    ) -> Path:
        source = root / "source"
        source.mkdir()
        pilot_data.write_plan(plan, source / "plan.json")
        (source / "run.json").write_text(
            json.dumps(
                {
                    "schema": pilot_training.PILOT_RUN_SCHEMA,
                    "record_type": plan.record_type,
                    "fixture": plan.fixture,
                    "status": status,
                    "extension": {"need_extension": extension_need},
                    "windows": windows,
                    "run_id": "source",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return source

    def test_extension_source_rejects_second_single_and_best(self) -> None:
        plan = self._source_plan()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._write_source(
                root,
                plan,
                status="complete_3000",
                windows={},
            )
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=False,
                physical_batch=3,
                target_updates=3000,
                device="cpu",
                destination=3000,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(plan, config, root / "second", source_run=source)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._write_source(
                root,
                plan,
                status="extension_required",
                windows={"T2": {"latest": {"relative_path": "missing.pt", "sha256": "0" * 64}}},
            )
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=False,
                physical_batch=3,
                target_updates=3000,
                device="cpu",
                destination=3000,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(plan, config, root / "single", source_run=source)

    def test_source_best_cannot_be_resume_source(self) -> None:
        plan = self._source_plan()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._write_source(
                root,
                plan,
                status="extension_required",
                windows={
                    "T2": {
                        "latest": {
                            "relative_path": "windows/T2/best.pt",
                            "sha256": "0" * 64,
                            "selector": "best",
                        }
                    }
                },
            )
            target_file = source / "windows" / "T2" / "best.pt"
            target_file.parent.mkdir(parents=True)
            target_file.write_bytes(b"not-a-checkpoint")
            run_path = source / "run.json"
            run_payload = json.loads(run_path.read_text(encoding="utf-8"))
            run_payload["windows"]["T2"]["latest"]["sha256"] = pilot_training._sha256_file(target_file)
            run_path.write_text(json.dumps(run_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=False,
                physical_batch=3,
                target_updates=3000,
                device="cpu",
                destination=3000,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(plan, config, root / "best-source", source_run=source)

    def test_fixture_cannot_be_real_resume(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture_window = self._window(self.plan2, 2, root / "fixture", target=1, eval_every=1)
            fixture_window.train(1)
            real_like_plan = pilot_data.build_plan(
                "SYN-01", fixture=False, train_groups=8, dev_groups=3, planned_updates=1
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                self._window(
                    real_like_plan,
                    2,
                    root / "real",
                    target=1,
                    eval_every=1,
                    source=fixture_window.checkpoint_path,
                )

    def test_cli_requires_explicit_cuda_and_one_mechanism(self) -> None:
        from tools import c4b_pilot

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertEqual(
                c4b_pilot.main(
                    [
                        "--mode",
                        "pilot-train",
                        "--mechanism",
                        "SYN-01",
                        "--device",
                        "cpu",
                        "--output",
                        str(root / "cpu"),
                    ]
                ),
                1,
            )
            self.assertFalse((root / "cpu").exists())
            self.assertEqual(
                c4b_pilot.main(
                    [
                        "--mode",
                        "pilot-train",
                        "--mechanism",
                        "all",
                        "--device",
                        "cuda",
                        "--output",
                        str(root / "all"),
                    ]
                ),
                1,
            )
            parser = c4b_pilot.build_parser()
            self.assertEqual(parser.parse_args(["--output", str(root / "dry")]).mode, "dry-run")

    def test_selected_cuda_index_checked_without_allocating_cuda(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        for index in (0, 1):
            with patch.object(torch.cuda, "is_available", return_value=True), patch.object(
                torch.cuda, "current_device", return_value=index
            ):
                runtime = DeviceRuntime("cuda")
                pilot_training._resolve_runtime_device(runtime)
            self.assertEqual(runtime.torch_device, torch.device("cuda", index))
            parameter = SimpleNamespace(device=torch.device("cuda", index))
            model = SimpleNamespace(
                named_parameters=lambda: [("weight", parameter)], named_buffers=lambda: []
            )
            pilot_training._check_model_device(model, runtime.torch_device)
            parameter.device = torch.device("cuda", 1 - index)
            with self.assertRaisesRegex(pilot_training.PilotTrainingError, "model_device"):
                pilot_training._check_model_device(model, runtime.torch_device)

    def test_optimizer_state_cannot_override_restored_rate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w = self._window(self.plan2, 2, root / "original", target=2)
            w.train(1)
            payload = torch.load(w.checkpoint_path, map_location="cpu", weights_only=False)
            payload["optimizer_state"]["param_groups"][0]["lr"] = 0.123
            altered = w.window_dir / "altered.pt"
            torch.save(payload, altered)
            with self.assertRaisesRegex(pilot_training.PilotTrainingError, "optimizer_hyperparameters"):
                self._window(self.plan2, 2, root / "new", target=2, source=altered)

    def test_paired_initial_digest_checked_before_updates(self) -> None:
        count = 0

        def different(seed):
            nonlocal count
            model = TinyModel(seed)
            with torch.no_grad():
                model.bias.add_(count)
            count += 1
            return model

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pair"
            config = pilot_training.PilotTrainingConfig("SYN-01", True, 3, 1)
            with self.assertRaisesRegex(pilot_training.PilotTrainingError, "initial_digest"):
                pilot_training.run_pilot(self.plan2, config, out, model_factory=different)
            self.assertFalse(list(out.rglob("train_log.jsonl")))

    def test_second_window_initial_failure_has_zero_completed_updates(self) -> None:
        from unittest.mock import patch

        original = pilot_training.PilotWindow.evaluate

        def fail_second(window):
            if window.context_length == 10:
                raise RuntimeError("T10 initial evaluation")
            return original(window)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "pair"
            config = pilot_training.PilotTrainingConfig("SYN-01", True, 3, 1)
            with patch.object(pilot_training.PilotWindow, "evaluate", fail_second):
                with self.assertRaisesRegex(RuntimeError, "T10 initial evaluation"):
                    pilot_training.run_pilot(self.plan2, config, out, model_factory=tiny_factory)
            result = json.loads((out / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual((result["window"], result["stage"]), ("T10", "initial_dev"))
            self.assertEqual((result["completed_updates"], result["attempted_updates"]), (0, 0))

    def test_meta_device_new_window_and_initial_dev(self) -> None:
        device = DeviceRuntime("cpu")
        device.torch_device = torch.device("meta")
        with tempfile.TemporaryDirectory() as temporary:
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=1,
                eval_every=1,
                device="cpu",
                destination=1,
                learning_rate=0.0,
            )
            window = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                Path(temporary) / "meta",
                device=device,
                model_factory=tiny_factory,
            )
            self.assertEqual(next(window.model.parameters()).device.type, "meta")
            observed = {}

            def hook(module, args):
                observed["input"] = args[0].device
                observed["model"] = next(module.parameters()).device
                raise RuntimeError("stop before conv")

            window.model.register_forward_pre_hook(hook)
            with self.assertRaises(RuntimeError):
                window.train(1)
            self.assertEqual(observed["input"].type, "meta")
            self.assertEqual(observed["model"].type, "meta")

    def test_device_order_new_and_resume(self) -> None:
        events: list = []
        RecordingTiny.events = events
        RecordingAdamW.events = events

        def model_factory(seed):
            torch.manual_seed(seed)
            return RecordingTiny(seed)

        def optimizer_factory(model, config):
            return RecordingAdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=1,
                eval_every=1,
                device="cpu",
                destination=1,
                learning_rate=0.001,
            )
            events.clear()
            new = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "new",
                model_factory=model_factory,
                optimizer_factory=optimizer_factory,
            )
            new.train(1)
            names = [event[0] for event in events]
            self.assertLess(names.index("model_to"), names.index("optimizer_create"))
            self.assertLess(names.index("optimizer_create"), names.index("forward_eval"))
            self.assertLess(names.index("forward_eval"), names.index("forward_train"))
            self.assertLess(names.index("forward_train"), names.index("optimizer_step"))

            source_events = []
            RecordingTiny.events = source_events
            RecordingAdamW.events = source_events
            source = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "source",
                model_factory=model_factory,
                optimizer_factory=optimizer_factory,
            )
            source.train(1)
            source_checkpoint = source.checkpoint_path
            resume_events: list = []
            RecordingTiny.events = resume_events
            RecordingAdamW.events = resume_events
            resumed = pilot_training.PilotWindow(
                self.plan2,
                2,
                replace(config, target_updates=2, destination=2),
                pilot_data.PilotDataset(self.plan2),
                root / "resumed",
                model_factory=model_factory,
                optimizer_factory=optimizer_factory,
                source_checkpoint=source_checkpoint,
            )
            self.assertLess(
                [event[0] for event in resume_events].index("model_to"),
                [event[0] for event in resume_events].index("optimizer_create"),
            )
            self.assertLess(
                [event[0] for event in resume_events].index("optimizer_create"),
                [event[0] for event in resume_events].index("model_load"),
            )
            self.assertLess(
                [event[0] for event in resume_events].index("model_load"),
                [event[0] for event in resume_events].index("optimizer_load"),
            )
            resumed.train(2)
            resume_names = [event[0] for event in resume_events]
            self.assertLess(resume_names.index("optimizer_load"), resume_names.index("forward_train"))
            RecordingTiny.events = []
            RecordingAdamW.events = []

    def test_plan_entry_rejects_invalid_and_protocol_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bad = replace(self.plan2, schedule=tuple(reversed(self.plan2.schedule)))
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=1,
                eval_every=1,
                device="cpu",
                destination=1,
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(bad, config, root / "bad-plan", model_factory=tiny_factory)
            failure = json.loads((root / "bad-plan" / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "plan")
            self.assertEqual(failure["completed_updates"], 0)
            self.assertEqual(failure["attempted_updates"], 0)
            self.assertFalse((root / "bad-plan" / "windows").exists())
            bad_seed = replace(self.plan2, training_seed=2025)
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(bad_seed, config, root / "bad-seed", model_factory=tiny_factory)
            self.assertEqual(
                json.loads((root / "bad-seed" / "failure.json").read_text(encoding="utf-8"))["stage"],
                "plan",
            )
            altered = list(self.plan2.schedule)
            altered[0] = {**altered[0], "target_digest": "0" * 64}
            bad_digest = replace(self.plan2, schedule=tuple(altered))
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(bad_digest, config, root / "bad-digest", model_factory=tiny_factory)
            self.assertEqual(
                json.loads((root / "bad-digest" / "failure.json").read_text(encoding="utf-8"))["stage"],
                "plan",
            )
            real_config = self._source_config(target=1500, device="cpu")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.run_pilot(
                    self.real_plan,
                    real_config,
                    root / "cpu-real",
                    model_factory=tiny_factory,
                )
            failure = json.loads((root / "cpu-real" / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "plan")
            self.assertEqual(failure["completed_updates"], 0)
            self.assertFalse((root / "cpu-real" / "windows").exists())

    def test_failure_dev_and_save_are_recorded_and_no_duplicate_latest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=1,
                eval_every=1,
                device="cpu",
                destination=1,
                learning_rate=0.0,
            )
            window = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "seq",
                model_factory=tiny_factory,
            )
            window.train(1)
            self.assertEqual([entry["selector"] for entry in window.save_history], ["best", "latest"])

            window2 = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "devfail",
                model_factory=tiny_factory,
            )
            original = window2.evaluate

            def fail_dev():
                if window2.updates_done:
                    raise RuntimeError("dev after update")
                return original()

            window2.evaluate = fail_dev
            with self.assertRaises(RuntimeError):
                window2.train(1)
            failure = json.loads((window2.window_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "dev")
            self.assertEqual(failure["completed_updates"], 1)
            self.assertEqual(failure["attempted_updates"], 1)

            window3 = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "savefail",
                model_factory=tiny_factory,
            )

            def fail_save():
                raise RuntimeError("save failure")

            window3._save_latest = fail_save
            with self.assertRaises(RuntimeError):
                window3.train(1)
            failure = json.loads((window3.window_dir / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "save")
            self.assertEqual(failure["completed_updates"], 1)
            self.assertEqual(failure["attempted_updates"], 1)

    def test_timing_fields_and_phase_breakdown(self) -> None:
        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=3,
            target_updates=1,
            eval_every=1,
            device="cpu",
            destination=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "timing"
            manifest = pilot_training.run_pilot(
                self.plan2,
                config,
                output,
                model_factory=tiny_factory,
            )
            timing = manifest["timing"]
            for key in (
                "data_prepare_seconds",
                "transfer_seconds",
                "update_seconds",
                "sync_seconds",
                "complete_dev_seconds",
                "save_seconds",
                "training_wall_seconds",
                "total_wall_seconds",
            ):
                self.assertIn(key, timing)
            self.assertGreater(timing["total_wall_seconds"], 0.0)
            self.assertGreater(timing["complete_dev_seconds"], 0.0)
            self.assertGreater(timing["save_seconds"], 0.0)
            checkpoint = torch.load(
                output / "windows" / "T2" / "latest.pt",
                map_location="cpu",
                weights_only=False,
            )
            record = checkpoint["train_history"][0]
            for key in ("data_prepare_seconds", "transfer_seconds", "update_seconds", "sync_seconds"):
                self.assertIn(key, record)
                self.assertGreaterEqual(record[key], 0.0)
            self.assertIn("timing", checkpoint)

    def test_resume_rejects_learning_rate_and_optimizer_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=2,
                eval_every=1,
                device="cpu",
                destination=2,
                learning_rate=0.0,
            )
            source = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "source",
                model_factory=tiny_factory,
            )
            source.train(2)
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.PilotWindow(
                    self.plan2,
                    2,
                    replace(config, learning_rate=0.001),
                    pilot_data.PilotDataset(self.plan2),
                    root / "resume",
                    model_factory=tiny_factory,
                    source_checkpoint=source.checkpoint_path,
                )
            self.assertEqual(source.optimizer.param_groups[0]["lr"], 0.0)

    def test_best_missing_rejected_and_unrefreshed_best_copied_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = pilot_training.PilotTrainingConfig(
                mechanism="SYN-01",
                fixture=True,
                physical_batch=3,
                target_updates=2,
                eval_every=2,
                device="cpu",
                destination=2,
                learning_rate=0.0,
            )
            source = pilot_training.PilotWindow(
                self.plan2,
                2,
                config,
                pilot_data.PilotDataset(self.plan2),
                root / "source",
                model_factory=tiny_factory,
            )
            source.train(2)
            source_best_bytes = source.best_path.read_bytes()
            source_best_sha = pilot_training._sha256_file(source.best_path)
            resumed = pilot_training.PilotWindow(
                self.plan2,
                2,
                replace(config, target_updates=4, destination=4),
                pilot_data.PilotDataset(self.plan2),
                root / "resumed",
                model_factory=tiny_factory,
                source_checkpoint=source.checkpoint_path,
            )
            resumed.train(4)
            self.assertEqual(resumed.best_path.read_bytes(), source_best_bytes)
            self.assertEqual(pilot_training._sha256_file(resumed.best_path), source_best_sha)
            manifest = json.loads((resumed.window_manifest_path).read_text(encoding="utf-8"))
            self.assertEqual(manifest["best"]["sha256"], source_best_sha)
            self.assertEqual(manifest["best"]["relative_path"], "windows/T2/best.pt")

            source.best_path.unlink()
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training.PilotWindow(
                    self.plan2,
                    2,
                    replace(config, target_updates=4, destination=4),
                    pilot_data.PilotDataset(self.plan2),
                    root / "missing-best",
                    model_factory=tiny_factory,
                    source_checkpoint=source.checkpoint_path,
                )

    def test_decimal_threshold_and_budget_use_same_rule(self) -> None:
        exact = pilot_training.extension_ratio(0.01, 0.0095)
        self.assertFalse(exact["need_extension"])
        self.assertEqual(exact["ratio_decimal"], "0.05")
        self.assertEqual(exact["threshold_decimal"], "0.0005")
        self.assertTrue(pilot_training.extension_ratio(0.01, 0.0094)["need_extension"])
        self.assertFalse(pilot_training.extension_ratio(0.01, 0.0096)["need_extension"])
        floor = pilot_training.extension_ratio(1e-13, 0.0)
        self.assertTrue(floor["need_extension"])
        self.assertEqual(floor["denominator"], 1e-12)
        self.assertFalse(pilot_training.extension_ratio(0.0, 0.0)["need_extension"])
        exact_budget = pilot_training.budget_limited_from_histories(
            {
                2: [{"update": 2700, "dev_mse": 0.01}, {"update": 3000, "dev_mse": 0.0095}],
                10: [{"update": 2700, "dev_mse": 0.01}, {"update": 3000, "dev_mse": 0.0095}],
            }
        )
        self.assertFalse(exact_budget["budget_limited"])
        above_budget = pilot_training.budget_limited_from_histories(
            {
                2: [{"update": 2700, "dev_mse": 0.01}, {"update": 3000, "dev_mse": 0.0094}],
                10: [{"update": 2700, "dev_mse": 0.01}, {"update": 3000, "dev_mse": 0.0095}],
            }
        )
        self.assertTrue(above_budget["budget_limited"])

    def test_source_extension_preflight_valid_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            result = pilot_training._validate_extension_source(
                source,
                plan=self.real_plan,
                config=config,
            )
            self.assertTrue(result["source_decision"]["need_extension"])
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(
                    source,
                    plan=self.real_plan,
                    config=replace(config, learning_rate=0.0),
                )

            # Forged extension decision: run and decision file still agree but
            # the full curves do not support the recorded decision.
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            forged = copy.deepcopy(run_manifest["extension"])
            forged["windows"]["T2"]["need_extension"] = False
            forged["windows"]["T10"]["need_extension"] = False
            forged["need_extension"] = False
            forged["both_windows_extend"] = False
            run_manifest["extension"] = forged
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (source / "extension_decision.json").write_text(
                json.dumps(forged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            # Remove the best file; source best is mandatory.
            (source / "windows" / "T2" / "best.pt").unlink()
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            # Make a dev update duplicate while keeping both logs coherent.
            latest_path = source / "windows" / "T2" / "latest.pt"
            payload = torch.load(latest_path, map_location="cpu", weights_only=False)
            payload["dev_history"][1]["update"] = 0
            torch.save(payload, latest_path)
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            run_manifest["windows"]["T2"]["dev_curve"] = payload["dev_history"]
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            run_manifest["windows"].pop("T10")
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            latest_path = source / "windows" / "T2" / "latest.pt"
            payload = torch.load(latest_path, map_location="cpu", weights_only=False)
            payload["dev_history"][1]["dev_mse"] = float("nan")
            torch.save(payload, latest_path)
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            run_manifest["windows"]["T2"]["dev_curve"] = payload["dev_history"]
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            latest_path = source / "windows" / "T2" / "latest.pt"
            payload = torch.load(latest_path, map_location="cpu", weights_only=False)
            payload["dev_history"] = payload["dev_history"][:-1]
            torch.save(payload, latest_path)
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            run_manifest["windows"]["T2"]["dev_curve"] = payload["dev_history"]
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            best_path = source / "windows" / "T2" / "best.pt"
            latest_path = source / "windows" / "T2" / "latest.pt"
            best_path.write_bytes(latest_path.read_bytes())
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = self._construct_valid_source(root)
            config = self._source_config(target=3000, device="cuda")
            run_path = source / "run.json"
            run_manifest = json.loads(run_path.read_text(encoding="utf-8"))
            run_manifest["status"] = "complete_3000"
            run_path.write_text(json.dumps(run_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            with self.assertRaises(pilot_training.PilotTrainingError):
                pilot_training._validate_extension_source(source, plan=self.real_plan, config=config)

    def test_initialization_and_summary_failures_are_recorded(self) -> None:
        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=3,
            target_updates=1,
            eval_every=1,
            device="cpu",
            destination=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "initfail"

            def bad_model(seed):
                raise RuntimeError("init failure")

            with self.assertRaises(RuntimeError):
                pilot_training.run_pilot(self.plan2, config, output, model_factory=bad_model)
            failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "initialization")
            self.assertEqual(failure["completed_updates"], 0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "summaryfail"
            original = pilot_training._run_manifest

            def fail_summary(**kwargs):
                raise RuntimeError("summary failure")

            pilot_training._run_manifest = fail_summary
            try:
                with self.assertRaises(RuntimeError):
                    pilot_training.run_pilot(
                        self.plan2,
                        config,
                        output,
                        model_factory=tiny_factory,
                    )
            finally:
                pilot_training._run_manifest = original
            failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
            self.assertEqual(failure["stage"], "summary")
            self.assertEqual(failure["completed_updates"], 1)

    def test_gpu_smoke_unavailable_and_independent_identity(self) -> None:
        from tools import c4b_pilot

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "gpu"
            self.assertEqual(
                c4b_pilot.main(
                    [
                        "--mode",
                        "gpu-smoke",
                        "--device",
                        "cuda",
                        "--output",
                        str(output),
                    ]
                ),
                1,
            )
            self.assertFalse(output.exists())
            self.assertEqual(
                pilot_training._run_record_type(self.plan2, "gpu"),
                "pilot_gpu_smoke_run",
            )
            self.assertEqual(
                pilot_training._run_record_type(self.plan2, "cpu"),
                "pilot_cpu_smoke_run",
            )


if __name__ == "__main__":
    unittest.main()
