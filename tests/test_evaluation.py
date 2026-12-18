"""C3 v2 CPU tests: perturbations, scoring, A4 fixture rows and paired bootstrap.

These tests do not import or train the C2 ConvLSTM and do not use real data.
All A4 records are synthetic_fixture engineering material.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace as dataclass_replace
from decimal import Decimal
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy" or __name__ != "test_evaluation":
        raise
    raise unittest.SkipTest("C3 requires NumPy") from exc

from temporal_review import evaluation, perturbations, records
from temporal_review.synthetic import generate_fixed_group, iter_groups, split_row_for_sample
from tools import c3_validate as c3


def _linear_quantile(values, probability):
    ordered = sorted(float(value) for value in values)
    position = float(probability) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _independent_bootstrap(group_s, group_g, group_d, *, resamples=2000, seed=731):
    first = random.Random(seed)
    indices = tuple(
        tuple(first.randrange(len(group_s)) for _ in range(len(group_s)))
        for _ in range(resamples)
    )
    s_draws = [math.fsum(group_s[index] for index in selection) / len(selection) for selection in indices]
    g_draws = [math.fsum(group_g[index] for index in selection) / len(selection) for selection in indices]
    d_draws = [math.fsum(group_d[index] for index in selection) / len(selection) for selection in indices]
    return {
        "indices": indices,
        "s_draws": s_draws,
        "g_draws": g_draws,
        "d_draws": d_draws,
        "s_interval": (
            _linear_quantile(s_draws, 0.025),
            _linear_quantile(s_draws, 0.975),
        ),
        "g_interval": (
            _linear_quantile(g_draws, 0.025),
            _linear_quantile(g_draws, 0.975),
        ),
        "d_interval": (
            _linear_quantile(d_draws, 0.025),
            _linear_quantile(d_draws, 0.975),
        ),
    }


def _make_a4_fixture(
    root: Path,
    *,
    sample_count: int | None = None,
    include_extended: bool | None = None,
):
    samples = c3._sample_list()
    if sample_count is not None:
        samples = samples[:sample_count]
    split_rows = [split_row_for_sample(sample) for sample in samples]
    source_provider = c3._source_map(samples, split_rows)
    cases = [
        c3._make_clean_and_shuffle(
            output=root,
            sample=sample,
            split_row=split_row,
        )
        for sample, split_row in zip(samples, split_rows)
    ]
    main_rows = [row for case in cases for row in case["main_rows"]]
    if include_extended is None:
        include_extended = True
    extended_rows = [row for case in cases for row in case["full_rows"]] if include_extended else main_rows
    main_root = root / "fixture_main"
    extended_root = root / "fixture_extended"
    config = c3.EXPECTED_CONFIG
    config_sha = c3._sha256_file(config)
    main_validation = c3._build_a4_root(
        root=main_root,
        split_rows=split_rows,
        rows=main_rows,
        config_path=config,
        include_optional=False,
        expected_rows=len(samples) * 70,
        elapsed_seconds=0.0,
        peak_memory_bytes=0,
        source_provider=source_provider,
    )
    extended_validation = None
    if include_extended:
        extended_validation = c3._build_a4_root(
            root=extended_root,
            split_rows=split_rows,
            rows=extended_rows,
            config_path=config,
            include_optional=True,
            expected_rows=len(samples) * 90,
            elapsed_seconds=0.0,
            peak_memory_bytes=0,
            source_provider=source_provider,
        )
    return {
        "samples": samples,
        "split_rows": split_rows,
        "cases": cases,
        "main_rows": main_rows,
        "extended_rows": extended_rows,
        "main_root": main_root,
        "extended_root": extended_root,
        "config": config,
        "config_sha": config_sha,
        "main_validation": main_validation,
        "extended_validation": extended_validation,
        "source_provider": source_provider,
    }


def _make_three_member_a4_fixture(root: Path):
    fixed_syn02 = generate_fixed_group("SYN-02").members
    dev_syn02 = next(iter_groups("SYN-02", "dev", limit=1)).members[0]
    samples = [
        dataclass_replace(fixed_syn02[0], group_id="synthetic-three-member-group"),
        dataclass_replace(fixed_syn02[1], group_id="synthetic-three-member-group"),
        dataclass_replace(dev_syn02, group_id="synthetic-three-member-group"),
    ]
    split_rows = [split_row_for_sample(sample) for sample in samples]
    source_provider = c3._source_map(samples, split_rows)
    cases = [
        c3._make_clean_and_shuffle(output=root, sample=sample, split_row=split_row)
        for sample, split_row in zip(samples, split_rows)
    ]
    rows = [row for case in cases for row in case["main_rows"]]
    validation = c3._build_a4_root(
        root=root / "three_member_main",
        split_rows=split_rows,
        rows=rows,
        config_path=c3.EXPECTED_CONFIG,
        include_optional=False,
        expected_rows=len(samples) * 70,
        elapsed_seconds=0.0,
        peak_memory_bytes=0,
        source_provider=source_provider,
    )
    return {
        "samples": samples,
        "split_rows": split_rows,
        "source_provider": source_provider,
        "rows": rows,
        "validation": validation,
        "root": root / "three_member_main",
    }


class ScoringTests(unittest.TestCase):
    def test_mse_mae_are_float64_per_step_and_not_broadcast(self):
        predictions = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
        targets = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
        targets[0, 0, 0, 0, 0] = 1.0
        targets[0, 3, 0, 1, 1] = 0.5
        scores = evaluation.score_predictions(predictions, targets)
        self.assertEqual(scores.mse.dtype, np.float64)
        self.assertEqual(scores.mae.dtype, np.float64)
        self.assertEqual(scores.mse.shape, (1, 10))
        self.assertEqual(scores.mae.shape, (1, 10))
        self.assertAlmostEqual(float(scores.mse[0, 0]), 1.0 / 4096.0, places=15)
        self.assertAlmostEqual(float(scores.mse[0, 3]), 0.25 / 4096.0, places=15)
        self.assertAlmostEqual(float(scores.mae[0, 3]), 0.5 / 4096.0, places=15)
        self.assertEqual(float(scores.mse[0, 1]), 0.0)

    def test_prediction_contract_rejects_shape_nonfinite_and_range(self):
        target = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
        cases = [
            np.zeros((1, 9, 1, 64, 64), dtype=np.float32),
            np.full((1, 10, 1, 64, 64), np.nan, dtype=np.float32),
            np.full((1, 10, 1, 64, 64), np.inf, dtype=np.float32),
            np.full((1, 10, 1, 64, 64), 1.01, dtype=np.float32),
            np.full((1, 10, 1, 64, 64), -0.01, dtype=np.float32),
            np.zeros((1, 10, 1, 64, 64), dtype=np.float64),
            np.zeros((1, 10, 64, 64), dtype=np.float32),
            np.zeros((0, 10, 1, 64, 64), dtype=np.float32),
        ]
        for prediction in cases:
            with self.subTest(shape=prediction.shape, dtype=prediction.dtype):
                with self.assertRaises(evaluation.EvaluationError):
                    evaluation.score_predictions(prediction, target)
        non_float_target = target.astype(np.float64)
        with self.assertRaises(evaluation.EvaluationError):
            evaluation.score_predictions(target, non_float_target)

    def test_metric_rows_keep_float64_values_and_clean_contract(self):
        sample = c3._sample_list()[0]
        split_row = split_row_for_sample(sample)
        frames = c3._frames(sample)
        history = frames[8:10][None].copy()
        target = frames[10:20][None].copy()
        prediction = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
        scores = evaluation.score_predictions(prediction, target)
        rows = evaluation.metric_rows_for_prediction(
            split_row,
            prediction,
            target,
            run_id="test-run",
            model="test-model",
            seed=2024,
            context=2,
            perturbation="clean",
            repeat=0,
            pixels_changed=0,
            history=history,
        )
        self.assertEqual(len(rows), 10)
        self.assertEqual([row["horizon"] for row in rows], list(range(1, 11)))
        for index, row in enumerate(rows):
            self.assertEqual(row["mse"], float(scores.mse[0, index]))
            self.assertEqual(row["mae"], float(scores.mae[0, index]))
        self.assertTrue(all(row["pixels_changed"] == 0 for row in rows))
        self.assertTrue(all(row["perturbation_seed"] is None for row in rows))
        with self.assertRaises(evaluation.EvaluationError):
            evaluation.metric_rows_for_prediction(
                split_row,
                prediction,
                target,
                run_id="test-run",
                model="test-model",
                seed=2024,
                context=2,
                perturbation="clean",
                repeat=0,
                pixels_changed=1,
                history=history,
            )

    def test_metric_rows_reject_target_shift_single_pixel_and_last_two_changes(self):
        sample = c3._sample_list()[0]
        split_row = split_row_for_sample(sample)
        frames = c3._frames(sample)
        short_history = frames[8:10][None].copy()
        target_original = frames[10:20][None].copy()
        prediction = evaluation.last_frame_copy_predictor(short_history)
        params = dict(
            run_id="target-gate",
            model="test-model",
            seed=2024,
            context=2,
            perturbation="clean",
            repeat=0,
        )
        rows = evaluation.metric_rows_for_prediction(
            split_row,
            prediction,
            target_original,
            mechanism=sample.mechanism,
            history=short_history,
            **params,
        )
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["target_ids"], list(split_row["target_ids"]))
        with self.assertRaises(evaluation.EvaluationError) as shifted:
            evaluation.metric_rows_for_prediction(
                split_row,
                prediction,
                frames[9:19][None].copy(),
                mechanism=sample.mechanism,
                history=short_history,
                **params,
            )
        self.assertEqual(shifted.exception.field, "target_sha256")
        single = target_original.copy()
        single[0, 0, 0, 0, 0] = float(1.0 if single[0, 0, 0, 0, 0] < 0.5 else 0.0)
        with self.assertRaises(evaluation.EvaluationError) as one_pixel:
            evaluation.metric_rows_for_prediction(
                split_row,
                prediction,
                single,
                mechanism=sample.mechanism,
                history=short_history,
                **params,
            )
        self.assertEqual(one_pixel.exception.field, "target_sha256")
        changed_tail = frames[8:10][None].copy()
        changed_tail[0, 0, 0, 0, 0] = float(
            1.0 if changed_tail[0, 0, 0, 0, 0] < 0.5 else 0.0
        )
        with self.assertRaises(evaluation.EvaluationError) as tail:
            evaluation.metric_rows_for_prediction(
                split_row,
                prediction,
                target_original,
                mechanism=sample.mechanism,
                history=changed_tail,
                **params,
            )
        self.assertEqual(tail.exception.field, "protected_tail_sha256")

    def test_source_hash_recompute_matches_b1_and_rejects_split_forgery(self):
        sample = c3._sample_list()[0]
        frames = c3._frames(sample)
        b1 = sample.pixel_hashes()
        hashes = evaluation.source_frame_hashes(frames)
        self.assertEqual(hashes["source_sha256"], b1.source_sha256)
        self.assertEqual(hashes["protected_tail_sha256"], b1.protected_tail_sha256)
        self.assertEqual(hashes["target_sha256"], b1.target_sha256)
        split_row = split_row_for_sample(sample)
        forged = dict(split_row)
        forged["target_sha256"] = "0" * 64
        with self.assertRaises(evaluation.EvaluationError) as error:
            evaluation.verify_split_sources(
                [forged],
                {evaluation.sample_identity_key(forged): frames},
            )
        self.assertEqual(error.exception.field, "target_sha256")


class PerturbationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = c3._sample_list()
        cls.sample = cls.samples[0]
        cls.frames = c3._frames(cls.sample)
        cls.history = cls.frames[:10][None].copy()
        cls.target = cls.frames[10:20][None].copy()
        cls.identity = perturbations.SampleIdentity(
            dataset=cls.sample.dataset,
            split=cls.sample.split,
            mechanism=cls.sample.mechanism,
            group_id=cls.sample.group_id,
            sample_id=cls.sample.sample_id,
            origin=cls.sample.origin,
        )

    def test_five_distinct_nonidentity_permutations_and_stable_seeds(self):
        first = perturbations.shuffle_plans_for_sample(self.identity, base_seed=2024)
        second = perturbations.shuffle_plans_for_sample(self.identity, base_seed=2024)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        self.assertEqual([plan.repeat for plan in first], [1, 2, 3, 4, 5])
        permutations = [plan.permutation for plan in first]
        self.assertEqual(len(set(permutations)), 5)
        self.assertTrue(all(sorted(permutation) == list(range(8)) for permutation in permutations))
        self.assertTrue(all(permutation != tuple(range(8)) for permutation in permutations))
        self.assertTrue(all(plan.attempts >= 1 for plan in first))
        self.assertEqual(len({plan.seed for plan in first}), 5)

    def test_seed_depends_on_identity_repeat_and_base(self):
        base = perturbations.derive_perturbation_seed(self.identity, 1, base_seed=2024)
        self.assertEqual(base, perturbations.derive_perturbation_seed(self.identity, 1, base_seed=2024))
        self.assertNotEqual(base, perturbations.derive_perturbation_seed(self.identity, 2, base_seed=2024))
        self.assertNotEqual(base, perturbations.derive_perturbation_seed(self.identity, 1, base_seed=2025))
        other = perturbations.SampleIdentity(
            dataset=self.identity.dataset,
            split=self.identity.split,
            mechanism=self.identity.mechanism,
            group_id=self.identity.group_id,
            sample_id=self.identity.sample_id + "-other",
            origin=self.identity.origin,
        )
        self.assertNotEqual(base, perturbations.derive_perturbation_seed(other, 1, base_seed=2024))

    def test_batch_order_and_separate_samples_do_not_change_plans(self):
        forward = [
            perturbations.shuffle_plans_for_sample(
                perturbations.SampleIdentity(
                    dataset=sample.dataset,
                    split=sample.split,
                    mechanism=sample.mechanism,
                    group_id=sample.group_id,
                    sample_id=sample.sample_id,
                    origin=sample.origin,
                ),
                base_seed=2024,
            )
            for sample in self.samples
        ]
        backward = [
            perturbations.shuffle_plans_for_sample(
                perturbations.SampleIdentity(
                    dataset=sample.dataset,
                    split=sample.split,
                    mechanism=sample.mechanism,
                    group_id=sample.group_id,
                    sample_id=sample.sample_id,
                    origin=sample.origin,
                ),
                base_seed=2024,
            )
            for sample in reversed(self.samples)
        ]
        self.assertEqual(forward, list(reversed(backward)))
        pairs = [(plan.repeat, plan.seed, plan.permutation) for plan in forward[0]]
        self.assertEqual(pairs, [(plan.repeat, plan.seed, plan.permutation) for plan in backward[-1]])

    def test_permutation_preserves_last_two_and_original(self):
        original = self.history.copy()
        plans = perturbations.shuffle_plans_for_sample(self.identity, base_seed=2024)
        for plan in plans:
            transformed = perturbations.apply_permutation(self.history, plan.permutation)
            self.assertTrue(np.array_equal(transformed[:, 8:], self.history[:, 8:]))
            self.assertTrue(np.array_equal(self.history, original))
            self.assertGreater(perturbations.changed_pixel_count(self.history, transformed), 0)

    def test_reverse_fill_and_changed_counts(self):
        original = self.history.copy()
        reverse = perturbations.reverse_prefix(self.history)
        fill = perturbations.fill_prefix(self.history)
        self.assertTrue(np.array_equal(reverse[:, 0:8], self.history[:, 7::-1]))
        self.assertTrue(np.array_equal(reverse[:, 8:], self.history[:, 8:]))
        self.assertTrue(np.array_equal(fill[:, 0:8], np.repeat(self.history[:, 8:9], 8, axis=1)))
        self.assertTrue(np.array_equal(fill[:, 8:], self.history[:, 8:]))
        self.assertTrue(np.array_equal(self.history, original))
        self.assertGreater(perturbations.changed_pixel_count(self.history, reverse), 0)
        self.assertGreater(perturbations.changed_pixel_count(self.history, fill), 0)
        self.assertEqual(perturbations.changed_pixel_count(self.history, self.history), 0)

    def test_all_static_keeps_permutations_and_zero_changed_pixels(self):
        static = np.zeros((1, 10, 1, 64, 64), dtype=np.float32)
        plans = perturbations.shuffle_plans_for_sample(self.identity, base_seed=2024)
        self.assertEqual(len({plan.permutation for plan in plans}), 5)
        for plan in plans:
            transformed = perturbations.apply_permutation(static, plan.permutation)
            self.assertEqual(perturbations.changed_pixel_count(static, transformed), 0)
            self.assertTrue(np.array_equal(static, transformed))

    def test_all_static_fixture_zero_changes_enter_summary(self):
        fixture = c3._static_perturbation_fixture()
        summary = fixture["summary"]
        self.assertEqual(summary["shuffle_plans"], 5)
        self.assertEqual(summary["distinct_permutations"], 5)
        self.assertEqual(summary["rows_by_perturbation"], {"clean": 1, "shuffle": 5, "reverse": 1, "fill": 1})
        self.assertEqual(summary["zero_change_rows"], 8)
        self.assertEqual(summary["zero_change_shuffle_rows"], 5)
        self.assertTrue(summary["pixels_changed_all_zero"])
        self.assertTrue(all(row["pixels_changed"] == 0 for row in fixture["rows"]))

    def test_history_contract_and_illegal_permutation(self):
        for history in (
            np.zeros((1, 9, 1, 64, 64), dtype=np.float32),
            np.zeros((0, 10, 1, 64, 64), dtype=np.float32),
            np.zeros((1, 10, 1, 64, 64), dtype=np.float64),
            np.full((1, 10, 1, 64, 64), np.nan, dtype=np.float32),
            np.full((1, 10, 1, 64, 64), 1.1, dtype=np.float32),
        ):
            with self.assertRaises(perturbations.PerturbationError):
                perturbations.validate_history(history)
        with self.assertRaises(perturbations.PerturbationError):
            perturbations.apply_permutation(self.history, (0, 0, 2, 3, 4, 5, 6, 7))
        with self.assertRaises(perturbations.PerturbationError):
            perturbations.apply_permutation(self.history, (0, 1, 2, 3, 4, 5, 6))

    def test_two_plus_one_tail_prediction_batch(self):
        long_histories = np.concatenate(
            [c3._frames(sample)[:10][None] for sample in self.samples[:3]],
            axis=0,
        ).astype(np.float32)
        full = evaluation.prefix_order_probe_predictor(long_histories)
        first = evaluation.prefix_order_probe_predictor(long_histories[:2])
        tail = evaluation.prefix_order_probe_predictor(long_histories[2:])
        self.assertTrue(np.array_equal(full[:2], first))
        self.assertTrue(np.array_equal(full[2:], tail))
        short_histories = np.concatenate(
            [c3._frames(sample)[8:10][None] for sample in self.samples[:3]],
            axis=0,
        ).astype(np.float32)
        short_full = evaluation.last_frame_copy_predictor(short_histories)
        short_tail = evaluation.last_frame_copy_predictor(short_histories[2:])
        self.assertTrue(np.array_equal(short_full[2:], short_tail))


class AggregationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = c3._sample_list()
        cls.sample = cls.samples[0]
        cls.case = c3._make_clean_and_shuffle(
            output=Path("."),
            sample=cls.sample,
            split_row=split_row_for_sample(cls.sample),
        )

    def test_hand_example_s_g_d(self):
        e2 = Decimal("0.012")
        e10 = Decimal("0.010")
        ep = Decimal("0.019")
        self.assertEqual(ep - e10, Decimal("0.009"))
        self.assertEqual(e2 - e10, Decimal("0.002"))
        self.assertEqual(ep - e2, Decimal("0.007"))
        hand = {"e2": 0.012, "e10": 0.010, "ep": 0.019}
        self.assertAlmostEqual(hand["ep"] - hand["e10"], 0.009, places=15)
        self.assertAlmostEqual(hand["e2"] - hand["e10"], 0.002, places=15)
        self.assertAlmostEqual(hand["ep"] - hand["e2"], 0.007, places=15)

    def test_group_sizes_two_and_one_are_group_weighted(self):
        weighted_samples = [
            c3._make_sample_effect(mechanism="SYN-01", group_id="g1", sample_id="g1-a", e2=0.010, e10=0.005, ep=0.020),
            c3._make_sample_effect(mechanism="SYN-01", group_id="g1", sample_id="g1-b", e2=0.010, e10=0.005, ep=0.020),
            c3._make_sample_effect(mechanism="SYN-01", group_id="g2", sample_id="g2-a", e2=0.100, e10=0.050, ep=0.200),
        ]
        groups = evaluation.group_effects(weighted_samples)
        strata = evaluation.stratum_effects(groups)
        self.assertEqual([group.member_count for group in groups], [2, 1])
        self.assertEqual([group.e2 for group in groups], [0.010, 0.100])
        self.assertAlmostEqual(strata[0].e2, 0.055, places=15)
        self.assertNotAlmostEqual(strata[0].e2, 0.04, places=15)
        self.assertAlmostEqual(strata[0].s, 0.5 * (0.015 + 0.150), places=15)
        self.assertAlmostEqual(strata[0].g, 0.5 * (0.005 + 0.050), places=15)
        self.assertAlmostEqual(strata[0].d, 0.5 * (0.010 + 0.100), places=15)

    def test_per_sample_effects_from_a4_rows_and_repeat_then_step_order(self):
        effects = evaluation.per_sample_effects(self.case["full_rows"])
        self.assertEqual(len(effects), 1)
        effect = effects[0]
        self.assertEqual(len(effect.short_step_mse), 10)
        self.assertEqual(len(effect.long_step_mse), 10)
        self.assertEqual(len(effect.shuffle_repeat_means), 5)
        self.assertEqual(len(effect.shuffle_step_mse), 10)
        self.assertAlmostEqual(effect.e2, float(np.mean(effect.short_step_mse)), places=15)
        self.assertAlmostEqual(effect.e10, float(np.mean(effect.long_step_mse)), places=15)
        self.assertAlmostEqual(effect.ep, float(np.mean(effect.shuffle_repeat_means)), places=15)
        self.assertAlmostEqual(effect.s, effect.ep - effect.e10, places=15)
        self.assertAlmostEqual(effect.g, effect.e2 - effect.e10, places=15)
        self.assertAlmostEqual(effect.d, effect.ep - effect.e2, places=15)
        self.assertIsNotNone(effect.e_reverse)
        self.assertIsNotNone(effect.e_fill)
        # Ep is the equal-repeat mean of per-repeat ten-step means; reverse/fill
        # have their own fields and are never part of that average.

    def test_missing_repeat_or_step_stops_per_sample_summary(self):
        rows = [dict(row) for row in self.case["full_rows"]]
        missing_repeat = [row for row in rows if not (row["perturbation"] == "shuffle" and row["repeat"] == 5)]
        missing_step = [
            row for row in rows
            if not (row["perturbation"] == "shuffle" and row["repeat"] == 1 and row["horizon"] == 10)
        ]
        with self.assertRaises(Exception):
            evaluation.per_sample_effects(missing_repeat)
        with self.assertRaises(Exception):
            evaluation.per_sample_effects(missing_step)

    def test_random_row_order_and_last_frame_negative_and_prefix_probe(self):
        rows = list(reversed(self.case["full_rows"]))
        effects = evaluation.per_sample_effects(rows)
        self.assertEqual(len(effects), 1)
        controls = self.case["control_rows"]
        self.assertTrue(all(row["last_frame_copy_identical"] for row in controls))
        probes = self.case["probe_rows"]
        self.assertTrue(all(row["prefix_probe_changed"] for row in probes))

    def test_short_and_long_interfaces_are_independent_and_prefix_sensitive(self):
        short_history = c3._frames(self.sample)[8:10][None]
        long_history = c3._frames(self.sample)[:10][None]
        short_clean = evaluation.last_frame_copy_predictor(short_history)
        long_clean = evaluation.prefix_order_probe_predictor(long_history)
        plan = perturbations.shuffle_plans_for_sample(
            perturbations.SampleIdentity(
                dataset=self.sample.dataset,
                split=self.sample.split,
                mechanism=self.sample.mechanism,
                group_id=self.sample.group_id,
                sample_id=self.sample.sample_id,
                origin=self.sample.origin,
            ),
            base_seed=2024,
        )[0]
        perturbed = perturbations.apply_permutation(long_history, plan.permutation)
        self.assertTrue(np.array_equal(short_clean, evaluation.last_frame_copy_predictor(short_history)))
        self.assertTrue(np.array_equal(
            evaluation.last_frame_copy_predictor(long_history),
            evaluation.last_frame_copy_predictor(perturbed),
        ))
        self.assertFalse(np.array_equal(long_clean, evaluation.prefix_order_probe_predictor(perturbed)))


class BootstrapTests(unittest.TestCase):
    def _groups(self):
        return [
            c3._make_group_effect(group_id="g4", e2=0.008, e10=0.009, ep=0.009),
            c3._make_group_effect(group_id="g2", e2=0.020, e10=0.010, ep=0.020),
            c3._make_group_effect(group_id="g1", e2=0.010, e10=0.008, ep=0.015),
            c3._make_group_effect(group_id="g3", e2=0.012, e10=0.013, ep=0.010),
            c3._make_group_effect(group_id="g5", e2=0.015, e10=0.011, ep=0.018),
            c3._make_group_effect(group_id="g6", e2=0.011, e10=0.011, ep=0.011),
        ]

    def test_protocol_parameters_sorted_groups_and_independent_recompute(self):
        groups = self._groups()
        result = evaluation.paired_group_bootstrap(groups)
        self.assertEqual(result.group_ids, tuple(sorted(group.group_id for group in groups)))
        self.assertEqual(result.resamples, 2000)
        self.assertEqual(result.bootstrap_seed, 731)
        self.assertEqual(result.quantiles, (0.025, 0.975))
        self.assertEqual(result.quantile_method, "numpy.quantile(method='linear')")
        self.assertIn("random.Random", result.generator)
        expected = _independent_bootstrap(
            list(result.group_s), list(result.group_g), list(result.group_d)
        )
        self.assertEqual(result.indices, expected["indices"])
        for actual, independent in zip(result.s_bootstrap, expected["s_draws"]):
            self.assertAlmostEqual(actual, independent, places=15)
        for actual, independent in zip(result.g_bootstrap, expected["g_draws"]):
            self.assertAlmostEqual(actual, independent, places=15)
        for actual, independent in zip(result.d_bootstrap, expected["d_draws"]):
            self.assertAlmostEqual(actual, independent, places=15)
        for actual, independent in (
            (result.s_interval, expected["s_interval"]),
            (result.g_interval, expected["g_interval"]),
            (result.d_interval, expected["d_interval"]),
        ):
            self.assertAlmostEqual(actual[0], independent[0], places=15)
            self.assertAlmostEqual(actual[1], independent[1], places=15)

    def test_d_interval_is_from_paired_differences_and_negative_zero_ok(self):
        groups = self._groups() + [
            c3._make_group_effect(group_id="g7", e2=0.005, e10=0.010, ep=0.003),
            c3._make_group_effect(group_id="g8", e2=0.006, e10=0.006, ep=0.006),
        ]
        result = evaluation.paired_group_bootstrap(groups)
        d_manual = [
            sum(result.group_d[index] for index in selection) / len(selection)
            for selection in result.indices
        ]
        for actual, manual in zip(result.d_bootstrap, d_manual):
            self.assertAlmostEqual(actual, manual, places=15)
        # The fixture covers negative and exact-zero group effects.
        self.assertTrue(any(value < 0.0 for value in result.group_s))
        self.assertTrue(any(value < 0.0 for value in result.group_g))
        self.assertTrue(any(value == 0.0 for value in result.group_s))
        # D is resampled directly from paired per-group differences.
        self.assertAlmostEqual(result.s_point, result.d_point + result.g_point, places=15)

    def test_bootstrap_rejects_mixed_strata_and_bad_parameters(self):
        groups = self._groups()
        other = c3._make_group_effect(group_id="g9", e2=0.01, e10=0.01, ep=0.01)
        other = evaluation.GroupEffect(
            **{**other.__dict__, "mechanism": "SYN-02"}
        )
        with self.assertRaises(evaluation.EvaluationError):
            evaluation.paired_group_bootstrap(groups + [other])
        with self.assertRaises(evaluation.EvaluationError):
            evaluation.paired_group_bootstrap(groups, resamples=0)
        with self.assertRaises(evaluation.EvaluationError):
            evaluation.paired_group_bootstrap(groups, seed=True)


class A4FixtureTests(unittest.TestCase):
    def test_main_and_extended_a4_roundtrip_three_samples_values(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            self.assertEqual(len(fixture["main_rows"]), 3 * 70)
            self.assertEqual(len(fixture["extended_rows"]), 3 * 90)
            self.assertEqual(fixture["main_validation"]["summary"]["sample_count"], 3)
            self.assertEqual(fixture["main_validation"]["summary"]["row_count"], 210)
            self.assertEqual(fixture["main_validation"]["summary"]["clean_rows"], 60)
            self.assertEqual(fixture["main_validation"]["summary"]["shuffle_rows"], 150)
            self.assertEqual(fixture["extended_validation"]["summary"]["row_count"], 270)
            self.assertEqual(fixture["extended_validation"]["summary"]["optional_rows"], 60)
            main_read = records.read_metrics(fixture["config"], fixture["main_root"])
            extended_read = records.read_metrics(fixture["config"], fixture["extended_root"])
            self.assertEqual(len(main_read), 210)
            self.assertEqual(len(extended_read), 270)
            self.assertEqual(
                Counter_(
                    (row["sample_id"], row["context"], row["perturbation"], row["repeat"], row["horizon"])
                    for row in extended_read
                ).most_common(1)[0][1],
                1,
            )
            short_clean = [
                row for row in main_read
                if row["context"] == 2 and row["perturbation"] == "clean"
            ]
            self.assertEqual(len(short_clean), 3 * 10)
            self.assertTrue(all(row["perturbation_seed"] is None for row in short_clean))
            self.assertTrue(all(row["pixels_changed"] == 0 for row in short_clean))
            first = next(row for row in extended_read if row["perturbation"] == "shuffle")
            for field in ("run_id", "dataset", "split", "source_id", "group_id", "sample_id", "origin", "target_ids", "seed", "model", "context", "horizon", "perturbation", "repeat", "mse", "mae", "perturbation_seed", "permutation", "protected_tail_sha256", "target_sha256", "pixels_changed"):
                self.assertIn(field, first)
            self.assertTrue(all(row["protected_tail_sha256"] == split_row_for_sample(fixture["samples"][0])["protected_tail_sha256"] for row in extended_read if row["sample_id"] == fixture["samples"][0].sample_id))

    def test_main_a4_fixture_metadata_is_synthetic_fixture_not_training(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            manifest = records.read_run_manifest(fixture["config"], fixture["main_root"], c3.LONG_RUN_ID)
            self.assertEqual(manifest["record_type"], "synthetic_fixture")
            self.assertEqual(manifest["updates"], 0)
            self.assertFalse(manifest["training"])
            self.assertTrue(manifest["fixture_only"])
            self.assertEqual(manifest["status"], "success")
            self.assertEqual(manifest["dataset"], "synthetic_fixture")
            self.assertEqual(manifest["prediction_length"], 10)
            self.assertEqual(manifest["model"], c3.FIXTURE_MODEL)
            self.assertEqual(manifest["seed"], 2024)
            self.assertEqual(manifest["device"], "cpu")
            self.assertFalse(any("cuda" in str(value).lower() for value in manifest.values()))
            self.assertEqual(
                manifest["data_sha256"],
                c3._sha256_file(fixture["main_root"] / "data" / "derived" / "split.jsonl"),
            )
            self.assertEqual(manifest["config_sha256"], c3._sha256_file(fixture["config"]))

    def test_negative_a4_cases_all_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            config = fixture["config"]
            rows = records.read_metrics(config, fixture["main_root"])
            manifests = [
                records.read_run_manifest(config, fixture["main_root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(config, fixture["main_root"], c3.LONG_RUN_ID),
            ]
            negatives = c3._negative_checks(
                split_rows=fixture["split_rows"],
                main_rows=True,
                rows=rows,
                manifests=manifests,
                config_sha=fixture["main_validation"]["config_sha256"],
                data_sha=fixture["main_validation"]["data_sha256"],
                source_provider=fixture["source_provider"],
            )
            extended_rows = records.read_metrics(config, fixture["extended_root"])
            extended_manifests = [
                records.read_run_manifest(config, fixture["extended_root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(config, fixture["extended_root"], c3.LONG_RUN_ID),
            ]
            negatives += c3._negative_checks(
                split_rows=fixture["split_rows"],
                main_rows=False,
                rows=extended_rows,
                manifests=extended_manifests,
                config_sha=fixture["extended_validation"]["config_sha256"],
                data_sha=fixture["extended_validation"]["data_sha256"],
                source_provider=fixture["source_provider"],
            )
            self.assertGreaterEqual(len(negatives), 16)
            self.assertTrue(all(row["failed_as_expected"] for row in negatives))
            names = {row["case"] for row in negatives}
            for required in (
                "missing_long_clean",
                "missing_shuffle_repeat",
                "missing_prediction_step",
                "both_windows_missing_tail",
                "duplicate_row",
                "illegal_permutation",
                "wrong_pixels_changed",
                "off_by_one_target_ids",
                "nonfinite_metric",
                "wrong_run",
                "missing_short_manifest",
                "wrong_config_hash",
                "wrong_data_hash",
                "truncated_prediction",
                "nonfinite_prediction",
                "out_of_range_prediction",
                "target_shifted_one_frame",
                "target_single_pixel_changed",
                "protected_last_two_frames_changed",
                "all_steps_wrong_pixels_zero",
                "all_steps_wrong_pixels_999999",
                "all_steps_wrong_seed_plus_one",
                "all_steps_wrong_permutation_cyclic",
                "reverse_wrong_pixels",
                "fill_wrong_pixels",
                "one_member_mechanism",
                "whole_group_mechanism",
            ):
                self.assertIn(required, names)

    def test_random_row_order_2plus1_tail_and_cross_process(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            config = fixture["config"]
            rows = records.read_metrics(config, fixture["main_root"])
            manifests = [
                records.read_run_manifest(config, fixture["main_root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(config, fixture["main_root"], c3.LONG_RUN_ID),
            ]
            shuffled = list(reversed(rows))
            evaluation.checked_evaluation(
                fixture["split_rows"],
                shuffled,
                manifests,
                fixture["source_provider"],
                expected_split=c3.EXPECTED_SPLIT,
                expected_config_sha256=fixture["main_validation"]["config_sha256"],
                expected_data_sha256=fixture["main_validation"]["data_sha256"],
                expected_dataset=c3.EXPECTED_DATASET,
                include_optional=False,
            )
            cross_process = c3._cross_process_evidence()
            self.assertTrue(cross_process["match"])
            self.assertEqual(cross_process["exit_code"], 0)
            # Two-plus-one tail on the short interface, independent of batch.
            histories = np.concatenate(
                [c3._frames(sample)[8:10][None] for sample in fixture["samples"]],
                axis=0,
            ).astype(np.float32)
            full = evaluation.last_frame_copy_predictor(histories)
            self.assertTrue(np.array_equal(full[:2], evaluation.last_frame_copy_predictor(histories[:2])))
            self.assertTrue(np.array_equal(full[2:], evaluation.last_frame_copy_predictor(histories[2:])))

    def test_a4_expected_sample_table_is_independent_and_required(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            with self.assertRaises(Exception):
                records.validate_evaluation(
                    fixture["split_rows"][:2],
                    records.read_metrics(fixture["config"], fixture["main_root"]),
                    [
                        records.read_run_manifest(fixture["config"], fixture["main_root"], c3.SHORT_RUN_ID),
                        records.read_run_manifest(fixture["config"], fixture["main_root"], c3.LONG_RUN_ID),
                    ],
                    expected_split=c3.EXPECTED_SPLIT,
                    expected_config_sha256=fixture["main_validation"]["config_sha256"],
                    expected_data_sha256=fixture["main_validation"]["data_sha256"],
                    expected_dataset=c3.EXPECTED_DATASET,
                    include_optional=False,
                )

    def test_checked_entry_recomputes_source_and_rejects_source_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            config = fixture["config"]
            rows = records.read_metrics(config, fixture["extended_root"])
            manifests = [
                records.read_run_manifest(config, fixture["extended_root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(config, fixture["extended_root"], c3.LONG_RUN_ID),
            ]
            checked = evaluation.checked_evaluation(
                fixture["split_rows"],
                rows,
                manifests,
                fixture["source_provider"],
                expected_split=c3.EXPECTED_SPLIT,
                expected_config_sha256=fixture["extended_validation"]["config_sha256"],
                expected_data_sha256=fixture["extended_validation"]["data_sha256"],
                expected_dataset=c3.EXPECTED_DATASET,
                include_optional=True,
            )
            self.assertEqual(len(checked.source_checks), 3)
            self.assertEqual(len(checked.metric_checks), 270)
            self.assertEqual(len(checked.samples), 3)
            self.assertEqual(len(checked.groups), 2)
            self.assertEqual(len(checked.strata), 2)
            bad_sources = dict(fixture["source_provider"])
            bad_key = evaluation.sample_identity_key(fixture["split_rows"][0])
            bad_frames = bad_sources[bad_key].copy()
            bad_frames[8, 0, 0, 0] = float(1.0 if bad_frames[8, 0, 0, 0] < 0.5 else 0.0)
            bad_sources[bad_key] = bad_frames
            with self.assertRaises(evaluation.EvaluationError) as error:
                evaluation.checked_evaluation(
                    fixture["split_rows"],
                    rows,
                    manifests,
                    bad_sources,
                    expected_split=c3.EXPECTED_SPLIT,
                    expected_config_sha256=fixture["extended_validation"]["config_sha256"],
                    expected_data_sha256=fixture["extended_validation"]["data_sha256"],
                    expected_dataset=c3.EXPECTED_DATASET,
                    include_optional=True,
                )
            self.assertEqual(error.exception.field, "source_sha256")
            with self.assertRaises(evaluation.EvaluationError):
                evaluation.checked_evaluation(
                    fixture["split_rows"],
                    rows,
                    manifests,
                    {key: value for key, value in list(fixture["source_provider"].items())[1:]},
                    expected_split=c3.EXPECTED_SPLIT,
                    expected_config_sha256=fixture["extended_validation"]["config_sha256"],
                    expected_data_sha256=fixture["extended_validation"]["data_sha256"],
                    expected_dataset=c3.EXPECTED_DATASET,
                    include_optional=True,
                )

    def test_checked_entry_rejects_coherent_ten_step_perturbation_forgeries(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=3)
            config = fixture["config"]
            rows = records.read_metrics(config, fixture["main_root"])
            manifests = [
                records.read_run_manifest(config, fixture["main_root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(config, fixture["main_root"], c3.LONG_RUN_ID),
            ]
            sample_id = fixture["split_rows"][0]["sample_id"]
            for case, mutation, expected_field in (
                ("pixels_zero", lambda row: row.__setitem__("pixels_changed", 0), "pixels_changed"),
                ("pixels_999999", lambda row: row.__setitem__("pixels_changed", 999999), "pixels_changed"),
                (
                    "seed_plus_one",
                    lambda row: row.__setitem__("perturbation_seed", int(row["perturbation_seed"]) + 1),
                    "perturbation_seed",
                ),
                (
                    "permutation_cyclic",
                    lambda row: row.__setitem__(
                        "permutation", list(row["permutation"])[1:] + list(row["permutation"])[:1]
                    ),
                    "permutation",
                ),
            ):
                candidate = [dict(row) for row in rows]
                for row in candidate:
                    if row["sample_id"] == sample_id and row["perturbation"] == "shuffle" and row["repeat"] == 1:
                        mutation(row)
                with self.assertRaises(evaluation.EvaluationError) as error:
                    evaluation.checked_evaluation(
                        fixture["split_rows"],
                        candidate,
                        manifests,
                        fixture["source_provider"],
                        expected_split=c3.EXPECTED_SPLIT,
                        expected_config_sha256=fixture["main_validation"]["config_sha256"],
                        expected_data_sha256=fixture["main_validation"]["data_sha256"],
                        expected_dataset=c3.EXPECTED_DATASET,
                        include_optional=False,
                    )
                self.assertEqual(error.exception.field, expected_field, case)

    def test_three_member_group_is_authoritative_from_split(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_three_member_a4_fixture(Path(directory))
            checked = fixture["validation"]["checked"]
            self.assertEqual(len(checked.groups), 1)
            self.assertEqual(checked.groups[0].member_count, 3)
            self.assertEqual(set(checked.groups[0].members), {sample.sample_id for sample in fixture["samples"]})
            manifests = [
                records.read_run_manifest(c3.EXPECTED_CONFIG, fixture["root"], c3.SHORT_RUN_ID),
                records.read_run_manifest(c3.EXPECTED_CONFIG, fixture["root"], c3.LONG_RUN_ID),
            ]
            rows = records.read_metrics(c3.EXPECTED_CONFIG, fixture["root"])
            member_id = fixture["samples"][0].sample_id
            one_member = [dict(row) for row in rows]
            for row in one_member:
                if row["sample_id"] == member_id:
                    row["mechanism"] = "SYN-01"
            with self.assertRaises(evaluation.EvaluationError):
                evaluation.checked_evaluation(
                    fixture["split_rows"],
                    one_member,
                    manifests,
                    fixture["source_provider"],
                    expected_split=c3.EXPECTED_SPLIT,
                    expected_config_sha256=fixture["validation"]["config_sha256"],
                    expected_data_sha256=fixture["validation"]["data_sha256"],
                    expected_dataset=c3.EXPECTED_DATASET,
                    include_optional=False,
                )
            whole = [dict(row) for row in rows]
            for row in whole:
                row["mechanism"] = "SYN-01"
            with self.assertRaises(evaluation.EvaluationError):
                evaluation.checked_evaluation(
                    fixture["split_rows"],
                    whole,
                    manifests,
                    fixture["source_provider"],
                    expected_split=c3.EXPECTED_SPLIT,
                    expected_config_sha256=fixture["validation"]["config_sha256"],
                    expected_data_sha256=fixture["validation"]["data_sha256"],
                    expected_dataset=c3.EXPECTED_DATASET,
                    include_optional=False,
                )

    def test_history_matches_the_window_and_transform(self):
        sample = c3._sample_list()[0]
        split = split_row_for_sample(sample)
        frames = c3._frames(sample)
        x = frames[:10][None].copy()
        target = frames[10:][None].copy()
        plan = perturbations.shuffle_plans_for_sample(c3._identity(sample))[0]
        for kind, history in (
            ("clean", x.copy()),
            ("shuffle", perturbations.apply_permutation(x, plan.permutation)),
            ("reverse", perturbations.reverse_prefix(x)),
            ("fill", perturbations.fill_prefix(x)),
        ):
            options = dict(run_id="test", model="probe", seed=2024, context=10,
                           perturbation=kind, repeat=0,
                           pixels_changed=perturbations.changed_pixel_count(x, history))
            if kind == "shuffle":
                options.update(repeat=1, permutation=plan.permutation,
                               perturbation_seed=plan.seed)
            pred = evaluation.prefix_order_probe_predictor(history)
            with self.subTest(kind=kind):
                evaluation.metric_rows_for_prediction(split, pred, target, history=history, **options)
                wrong = x.copy()
                if kind == "clean":
                    wrong[0, 0, 0, 0, 0] = 1
                for bad in (wrong, history[:, -2:]):
                    with self.assertRaises(evaluation.EvaluationError):
                        evaluation.metric_rows_for_prediction(split, pred, target, history=bad, **options)

    def test_readback_requires_actual_file_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = _make_a4_fixture(Path(directory), sample_count=1, include_extended=False)
            root = fixture["main_root"]
            cfg = Path(directory) / "pilot.toml"
            cfg.write_bytes(Path(fixture["config"]).read_bytes())
            def check():
                return evaluation.load_checked_evaluation(
                    str(cfg), str(root), [c3.SHORT_RUN_ID, c3.LONG_RUN_ID],
                    fixture["source_provider"], expected_split="dev",
                    expected_config_sha256=fixture["config_sha"],
                    expected_data_sha256=fixture["main_validation"]["data_sha256"],
                )
            check()
            for path, field in ((cfg, "config_sha256"),
                                (root / "data" / "derived" / "split.jsonl", "data_sha256")):
                original = path.read_bytes()
                path.write_bytes(b" " + original)
                with self.assertRaises(evaluation.EvaluationError) as error:
                    check()
                self.assertEqual(error.exception.field, field)
                path.write_bytes(original)

    def test_static_control_full_a4_positive_control(self):
        static = c3._static_a4_control(c3.EXPECTED_CONFIG)
        self.assertEqual(static["sample_count"], 1)
        self.assertEqual(static["main_rows"], 70)
        self.assertEqual(static["clean_rows"], 20)
        self.assertEqual(static["shuffle_rows"], 50)
        self.assertEqual(static["optional_rows"], 0)
        self.assertEqual(static["run_count"], 2)
        self.assertEqual(static["group_count"], 1)
        self.assertEqual(static["stratum_count"], 1)
        self.assertEqual(static["shuffle_repeats"], 5)
        self.assertEqual(static["shuffle_permutations_distinct"], 5)
        self.assertTrue(static["all_permutations_nonidentity"])
        self.assertEqual(static["shuffle_rows_with_zero_changed_pixels"], 50)
        self.assertTrue(static["all_pixels_changed_zero"])
        self.assertTrue(static["zero_effect"])
        self.assertEqual((static["s"], static["g"], static["d"]), (0.0, 0.0, 0.0))
        self.assertEqual(static["source_checks"], 1)
        self.assertEqual(static["metric_checks"], 70)
        self.assertEqual(static["checked"]["postread_checks"], 70)
        self.assertEqual(static["checked"]["prewrite_checks"], 70)
        self.assertEqual(static["a4_summary"]["row_count"], 70)


# Small helper kept local to avoid depending on collections in test code.
def Counter_(iterable):
    from collections import Counter

    return Counter(iterable)


if __name__ == "__main__":
    unittest.main()
