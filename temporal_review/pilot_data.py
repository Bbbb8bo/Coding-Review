"""C4b-3 pilot data plans, identity checks and deterministic sample schedules.

This module uses the frozen B1/B2 generators and A4 identity rows. It never
touches pilot_check or formal-test data. Real plans retain all group/source/
pixel/target identity and split digests without retaining every pixel payload
in memory; the training dataset regenerates groups on demand and caches a
bounded number of them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np

try:
    import torch
except ModuleNotFoundError as error:  # pragma: no cover
    if error.name != "torch":
        raise
    torch = None

from temporal_review import occlusion, synthetic
from temporal_review import records


MECHANISMS = ("SYN-01", "SYN-02", "SYN-03")
INITIAL_MECHANISMS = ("SYN-01", "SYN-03")
TRAIN_GROUPS = 1024
DEV_GROUPS = 128
FIXTURE_TRAIN_GROUPS = 8
FIXTURE_DEV_GROUPS = 3
TRAIN_BASE_SEED = 1101
DEV_BASE_SEED = 1102
TRAINING_SEED = 2024
EFFECTIVE_BATCH = 8
CONTEXT_LENGTHS = (2, 10)
HORIZON = 10
PLANNED_UPDATES = 1500
SCHEDULE_ALGORITHM = (
    "stable sample-id base order; deterministic per-epoch shuffle keyed by "
    "(training_seed, mechanism, epoch); fixed batch size 8; no process RNG"
)


class PilotDataError(RuntimeError):
    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


def _stable_seed(*parts: Any) -> int:
    payload = json.dumps(
        parts,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PilotSample:
    sample_id: str
    group_id: str
    mechanism: str
    split: str
    group_index: int
    member_index: int
    member_weight: float
    source_id: str
    origin: int
    frame_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    source_sha256: str
    target_sha256: str
    protected_tail_sha256: str
    pair_id: str | None
    generator_seed: int
    generator_version: str
    a4_row: Mapping[str, Any]

    def metadata(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "group_id": self.group_id,
            "mechanism": self.mechanism,
            "split": self.split,
            "group_index": self.group_index,
            "member_index": self.member_index,
            "member_weight": self.member_weight,
            "source_id": self.source_id,
            "origin": self.origin,
            "frame_ids": list(self.frame_ids),
            "target_ids": list(self.target_ids),
            "source_sha256": self.source_sha256,
            "target_sha256": self.target_sha256,
            "protected_tail_sha256": self.protected_tail_sha256,
            "pair_id": self.pair_id,
            "generator_seed": self.generator_seed,
            "generator_version": self.generator_version,
            "a4_row": copy.deepcopy(dict(self.a4_row)),
        }


@dataclass(frozen=True)
class PilotGroup:
    group_id: str
    mechanism: str
    split: str
    group_index: int
    pair_id: str | None
    member_weights: tuple[float, ...]
    sample_ids: tuple[str, ...]
    generator_seed: int

    def metadata(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "mechanism": self.mechanism,
            "split": self.split,
            "group_index": self.group_index,
            "pair_id": self.pair_id,
            "member_weights": list(self.member_weights),
            "sample_ids": list(self.sample_ids),
            "generator_seed": self.generator_seed,
        }


@dataclass(frozen=True)
class PilotPlan:
    mechanism: str
    fixture: bool
    train_groups: int
    dev_groups: int
    train_base_seed: int
    dev_base_seed: int
    training_seed: int
    planned_updates: int
    effective_batch: int
    groups: tuple[PilotGroup, ...]
    samples: tuple[PilotSample, ...]
    split_sha256: str
    schedule_sha256: str
    plan_sha256: str
    record_type: str
    schedule: tuple[Mapping[str, Any], ...] = ()

    def train_samples(self) -> tuple[PilotSample, ...]:
        return tuple(sample for sample in self.samples if sample.split == "train")

    def dev_samples(self) -> tuple[PilotSample, ...]:
        return tuple(sample for sample in self.samples if sample.split == "dev")

    def sample_map(self) -> dict[str, PilotSample]:
        return {sample.sample_id: sample for sample in self.samples}

    def group_map(self) -> dict[str, PilotGroup]:
        return {group.group_id: group for group in self.groups}

    def train_sample_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sample.sample_id for sample in self.train_samples()))

    def dev_sample_ids(self) -> tuple[str, ...]:
        return tuple(sorted(sample.sample_id for sample in self.dev_samples()))

    def train_groups_list(self) -> tuple[PilotGroup, ...]:
        return tuple(group for group in self.groups if group.split == "train")

    def dev_groups_list(self) -> tuple[PilotGroup, ...]:
        return tuple(group for group in self.groups if group.split == "dev")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "c4b3-pilot-plan-v1",
            "record_type": self.record_type,
            "mechanism": self.mechanism,
            "fixture": self.fixture,
            "train_groups": self.train_groups,
            "dev_groups": self.dev_groups,
            "train_base_seed": self.train_base_seed,
            "dev_base_seed": self.dev_base_seed,
            "training_seed": self.training_seed,
            "planned_updates": self.planned_updates,
            "effective_batch": self.effective_batch,
            "train_group_count": len(self.train_groups_list()),
            "dev_group_count": len(self.dev_groups_list()),
            "train_sample_count": len(self.train_samples()),
            "dev_sample_count": len(self.dev_samples()),
            "groups": [group.metadata() for group in self.groups],
            "samples": [sample.metadata() for sample in self.samples],
            "split_sha256": self.split_sha256,
            "schedule_algorithm": SCHEDULE_ALGORITHM,
            "schedule": [dict(entry) for entry in self.schedule],
            "schedule_sha256": self.schedule_sha256,
            "plan_sha256": self.plan_sha256,
        }


def _group_generator(mechanism: str, split: str, count: int) -> Iterable[Any]:
    if mechanism in ("SYN-01", "SYN-02"):
        return synthetic.iter_groups(mechanism, split, limit=count)
    if mechanism == "SYN-03":
        return occlusion.iter_groups(split, limit=count)
    raise PilotDataError("mechanism", f"unsupported mechanism {mechanism!r}")


def _sample_row(sample: Any) -> dict[str, Any]:
    if hasattr(synthetic, "split_row_for_sample") and sample.mechanism in ("SYN-01", "SYN-02"):
        return synthetic.split_row_for_sample(sample)
    return occlusion.split_row_for_sample(sample)


def _build_mechanism_rows(
    mechanism: str,
    train_groups: int,
    dev_groups: int,
) -> tuple[list[PilotGroup], list[PilotSample], list[PilotGroup], list[PilotSample], list[dict[str, Any]]]:
    train_group_rows: list[PilotGroup] = []
    train_samples: list[PilotSample] = []
    dev_group_rows: list[PilotGroup] = []
    dev_samples: list[PilotSample] = []
    all_a4_rows: list[dict[str, Any]] = []
    for split, count, group_accumulator, sample_accumulator in (
        ("train", train_groups, train_group_rows, train_samples),
        ("dev", dev_groups, dev_group_rows, dev_samples),
    ):
        for group in _group_generator(mechanism, split, count):
            rows = [_sample_row(member) for member in group.members]
            all_a4_rows.extend(rows)
            member_weights = tuple(float(weight) for weight in group.member_weights)
            if len(member_weights) != len(group.members):
                raise PilotDataError("member_weights", f"group {group.group_id} weights do not match members")
            member_ids = tuple(member.sample_id for member in group.members)
            group_accumulator.append(
                PilotGroup(
                    group_id=group.group_id,
                    mechanism=mechanism,
                    split=split,
                    group_index=int(group.group_index),
                    pair_id=group.pair_id,
                    member_weights=member_weights,
                    sample_ids=member_ids,
                    generator_seed=int(group.generator_seed),
                )
            )
            for member, row in zip(group.members, rows):
                member_index = int(member.member_index)
                hashes = member.pixel_hashes()
                sample_accumulator.append(
                    PilotSample(
                        sample_id=member.sample_id,
                        group_id=member.group_id,
                        mechanism=mechanism,
                        split=split,
                        group_index=int(group.group_index),
                        member_index=member_index,
                        member_weight=float(member_weights[member_index]),
                        source_id=member.source_id,
                        origin=int(member.origin),
                        frame_ids=tuple(int(value) for value in member.frame_ids),
                        target_ids=tuple(int(value) for value in member.target_ids),
                        source_sha256=hashes.source_sha256,
                        target_sha256=hashes.target_sha256,
                        protected_tail_sha256=hashes.protected_tail_sha256,
                        pair_id=group.pair_id,
                        generator_seed=int(group.generator_seed),
                        generator_version=str(row.get("generator_version", "")),
                        a4_row=row,
                    )
                )
    return train_group_rows, train_samples, dev_group_rows, dev_samples, all_a4_rows


def _validate_rows(mechanism: str, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise PilotDataError("rows", "empty split rows")
    records.validate_split_manifest([dict(row) for row in rows])
    if mechanism in ("SYN-01", "SYN-02"):
        synthetic.validate_unique_content(rows)
        synthetic.validate_cross_split_trajectories(rows)
    elif mechanism == "SYN-03":
        occlusion.validate_unique_content(rows)
        occlusion.validate_occlusion_pairs(rows)
        occlusion.validate_cross_split_trajectories(rows)
    else:
        raise PilotDataError("mechanism", f"unsupported mechanism {mechanism!r}")


def _schedule_batches_for_epoch(
    train_sample_ids: Sequence[str],
    *,
    mechanism: str,
    training_seed: int,
    epoch: int,
    effective_batch: int,
) -> tuple[tuple[str, ...], ...]:
    base = list(sorted(train_sample_ids))
    rng = random.Random(_stable_seed("pilot-schedule", training_seed, mechanism, "epoch", epoch))
    rng.shuffle(base)
    return tuple(
        tuple(base[index:index + effective_batch])
        for index in range(0, len(base), effective_batch)
    )


class PilotSchedule:
    """Deterministic per-epoch sample schedule shared by paired windows."""

    def __init__(self, plan: PilotPlan) -> None:
        self.plan = plan
        self.train_sample_ids = plan.train_sample_ids()
        if not self.train_sample_ids:
            raise PilotDataError("train_samples", "plan has no train samples")
        self.batches_per_epoch = math.ceil(len(self.train_sample_ids) / plan.effective_batch)
        if self.batches_per_epoch < 1:
            raise PilotDataError("batches", "plan has no batches per epoch")
        self._epoch_cache: dict[int, tuple[tuple[str, ...], ...]] = {}

    def epoch_batches(self, epoch: int) -> tuple[tuple[str, ...], ...]:
        if epoch not in self._epoch_cache:
            self._epoch_cache[epoch] = _schedule_batches_for_epoch(
                self.train_sample_ids,
                mechanism=self.plan.mechanism,
                training_seed=self.plan.training_seed,
                epoch=epoch,
                effective_batch=self.plan.effective_batch,
            )
        return self._epoch_cache[epoch]

    def update_location(self, update_index: int) -> tuple[int, int]:
        if type(update_index) is not int or update_index < 1:
            raise PilotDataError("update_index", "must be a positive integer")
        epoch = (update_index - 1) // self.batches_per_epoch
        batch_in_epoch = (update_index - 1) % self.batches_per_epoch
        return epoch, batch_in_epoch

    def batch(self, update_index: int) -> dict[str, Any]:
        epoch, batch_in_epoch = self.update_location(update_index)
        batches = self.epoch_batches(epoch)
        if batch_in_epoch >= len(batches):
            raise PilotDataError("update_index", f"update {update_index} lies beyond its epoch")
        sample_ids = batches[batch_in_epoch]
        return {
            "update": update_index,
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "batch_id": f"{self.plan.mechanism}-e{epoch:04d}-b{batch_in_epoch:04d}",
            "sample_ids": tuple(sample_ids),
            "batch_size": len(sample_ids),
            "target_digest": self.target_digest(sample_ids),
        }

    def target_digest(self, sample_ids: Sequence[str]) -> str:
        samples = self.plan.sample_map()
        digest = hashlib.sha256()
        for sample_id in sample_ids:
            sample = samples.get(sample_id)
            if sample is None:
                raise PilotDataError("sample_id", f"unknown schedule sample {sample_id!r}")
            digest.update(sample_id.encode("utf-8"))
            digest.update(sample.target_sha256.encode("ascii"))
        return digest.hexdigest()

    def batch_digest(self, sample_ids: Sequence[str]) -> str:
        return _digest(
            {
                "mechanism": self.plan.mechanism,
                "sample_ids": list(sample_ids),
                "target_digest": self.target_digest(sample_ids),
            }
        )

    def consumed(self, updates_done: int) -> dict[str, Any]:
        if type(updates_done) is not int or updates_done < 0:
            raise PilotDataError("updates_done", "must be a non-negative integer")
        sample_order: list[str] = []
        batch_digests: list[str] = []
        batch_ids: list[str] = []
        for update_index in range(1, updates_done + 1):
            batch = self.batch(update_index)
            batch_ids.append(batch["batch_id"])
            batch_digests.append(batch["target_digest"])
            sample_order.extend(batch["sample_ids"])
        return {
            "updates_done": updates_done,
            "sample_order": sample_order,
            "batch_ids": batch_ids,
            "batch_target_digests": batch_digests,
        }

    def schedule_digest(self, updates: int) -> str:
        if type(updates) is not int or updates < 0:
            raise PilotDataError("updates", "must be a non-negative integer")
        entries = []
        for update_index in range(1, updates + 1):
            batch = self.batch(update_index)
            entries.append(
                {
                    "batch_id": batch["batch_id"],
                    "sample_ids": list(batch["sample_ids"]),
                    "target_digest": batch["target_digest"],
                }
            )
        return _digest({"algorithm": SCHEDULE_ALGORITHM, "entries": entries})

    def verify_consumed(self, payload: Mapping[str, Any]) -> None:
        updates = int(payload.get("updates_done", -1))
        expected = self.consumed(updates)
        for field in ("sample_order", "batch_ids", "batch_target_digests"):
            actual = payload.get(field)
            if list(actual) != list(expected[field]):
                raise PilotDataError("schedule", f"checkpoint {field} does not match reconstructed schedule")
        if payload.get("schedule_sha256") != self.plan.schedule_sha256:
            raise PilotDataError("schedule", "checkpoint schedule_sha256 does not match plan")


def _group_order_key(group: PilotGroup) -> str:
    return group.group_id


def _split_digest_value(
    mechanism: str,
    train_groups: int,
    dev_groups: int,
    train_base_seed: int,
    dev_base_seed: int,
    groups: Sequence[PilotGroup],
    samples: Sequence[PilotSample],
) -> str:
    return _digest(
        {
            "mechanism": mechanism,
            "train_groups": train_groups,
            "dev_groups": dev_groups,
            "train_base_seed": train_base_seed,
            "dev_base_seed": dev_base_seed,
            "groups": [group.metadata() for group in sorted(groups, key=lambda item: item.group_id)],
            "samples": [sample.metadata() for sample in sorted(samples, key=lambda item: item.sample_id)],
        }
    )


def build_plan(
    mechanism: str,
    *,
    fixture: bool = False,
    train_groups: int | None = None,
    dev_groups: int | None = None,
    training_seed: int = TRAINING_SEED,
    planned_updates: int = PLANNED_UPDATES,
    effective_batch: int = EFFECTIVE_BATCH,
) -> PilotPlan:
    if mechanism not in MECHANISMS:
        raise PilotDataError("mechanism", f"must be one of {MECHANISMS}")
    if fixture:
        train_groups = FIXTURE_TRAIN_GROUPS if train_groups is None else train_groups
        dev_groups = FIXTURE_DEV_GROUPS if dev_groups is None else dev_groups
    else:
        train_groups = TRAIN_GROUPS if train_groups is None else train_groups
        dev_groups = DEV_GROUPS if dev_groups is None else dev_groups
    if type(train_groups) is not int or train_groups < 1:
        raise PilotDataError("train_groups", "must be a positive integer")
    if type(dev_groups) is not int or dev_groups < 1:
        raise PilotDataError("dev_groups", "must be a positive integer")
    if train_groups > TRAIN_GROUPS:
        raise PilotDataError("train_groups", f"must be at most {TRAIN_GROUPS}")
    if dev_groups > DEV_GROUPS:
        raise PilotDataError("dev_groups", f"must be at most {DEV_GROUPS}")
    if type(training_seed) is not int:
        raise PilotDataError("training_seed", "must be an integer")
    if type(planned_updates) is not int or planned_updates < 1:
        raise PilotDataError("planned_updates", "must be a positive integer")
    if type(effective_batch) is not int or effective_batch < 1:
        raise PilotDataError("effective_batch", "must be a positive integer")

    train_group_rows, train_samples, dev_group_rows, dev_samples, rows = _build_mechanism_rows(
        mechanism,
        train_groups,
        dev_groups,
    )
    _validate_rows(mechanism, rows)
    groups = tuple(train_group_rows + dev_group_rows)
    samples = tuple(train_samples + dev_samples)
    split_sha = _split_digest_value(
        mechanism, train_groups, dev_groups, TRAIN_BASE_SEED, DEV_BASE_SEED, groups, samples
    )
    record_type = "pilot_fixture_plan" if fixture else "pilot_plan"
    plan = PilotPlan(
        mechanism=mechanism,
        fixture=fixture,
        train_groups=train_groups,
        dev_groups=dev_groups,
        train_base_seed=TRAIN_BASE_SEED,
        dev_base_seed=DEV_BASE_SEED,
        training_seed=training_seed,
        planned_updates=planned_updates,
        effective_batch=effective_batch,
        groups=groups,
        samples=samples,
        split_sha256=split_sha,
        schedule_sha256="",
        plan_sha256="",
        record_type=record_type,
    )
    schedule = PilotSchedule(plan)
    entries = tuple(schedule.batch(update) for update in range(1, planned_updates + 1))
    schedule_sha = schedule.schedule_digest(planned_updates)
    plan = replace(
        plan,
        schedule=entries,
        schedule_sha256=schedule_sha,
    )
    plan_sha = _digest(
        {
            **plan.as_dict(),
            "schedule_sha256": schedule_sha,
            "plan_sha256": "",
        }
    )
    return replace(plan, plan_sha256=plan_sha)


def plan_from_dict(payload: Mapping[str, Any]) -> PilotPlan:
    if payload.get("schema") != "c4b3-pilot-plan-v1":
        raise PilotDataError("schema", "unsupported pilot plan schema")
    groups = tuple(
        PilotGroup(
            group_id=item["group_id"],
            mechanism=item["mechanism"],
            split=item["split"],
            group_index=int(item["group_index"]),
            pair_id=item.get("pair_id"),
            member_weights=tuple(float(value) for value in item["member_weights"]),
            sample_ids=tuple(item["sample_ids"]),
            generator_seed=int(item["generator_seed"]),
        )
        for item in payload["groups"]
    )
    samples = tuple(
        PilotSample(
            sample_id=item["sample_id"],
            group_id=item["group_id"],
            mechanism=item["mechanism"],
            split=item["split"],
            group_index=int(item["group_index"]),
            member_index=int(item["member_index"]),
            member_weight=float(item["member_weight"]),
            source_id=item["source_id"],
            origin=int(item["origin"]),
            frame_ids=tuple(int(value) for value in item["frame_ids"]),
            target_ids=tuple(int(value) for value in item["target_ids"]),
            source_sha256=item["source_sha256"],
            target_sha256=item["target_sha256"],
            protected_tail_sha256=item["protected_tail_sha256"],
            pair_id=item.get("pair_id"),
            generator_seed=int(item["generator_seed"]),
            generator_version=item.get("generator_version", ""),
            a4_row=copy.deepcopy(item.get("a4_row", {})),
        )
        for item in payload["samples"]
    )
    return PilotPlan(
        mechanism=payload["mechanism"],
        fixture=bool(payload["fixture"]),
        train_groups=int(payload["train_groups"]),
        dev_groups=int(payload["dev_groups"]),
        train_base_seed=int(payload["train_base_seed"]),
        dev_base_seed=int(payload["dev_base_seed"]),
        training_seed=int(payload["training_seed"]),
        planned_updates=int(payload["planned_updates"]),
        effective_batch=int(payload["effective_batch"]),
        groups=groups,
        samples=samples,
        split_sha256=payload["split_sha256"],
        schedule_sha256=payload["schedule_sha256"],
        plan_sha256=payload["plan_sha256"],
        record_type=payload["record_type"],
        schedule=tuple(dict(entry) for entry in payload.get("schedule", [])),
    )


def verify_plan(plan: PilotPlan) -> None:
    derived_split = _split_digest_value(
        plan.mechanism,
        plan.train_groups,
        plan.dev_groups,
        plan.train_base_seed,
        plan.dev_base_seed,
        plan.groups,
        plan.samples,
    )
    if derived_split != plan.split_sha256:
        raise PilotDataError("split_sha256", "plan split digest does not match stored groups/samples")
    schedule = PilotSchedule(plan)
    expected_schedule = tuple(
        schedule.batch(update) for update in range(1, plan.planned_updates + 1)
    )
    if _canonical_json([dict(entry) for entry in plan.schedule]) != _canonical_json(
        [dict(entry) for entry in expected_schedule]
    ):
        raise PilotDataError("schedule", "plan schedule entries do not match reconstructed schedule")
    if schedule.schedule_digest(plan.planned_updates) != plan.schedule_sha256:
        raise PilotDataError("schedule_sha256", "plan schedule digest does not match schedule algorithm")
    expected_plan = _digest(
        {
            **plan.as_dict(),
            "schedule_sha256": plan.schedule_sha256,
            "plan_sha256": "",
        }
    )
    if expected_plan != plan.plan_sha256:
        raise PilotDataError("plan_sha256", "plan digest does not match plan contents")
    if plan.train_groups > TRAIN_GROUPS or plan.dev_groups > DEV_GROUPS:
        raise PilotDataError("plan_sizes", "plan exceeds protocol group limits")


def write_plan(plan: PilotPlan, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = plan.as_dict()
    if destination.exists():
        raise PilotDataError("plan_path", f"refusing to overwrite {destination}")
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return destination


def load_plan(path: str | Path) -> PilotPlan:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    plan = plan_from_dict(payload)
    verify_plan(plan)
    return plan


class PilotDataset:
    """Lazy CPU generator with a bounded per-group cache."""

    def __init__(self, plan: PilotPlan, *, cache_size: int = 32) -> None:
        self.plan = plan
        self.samples = plan.sample_map()
        self.groups = {group.group_id: group for group in plan.groups}
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self.cache_size = max(1, int(cache_size))
        self.loaded_groups = 0
        self.loaded_samples = 0

    def _generate_group(self, group: PilotGroup) -> Any:
        if group.mechanism in ("SYN-01", "SYN-02"):
            generated = synthetic.generate_group(group.mechanism, group.split, group.group_index)
        elif group.mechanism == "SYN-03":
            generated = occlusion.generate_group(group.split, group.group_index)
        else:
            raise PilotDataError("mechanism", f"unsupported mechanism {group.mechanism!r}")
        if generated.group_id != group.group_id:
            raise PilotDataError("group_id", f"generated group {generated.group_id!r} does not match plan")
        if len(generated.members) != len(group.sample_ids):
            raise PilotDataError("members", "generated member count does not match plan")
        for member, sample_id in zip(generated.members, group.sample_ids):
            if member.sample_id != sample_id:
                raise PilotDataError("sample_id", "generated member order does not match plan")
            expected = self.samples[sample_id]
            hashes = member.pixel_hashes()
            if hashes.source_sha256 != expected.source_sha256:
                raise PilotDataError("source_sha256", f"source pixels changed for {sample_id}")
            if hashes.target_sha256 != expected.target_sha256:
                raise PilotDataError("target_sha256", f"target pixels changed for {sample_id}")
            if int(member.origin) != expected.origin or tuple(member.target_ids) != expected.target_ids:
                raise PilotDataError("target_ids", f"origin/target window changed for {sample_id}")
        return generated

    def group(self, group_id: str) -> Any:
        if group_id in self._cache:
            group = self._cache.pop(group_id)
            self._cache[group_id] = group
            return group
        if group_id not in self.groups:
            raise PilotDataError("group_id", f"unknown group {group_id!r}")
        group = self._generate_group(self.groups[group_id])
        self.loaded_groups += 1
        self._cache[group_id] = group
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return group

    def sample_frames(self, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
        sample = self.samples.get(sample_id)
        if sample is None:
            raise PilotDataError("sample_id", f"unknown sample {sample_id!r}")
        group = self.group(sample.group_id)
        member = group.members[sample.member_index]
        frames = np.frombuffer(member.frames, dtype=np.float32).reshape(20, 1, 64, 64).copy()
        if not np.isfinite(frames).all() or frames.min() < 0.0 or frames.max() > 1.0:
            raise PilotDataError("pixels", f"{sample_id} has invalid float32 pixels")
        return frames, frames[10:20]

    def batch(
        self,
        sample_ids: Sequence[str],
        context_length: int,
        *,
        split: str | None = None,
    ) -> dict[str, Any]:
        if not sample_ids:
            raise PilotDataError("batch", "empty batch")
        if context_length not in CONTEXT_LENGTHS:
            raise PilotDataError("context_length", "must be 2 or 10")
        xs = []
        ys = []
        histories = []
        for sample_id in sample_ids:
            sample = self.samples.get(sample_id)
            if sample is None:
                raise PilotDataError("sample_id", f"unknown sample {sample_id!r}")
            if split is not None and sample.split != split:
                raise PilotDataError("split", f"{sample_id} is {sample.split}, expected {split}")
            frames, target = self.sample_frames(sample_id)
            history = frames[8:10] if context_length == 2 else frames[:10]
            xs.append(history)
            ys.append(target)
            histories.append(list(history.shape))
        if torch is None:
            raise PilotDataError("dependency", "PyTorch is required for pilot batches")
        x = torch.from_numpy(np.stack(xs).astype(np.float32, copy=False))
        y = torch.from_numpy(np.stack(ys).astype(np.float32, copy=False))
        digest = hashlib.sha256()
        for sample_id in sample_ids:
            sample = self.samples[sample_id]
            digest.update(sample_id.encode("utf-8"))
            digest.update(sample.target_sha256.encode("ascii"))
        return {
            "x": x,
            "y": y,
            "sample_ids": tuple(sample_ids),
            "target_digest": digest.hexdigest(),
            "context_length": context_length,
            "histories": histories,
        }


def split_batch_for_device(
    batch: Mapping[str, Any],
    physical_batch: int,
) -> list[dict[str, Any]]:
    if type(physical_batch) is not int or physical_batch < 1:
        raise PilotDataError("physical_batch", "must be a positive integer")
    x = batch["x"]
    y = batch["y"]
    ids = tuple(batch["sample_ids"])
    if len(ids) != int(x.shape[0]):
        raise PilotDataError("batch", "sample ids and tensors differ")
    chunks = []
    for start in range(0, len(ids), physical_batch):
        stop = min(start + physical_batch, len(ids))
        chunks.append(
            {
                "x": x[start:stop],
                "y": y[start:stop],
                "sample_ids": ids[start:stop],
                "target_digest": hashlib.sha256(
                    "".join(
                        f"{sample_id}:{batch['target_digest']}" for sample_id in ids[start:stop]
                    ).encode("utf-8")
                ).hexdigest(),
            }
        )
    return chunks


def environment_info() -> dict[str, Any]:
    import platform
    import sys

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": None,
        "cuda_build": None,
        "cuda_available": None,
        "device_count": None,
        "numpy": np.__version__,
    }
    if torch is not None:
        info["torch"] = torch.__version__
        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    return info


__all__ = [
    "CONTEXT_LENGTHS",
    "DEV_BASE_SEED",
    "DEV_GROUPS",
    "EFFECTIVE_BATCH",
    "FIXTURE_DEV_GROUPS",
    "FIXTURE_TRAIN_GROUPS",
    "HORIZON",
    "INITIAL_MECHANISMS",
    "MECHANISMS",
    "PLANNED_UPDATES",
    "SCHEDULE_ALGORITHM",
    "TRAIN_BASE_SEED",
    "TRAIN_GROUPS",
    "TRAINING_SEED",
    "PilotDataError",
    "PilotDataset",
    "PilotGroup",
    "PilotPlan",
    "PilotSample",
    "PilotSchedule",
    "build_plan",
    "environment_info",
    "load_plan",
    "plan_from_dict",
    "split_batch_for_device",
    "verify_plan",
    "write_plan",
]
