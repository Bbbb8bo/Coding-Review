"""Command line entry point for the C4b-3 pilot trainer.

Default mode is dry-run. ``cpu-smoke`` uses a separate fixture plan and CPU;
``gpu-smoke`` is the explicit CUDA fixture and fails if CUDA is unavailable;
``pilot-train`` requires an explicit CUDA device and never falls back to CPU.
``--train-loss`` defaults to the legacy mse (v1.0); explicit bce_logits selects
the v1.1 training objective.  The data plan does not depend on this choice.
No command here accesses pilot_check or formal-test data.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from temporal_review import pilot_data
from temporal_review import pilot_loss
from temporal_review import pilot_training


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(path)


def _select_mechanisms(value: str, mode: str) -> list[str]:
    if value == "all":
        if mode != "dry-run":
            raise ValueError("--mechanism all is only allowed for dry-run")
        return list(pilot_data.MECHANISMS)
    if value not in pilot_data.MECHANISMS:
        raise ValueError(f"unsupported mechanism {value!r}")
    return [value]


def _dry_run(mechanisms: list[str], output: Path, physical_batch: int, train_loss: str) -> dict:
    if output.exists():
        raise ValueError(f"refusing to overwrite {output}")
    if physical_batch < 1 or physical_batch > 8:
        raise ValueError("--physical-batch must be in 1..8")
    protocol_version = pilot_loss.protocol_version(train_loss)
    output.mkdir(parents=True)
    summaries = []
    plan_dir = output / "plans"
    plan_dir.mkdir()
    for mechanism in mechanisms:
        plan = pilot_data.build_plan(
            mechanism,
            fixture=False,
            planned_updates=pilot_data.PLANNED_UPDATES,
            effective_batch=pilot_data.EFFECTIVE_BATCH,
        )
        pilot_data.write_plan(plan, plan_dir / f"{mechanism}.json")
        summaries.append(
            {
                "mechanism": mechanism,
                "fixture": plan.fixture,
                "train_groups": plan.train_groups,
                "dev_groups": plan.dev_groups,
                "train_group_count": len(plan.train_groups_list()),
                "dev_group_count": len(plan.dev_groups_list()),
                "train_sample_count": len(plan.train_samples()),
                "dev_sample_count": len(plan.dev_samples()),
                "train_base_seed": plan.train_base_seed,
                "dev_base_seed": plan.dev_base_seed,
                "training_seed": plan.training_seed,
                "effective_batch": plan.effective_batch,
                "planned_updates": plan.planned_updates,
                "plan_sha256": plan.plan_sha256,
                "split_sha256": plan.split_sha256,
                "schedule_sha256": plan.schedule_sha256,
                "relative_plan_path": f"plans/{mechanism}.json",
                "sample_order_retained_in_plan": "full planned batch/sample order and per-batch target digests",
            }
        )
    summary = {
        "schema": "c4b3-pilot-dry-run-v1",
        "mode": "dry-run",
        "record_type": "pilot_plan",
        "requested_train_loss": train_loss,
        "requested_protocol_version": protocol_version,
        "training_performed": False,
        "weights_created": False,
        "accesses_pilot_check": False,
        "mechanisms": summaries,
        "environment": pilot_data.environment_info(),
        "physical_batch_requested_for_training": physical_batch,
        "real_config": {
            "train_loss": train_loss,
            "protocol_version": protocol_version,
            "train_groups_per_mechanism": pilot_data.TRAIN_GROUPS,
            "dev_groups_per_mechanism": pilot_data.DEV_GROUPS,
            "train_base_seed": pilot_data.TRAIN_BASE_SEED,
            "dev_base_seed": pilot_data.DEV_BASE_SEED,
            "training_seed": pilot_data.TRAINING_SEED,
            "effective_batch": pilot_data.EFFECTIVE_BATCH,
            "initial_updates_per_window": pilot_data.PLANNED_UPDATES,
        },
    }
    _atomic_json(output / "plan_summary.json", summary)
    return summary


def _run(args: argparse.Namespace) -> dict:
    mode = args.mode
    if mode == "dry-run":
        mechanisms = _select_mechanisms(args.mechanism, mode)
        if args.resume_dir or args.extend:
            raise ValueError("--resume-dir/--extend are not valid for dry-run")
        return _dry_run(mechanisms, Path(args.output), args.physical_batch, args.train_loss)
    if mode == "cpu-smoke":
        if args.mechanism != "SYN-01":
            raise ValueError("cpu-smoke is restricted to SYN-01 two-window one-update smoke")
        if args.device != "cpu":
            raise ValueError("cpu-smoke requires --device cpu")
        if args.resume_dir or args.extend:
            raise ValueError("cpu-smoke cannot be used as a real resume source")
        if args.physical_batch != 3:
            raise ValueError("cpu-smoke uses physical batch 3")
        plan = pilot_data.build_plan(
            "SYN-01",
            fixture=True,
            planned_updates=1,
            effective_batch=pilot_data.EFFECTIVE_BATCH,
        )
        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=args.physical_batch,
            target_updates=1,
            device="cpu",
            destination=1,
            smoke_kind="cpu",
            train_loss=args.train_loss,
        )
        return pilot_training.run_pilot(plan, config, args.output)
    if mode == "gpu-smoke":
        if args.mechanism != "SYN-01":
            raise ValueError("gpu-smoke is restricted to SYN-01 two-window one-update fixture")
        if args.device != "cuda":
            raise ValueError("gpu-smoke requires --device cuda")
        if args.resume_dir or args.extend:
            raise ValueError("gpu-smoke cannot be used as a real resume source")
        if args.physical_batch != 8:
            raise ValueError("gpu-smoke uses physical batch 8")
        if not torch.cuda.is_available():
            raise ValueError("gpu-smoke requires an available CUDA device")
        plan = pilot_data.build_plan(
            "SYN-01",
            fixture=True,
            planned_updates=1,
            effective_batch=pilot_data.EFFECTIVE_BATCH,
        )
        config = pilot_training.PilotTrainingConfig(
            mechanism="SYN-01",
            fixture=True,
            physical_batch=args.physical_batch,
            target_updates=1,
            device="cuda",
            destination=1,
            smoke_kind="gpu",
            train_loss=args.train_loss,
        )
        return pilot_training.run_pilot(plan, config, args.output)
    if mode == "pilot-train":
        if args.device != "cuda":
            raise ValueError("pilot-train requires explicit --device cuda; CPU fallback is forbidden")
        if not args.mechanism or args.mechanism == "all":
            raise ValueError("pilot-train requires one explicit mechanism")
        if args.mechanism not in pilot_data.MECHANISMS:
            raise ValueError(f"unsupported mechanism {args.mechanism!r}")
        if args.extend and not args.resume_dir:
            raise ValueError("--extend requires --resume-dir")
        if args.resume_dir and not args.extend:
            raise ValueError("--resume-dir requires --extend (mid-run resume is a trainer-level API)")
        if args.resume_dir:
            source = Path(args.resume_dir)
            plan = pilot_data.load_plan(source / "plan.json")
            if plan.mechanism != args.mechanism:
                raise ValueError("source plan mechanism does not match --mechanism")
        else:
            plan = pilot_data.build_plan(
                args.mechanism,
                fixture=False,
                planned_updates=pilot_data.PLANNED_UPDATES,
                effective_batch=pilot_data.EFFECTIVE_BATCH,
            )
        config = pilot_training.PilotTrainingConfig(
            mechanism=args.mechanism,
            fixture=False,
            physical_batch=args.physical_batch,
            target_updates=3000 if args.resume_dir else 1500,
            device="cuda",
            destination=3000 if args.resume_dir else 1500,
            smoke_kind="pilot",
            train_loss=args.train_loss,
        )
        return pilot_training.run_pilot(
            plan,
            config,
            args.output,
            source_run=args.resume_dir,
        )
    raise ValueError(f"unsupported mode {mode!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "C4b-3 paired pilot trainer. Default is dry-run. Real training requires "
            "--mode pilot-train --device cuda and one explicit mechanism."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "cpu-smoke", "gpu-smoke", "pilot-train"),
        default="dry-run",
        help="default dry-run plans only; cpu-smoke/gpu-smoke are separate synthetic fixtures",
    )
    parser.add_argument(
        "--mechanism",
        choices=(*pilot_data.MECHANISMS, "all"),
        default="all",
        help="one mechanism for training; all only for dry-run; SYN-02 must be explicit for training",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--physical-batch", type=int, default=8)
    parser.add_argument(
        "--train-loss",
        choices=pilot_loss.TRAIN_LOSSES,
        default="mse",
        help="training objective: mse (v1.0) or bce_logits (v1.1); dry-run plans are loss-independent",
    )
    parser.add_argument("--resume-dir", default=None)
    parser.add_argument("--extend", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode in ("cpu-smoke", "gpu-smoke") and args.mechanism == "all":
        args.mechanism = "SYN-01"
    if args.mode == "cpu-smoke" and args.device is None:
        args.device = "cpu"
    if args.mode == "dry-run" and args.device is not None:
        raise SystemExit("dry-run is planning only and does not accept --device")
    if args.mode == "pilot-train" and args.device is None:
        raise SystemExit("pilot-train requires --device cuda")
    if args.mode == "gpu-smoke" and args.device is None:
        raise SystemExit("gpu-smoke requires --device cuda")
    try:
        result = _run(args)
    except Exception as error:
        print(json.dumps({"ok": False, "mode": args.mode, "error_type": type(error).__name__, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1
    if args.mode == "dry-run":
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "dry-run",
                    "output": str(Path(args.output)),
                    "mechanisms": [item["mechanism"] for item in result["mechanisms"]],
                    "training_performed": False,
                    "train_loss": args.train_loss,
                    "protocol_version": pilot_loss.protocol_version(args.train_loss),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": args.mode,
                    "output": str(Path(args.output)),
                    "status": result.get("status"),
                    "mechanism": result.get("mechanism"),
                    "target_updates": result.get("target_updates"),
                    "train_loss": result.get("train_loss"),
                    "protocol_version": result.get("protocol_version"),
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
