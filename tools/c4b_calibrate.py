#!/usr/bin/env python3
"""C4b-1 v2 calibration planner and explicit CPU smoke runner.

Modes:
  dry-run       plan four paired conditions only; never trains
  cpu-smoke     exactly one optimizer update per condition, explicit CPU
  gpu-calibrate future single-card calibration; requires an actual CUDA device

The execution entry performs full plan/source preflight and checks model and
optimizer state after every optimizer step. There is no automatic CPU fallback.
The default mode is dry-run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from temporal_review import c4b_calibration as cal


def _environment() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "scope": "C4b-1 v2 offline calibration planning/CPU regression; not a 50-step calibration",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C4b-1 single-GPU calibration preparation")
    parser.add_argument("--mode", choices=cal.MODES, default="dry-run")
    parser.add_argument("--device", choices=cal.DEVICES, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=cal.SEED)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--effective-batch", type=int, default=cal.EFFECTIVE_BATCH)
    parser.add_argument("--physical-batch", type=int, default=None)
    parser.add_argument("--train-group-limit", type=int, default=8)
    parser.add_argument(
        "--warmup-forward-passes",
        type=int,
        default=0,
        help=(
            "warmup passes; one pass processes one effective batch of 8 samples "
            "in physical-batch chunks, with no optimizer update"
        ),
    )
    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    max_updates = args.max_updates
    if max_updates is None:
        max_updates = 1 if args.mode == "cpu-smoke" else cal.MAX_CALIBRATION_UPDATES
    physical_batch = args.physical_batch
    if physical_batch is None:
        physical_batch = 3 if args.mode == "cpu-smoke" else cal.EFFECTIVE_BATCH
    if args.mode == "cpu-smoke" and args.max_updates is None:
        max_updates = 1
    try:
        plan, samples = cal.build_plan(
            mode=args.mode,
            device=args.device,
            seed=args.seed,
            max_updates=max_updates,
            effective_batch=args.effective_batch,
            physical_batch=physical_batch,
            train_group_limit=args.train_group_limit,
            output_root=args.output,
            warmup_forward_passes=args.warmup_forward_passes,
        )
        if args.mode == "dry-run":
            payload = cal.write_plan(plan, args.output)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "mode": "dry-run",
                        "output": str(Path(args.output)),
                        "conditions": [condition.name for condition in plan.conditions],
                        "max_updates": plan.max_updates,
                        "physical_batch": plan.physical_batch,
                        "effective_batch": plan.effective_batch,
                        "initialization_digest": plan.initialization_digest,
                        "training_performed": False,
                    },
                    ensure_ascii=False,
                )
            )
            return 0
        device = cal.DeviceRuntime(args.device)
        summary = cal.run_calibration(
            plan,
            samples,
            device=device,
            output_root=args.output,
            measure_validation=not args.no_validation,
            measure_save=not args.no_save,
        )
        environment = _environment()
        (Path(args.output) / "calibration_environment.json").write_text(
            json.dumps(environment, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        exit_code = 0 if not summary.get("failed") else 3
        print(
            json.dumps(
                {
                    "ok": not summary.get("failed", False),
                    "mode": args.mode,
                    "output": str(Path(args.output)),
                    "conditions": [
                        {
                            "name": row["name"],
                            "updates_done": row["updates_done"],
                            "final_digest": row["final_digest"],
                            "simulated_device": row["simulated_device"],
                        }
                        for row in summary.get("completed_conditions", [])
                    ],
                    "failed": bool(summary.get("failed", False)),
                    "exit_code": exit_code,
                },
                ensure_ascii=False,
            )
        )
        return exit_code
    except Exception as error:  # noqa: BLE001 - CLI failure must be explicit
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
