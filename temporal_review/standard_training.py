"""Training and selection entry point for the audited SimVPv2-gSTA replication.

This module only opens the frozen public-v2 train/select bundle. It has no path
for the independent evaluation or test split. The implementation deliberately
keeps the run manifest, order digest, selection errors and checkpoints together
so an outside reviewer can verify the exact fitted object used for each score.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

from .public_batch import split_windows
from .public_loader import batches, block, file_hash, pixel_hash
from .public_models import digest, need, state_hash
from .public_schedule import training_order, validate_order
from .simvp_v2_gsta import SimVPConfig, SimVPV2GSTA, architecture_manifest


FAMILY = "simvp_v2_gsta_adapter_v1"
CAPACITY_FAMILY = "simvp_v2_gsta_capacity_match_v1"
INTERVAL = 150
BATCH_SIZE = 8


@dataclass(frozen=True)
class StandardSpec:
    family: str
    window: int
    seed: int
    dataset: str
    manifest_sha256: str
    config_sha256: str
    hid_t_override: int | None = None

    def __post_init__(self) -> None:
        need(self.family in (FAMILY, CAPACITY_FAMILY), "family")
        need(type(self.window) is int and self.window in (2, 10), "window")
        need(type(self.seed) is int and self.seed in (2024, 2025, 2026), "seed")
        need(self.dataset in ("KTH", "MovingMNIST", "UCF101"), "dataset")
        for value in (self.manifest_sha256, self.config_sha256):
            need(isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "fingerprint")
        need(self.hid_t_override is None or (type(self.hid_t_override) is int and self.hid_t_override > 0), "hid_t_override")


class StandardPredictor(nn.Module):
    """Adapter exposing the same logits/prediction contract as public models."""

    def __init__(self, spec: StandardSpec) -> None:
        super().__init__()
        self.spec = spec
        self.net = SimVPV2GSTA(SimVPConfig(spec.dataset, spec.window, hid_t_override=spec.hid_t_override))

    def forward_with_logits(self, history: torch.Tensor):
        logits = self.net(history)
        prediction = torch.sigmoid(logits)
        need(logits.shape == prediction.shape == (len(history), 10, 1, 64, 64), "prediction shape")
        need(logits.dtype == prediction.dtype == torch.float32, "prediction dtype")
        need(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(prediction).all()), "nonfinite prediction")
        return logits, prediction

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.forward_with_logits(history)[1]

    def capacity(self) -> dict[str, int]:
        return {"total": sum(p.numel() for p in self.parameters())}


def _json_hash(value: object) -> str:
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _aggregate(mse: np.ndarray, units: list[str]) -> float:
    need(mse.ndim == 2 and mse.shape[1] == 10 and len(units) == len(mse) > 0, "selection shape")
    need(bool(np.isfinite(mse).all()) and float(mse.min()) >= 0.0, "selection values")
    scores: dict[str, list[float]] = defaultdict(list)
    for unit, row in zip(units, mse, strict=True):
        scores[unit].append(math.fsum(float(v) for v in row) / 10.0)
    return math.fsum(math.fsum(values) / len(values) for values in scores.values()) / len(scores)


def _objective(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    need(logits.shape == target.shape and target.shape[1:] == (10, 1, 64, 64), "target shape")
    need(logits.dtype == target.dtype == torch.float32, "target dtype")
    need(bool(torch.isfinite(logits).all()) and bool(torch.isfinite(target).all()), "target finite")
    need(bool(((target >= 0.0) & (target <= 1.0)).all()), "target range")
    return nn.functional.binary_cross_entropy_with_logits(logits, target)


def _optim(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, foreach=False)


def _check_optim(model: nn.Module, opt: torch.optim.AdamW, step: int) -> None:
    need(type(opt) is torch.optim.AdamW and len(opt.param_groups) == 1, "optimizer")
    need([id(p) for p in opt.param_groups[0]["params"]] == [id(p) for p in model.parameters()], "optimizer binding")
    need(type(step) is int and step >= 0, "optimizer step")
    need(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "nonfinite weights")
    need(len(opt.state) == (len(list(model.parameters())) if step else 0), "optimizer state count")
    if step:
        for parameter in model.parameters():
            state = opt.state.get(parameter, {})
            need(set(state) == {"step", "exp_avg", "exp_avg_sq"}, "optimizer state")
            need(int(state["step"].item()) == step, "optimizer step state")
            for key in ("exp_avg", "exp_avg_sq"):
                need(state[key].shape == parameter.shape and bool(torch.isfinite(state[key]).all()), "optimizer moment")


def _rng(device: torch.device):
    return torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _score(model: StandardPredictor, selection, device: torch.device) -> tuple[np.ndarray, float]:
    rows, pixels = selection
    was_training = model.training
    model.eval()
    pieces: list[np.ndarray] = []
    visited: list[str] = []
    try:
        for part, data in batches(rows, pixels, BATCH_SIZE):
            names = [row["sample_id"] for row in part]
            _, x10, x2, target = split_windows(torch.from_numpy(data), names)
            history = x2 if model.spec.window == 2 else x10
            prediction = model(history.to(device))
            errors = (prediction.double() - target.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
            pieces.append(errors.cpu().numpy())
            visited.extend(names)
    finally:
        model.train(was_training)
    need(visited == [row["sample_id"] for row in rows], "selection order")
    array = np.concatenate(pieces, axis=0)
    return array, _aggregate(array, [row["unit"] for row in rows])


def train_case(spec: StandardSpec, train, selection, order: list[int], folder: Path, device: torch.device,
               *, interval: int = INTERVAL, config_path: Path | None = None,
               checkpoint_mode: str = "full") -> dict:
    need(checkpoint_mode in ("full", "compact"), "checkpoint mode")
    need(len(order) > 0 and len(order) % BATCH_SIZE == 0, "order length")
    need(len(order) // BATCH_SIZE % interval == 0 or len(order) // BATCH_SIZE == 1, "checkpoint interval")
    need(all(0 <= index < len(train[0]) for index in order), "order bounds")
    need({row["sample_id"] for row in train[0]}.isdisjoint({row["sample_id"] for row in selection[0]}), "split overlap")
    if folder.exists():
        raise ValueError("output exists")
    folder.mkdir(parents=True)
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    model = StandardPredictor(spec).to(device).train()
    optimizer = _optim(model)
    need(all(
        parameter.device.type == device.type
        and (device.index is None or parameter.device.index == device.index)
        for parameter in model.parameters()
    ), "model placement")
    _check_optim(model, optimizer, 0)
    binding = {
        "spec": asdict(spec),
        "architecture": architecture_manifest(SimVPConfig(spec.dataset, spec.window)),
        "batch_size": BATCH_SIZE,
        "interval": interval,
        "updates": len(order) // BATCH_SIZE,
        "train_order_sha256": _json_hash(order),
        "train_rows_sha256": _json_hash([row["sample_id"] for row in train[0]]),
        "select_rows_sha256": _json_hash([row["sample_id"] for row in selection[0]]),
        "config_path": str(config_path) if config_path else None,
    }
    _write_json(folder / "binding.json", binding)
    start = time.perf_counter()
    ready: list[dict] = []
    with (folder / "train.csv").open("x", encoding="ascii", newline="\n") as trace, (folder / "ready.jsonl").open("x", encoding="ascii", newline="\n") as journal:
        trace.write("step,batch_ids,loss,grad_norm,update_s,clock_s\n")
        updates = len(order) // BATCH_SIZE
        for step in range(updates + 1):
            if step:
                t0 = time.perf_counter()
                part_indices = order[BATCH_SIZE * (step - 1): BATCH_SIZE * step]
                part_rows = [train[0][index] for index in part_indices]
                data = np.array(train[1][part_indices], dtype=np.float32, order="C", copy=True)
                for index, row, sample in zip(part_indices, part_rows, data, strict=True):
                    need(index == row["position"], "batch position")
                    need(pixel_hash(sample) == row["source_sha256"], "batch pixels")
                    need(pixel_hash(sample[8:10]) == row["protected_tail_sha256"], "batch protected tail")
                    need(pixel_hash(sample[10:]) == row["target_sha256"], "batch target")
                names = [row["sample_id"] for row in part_rows]
                _, x10, x2, target = split_windows(torch.from_numpy(data), names)
                history = x2 if spec.window == 2 else x10
                optimizer.zero_grad(set_to_none=True)
                logits, _ = model.forward_with_logits(history.to(device))
                loss = _objective(logits, target.to(device))
                need(bool(torch.isfinite(loss).item()), "training loss")
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True, foreach=False)
                need(bool(torch.isfinite(grad).item()), "gradient")
                optimizer.step()
                _sync(device)
                now = time.perf_counter()
                trace.write(f"{step},{_json_hash(names)},{float(loss.detach())},{float(grad)},{now-t0},{now-start}\n")
                trace.flush()
            if step % interval and step != updates:
                continue
            _check_optim(model, optimizer, step)
            before = _rng(device)
            model_sha = state_hash(model)
            _sync(device)
            score_start = time.perf_counter()
            errors, mse = _score(model, selection, device)
            _sync(device)
            after = _rng(device)
            need(torch.equal(before[0], after[0]) and ((before[1] is None and after[1] is None) or torch.equal(before[1], after[1])), "selection RNG")
            need(model.training and state_hash(model) == model_sha, "selection mutation")
            error_path = folder / f"{step:04d}.npy"
            with error_path.open("xb") as stream:
                np.save(stream, errors, allow_pickle=False)
            checkpoint_path = folder / f"{step:04d}.pt"
            payload = {"binding": binding, "step": step, "model_sha256": model_sha,
                       "model": model.state_dict()}
            if checkpoint_mode == "full":
                payload.update({"optimizer": optimizer.state_dict(), "cpu_rng": after[0],
                                "cuda_rng": after[1], "python_rng": random.getstate()})
            with checkpoint_path.open("xb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            record = {"step": step, "mse": mse, "select_s": time.perf_counter() - score_start,
                      "checkpoint_mode": checkpoint_mode,
                      "model_sha256": model_sha, "checkpoint_sha256": digest(checkpoint_path),
                      "errors_sha256": digest(error_path), "ready_s": time.perf_counter() - start}
            journal.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            journal.flush()
            ready.append(record)
    return {"binding": binding, "ready": ready, "model_parameters": model.capacity()["total"],
            "checkpoint_mode": checkpoint_mode, "final_step": len(order) // BATCH_SIZE,
            "elapsed_s": time.perf_counter() - start}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--family", choices=(FAMILY, CAPACITY_FAMILY), default=FAMILY)
    parser.add_argument("--dataset", choices=("KTH", "MovingMNIST"), required=True)
    parser.add_argument("--window", type=int, choices=(2, 10), required=True)
    parser.add_argument("--seed", type=int, choices=(2024, 2025, 2026), required=True)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--interval", type=int, default=INTERVAL)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint-mode", choices=("full", "compact"), default="full")
    parser.add_argument("--hid-t-override", type=int, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "standard_replication_v1.json")
    args = parser.parse_args(argv)
    if args.updates <= 0 or args.updates * BATCH_SIZE > 24000 or (args.updates != 1 and args.updates % args.interval != 0):
        parser.error("updates must be a positive multiple of interval and at most 3000")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    need(config["protocol_id"] in ("G5-standard-replication-v1", "G5-capacity-match-v1") and config["family"] == args.family, "config")
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    train = block(args.data_root, args.dataset, "train")
    selection = block(args.data_root, args.dataset, "select")
    meta = json.loads((args.data_root / "manifest.json").read_bytes())
    spec = StandardSpec(args.family, args.window, args.seed, args.dataset, meta["role_manifest"], config_sha256,
                        args.hid_t_override)
    order = training_order(args.dataset, args.seed)[:args.updates * BATCH_SIZE]
    validate_order(args.dataset, args.seed, order + training_order(args.dataset, args.seed)[args.updates * BATCH_SIZE:])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda unavailable")
    result = train_case(spec, train, selection, order, args.output, device, interval=args.interval,
                        config_path=args.config, checkpoint_mode=args.checkpoint_mode)
    manifest = {"schema": "standard_simvp_v2_gsta_run_v1", "status": "ok", "dataset": args.dataset,
                "window": args.window, "seed": args.seed, "updates": args.updates, "device": args.device,
                "config_sha256": config_sha256, "data_bundle_sha256": file_hash(args.data_root / "manifest.json"),
                "split_manifest_sha256": meta["role_manifest"],
                "model": architecture_manifest(SimVPConfig(args.dataset, args.window,
                                                            hid_t_override=args.hid_t_override)),
                "result": result, "files": {path.name: file_hash(path) for path in args.output.iterdir() if path.is_file()}}
    _write_json(args.output / "run.json", manifest)
    print(json.dumps({"status": "ok", "dataset": args.dataset, "window": args.window, "seed": args.seed,
                      "updates": args.updates, "parameters": result["model_parameters"], "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
