"""Paired-window training and clean, unit-weighted selection for grayscale forecasts."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
import random
import time
import numpy as np
import torch

from .public_batch import split_windows
from .public_models import Predictor, check_optim, digest, need, objective, optimizer_for, state_hash
from .public_loader import batches, pixel_hash


def id_hash(values):
    raw = json.dumps(values, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, separators=(",", ":"))


def aggregate(mse, units):
    """Mean of horizons per clip, then clips within unit, then equal units."""
    need(mse.shape == (len(units), 10) and len(units) > 0, "selection shape")
    need(np.isfinite(mse).all() and mse.min() >= 0 and mse.max() <= 1, "selection MSE")
    scores = defaultdict(list)
    for unit, row in zip(units, mse, strict=True):
        scores[unit].append(math.fsum(row) / 10)
    return math.fsum(math.fsum(v) / len(v) for v in scores.values()) / len(scores)


def train_batch(block, indices):
    rows, pixels = block
    group = [rows[i] for i in indices]
    data = np.array(pixels[indices], dtype=np.float32, order="C", copy=True)
    for idx, r, x in zip(indices, group, data, strict=True):
        need(idx == r["position"] and r["role"] == "train", "batch position")
        need(pixel_hash(x) == r["source_sha256"] and pixel_hash(x[8:10]) == r["protected_tail_sha256"]
             and pixel_hash(x[10:]) == r["target_sha256"], "batch pixels")
    return split_windows(torch.from_numpy(data), [r["sample_id"] for r in group])


def update(net, opt, block, indices, device):
    ids, x10, x2, y = train_batch(block, indices)
    need(torch.equal(x10[:, 8:], x2), "tail mismatch")
    opt.zero_grad(set_to_none=True)
    logits, _ = net.forward_with_logits((x2 if net.spec.window == 2 else x10).to(device))
    loss = objective(logits, y.to(device))
    need(torch.isfinite(loss).item(), "training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True, foreach=False)
    need(torch.isfinite(norm).item(), "gradient")
    opt.step()
    return id_hash(ids), float(loss.detach()), float(norm)


@torch.no_grad()
def score(net, block, device):
    rows, pixels = block
    mode = net.training
    net.eval()
    parts, visited = [], []
    try:
        for part, data in batches(rows, pixels, 8):
            names = [r["sample_id"] for r in part]
            need(all(r["role"] == "select" for r in part), "selection role")
            _, x10, x2, y = split_windows(torch.from_numpy(data), names)
            need(torch.equal(x10[:, 8:], x2), "selection tail")
            pred = net((x2 if net.spec.window == 2 else x10).to(device))
            errors = (pred.double() - y.to(device, dtype=torch.float64)).square().mean((2, 3, 4))
            parts.append(errors.cpu().numpy())
            visited.extend(names)
    finally:
        net.train(mode)
    need(visited == [r["sample_id"] for r in rows] and len(set(visited)) == len(rows), "selection order")
    array = np.concatenate(parts)
    return array, aggregate(array, [r["unit"] for r in rows])


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def rng(device):
    return torch.get_rng_state(), (torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def train_case(spec, train, select, order, required_init, folder, device, *, interval=150,
               initial_state=None):
    need(type(interval) is int and interval > 0 and len(order) > 0 and len(order) % (8 * interval) == 0, "budget")
    for (rows, a), role in ((train, "train"), (select, "select")):
        need(len(a) == len(rows) > 0 and all(r["dataset"] == spec.dataset and r["role"] == role
                                          for r in rows), "block scope")
    need(all(type(i) is int and 0 <= i < len(train[0]) for i in order), "indices")
    need(set(r["sample_id"] for r in train[0]).isdisjoint(r["sample_id"] for r in select[0]), "split")
    folder.mkdir()
    random.seed(spec.seed)
    np.random.seed(spec.seed)
    torch.manual_seed(spec.seed)
    net = Predictor(spec)
    if initial_state is not None:
        net.load_state_dict(initial_state, strict=True)
    need(state_hash(net) == required_init, "unexpected initial weights")
    net.to(device).train()
    opt = optimizer_for(net)
    need(all(p.device == device for p in net.parameters()), "model placement")
    check_optim(net, opt, 0)
    binding = dict(spec=asdict(spec), initial=required_init,
                   train_ids=id_hash([train[0][i]["sample_id"] for i in order]),
                   select_ids=id_hash([r["sample_id"] for r in select[0]]))
    write_json(folder / "binding.json", binding)
    ready = []
    final_step = len(order) // 8
    synchronize(device)
    start = time.perf_counter()
    with (folder / "train.csv").open("x", encoding="ascii", newline="\n") as trace, \
            (folder / "ready.jsonl").open("x", encoding="ascii", newline="\n") as journal:
        trace.write("step,batch_ids,loss,grad_norm,update_s,clock_s\n")
        for step in range(final_step + 1):
            if step:
                t = time.perf_counter()
                ids, loss, grad = update(net, opt, train, order[8 * (step - 1):8 * step], device)
                synchronize(device)
                now = time.perf_counter()
                trace.write(f"{step},{ids},{loss},{grad},{now-t},{now-start}\n")
            if step % interval:
                continue
            trace.flush()
            opt.zero_grad(set_to_none=True)
            check_optim(net, opt, step)
            before = rng(device)
            model_sha = state_hash(net)
            if step:
                need(model_sha != required_init, "unchanged weights")
            synchronize(device)
            t = time.perf_counter()
            errors, mse = score(net, select, device)
            synchronize(device)
            duration = time.perf_counter() - t
            after = rng(device)
            need(all((a is None and b is None) or torch.equal(a, b) for a, b in zip(before, after)), "selection RNG")
            need(net.training and model_sha == state_hash(net), "selection modified model")
            p = folder / f"{step:04d}.npy"
            with p.open("xb") as f:
                np.save(f, errors, allow_pickle=False)
            checkpoint = folder / f"{step:04d}.pt"
            with checkpoint.open("xb") as f:
                torch.save(dict(binding=binding, step=step, next_position=8*step, model_sha256=model_sha,
                                model=net.state_dict(), optimizer=opt.state_dict(), cpu_rng=after[0],
                                cuda_rng=after[1], python_rng=random.getstate()), f)
                f.flush()
                os.fsync(f.fileno())
            record = dict(step=step, mse=mse, select_s=duration, model_sha256=model_sha,
                          checkpoint_sha256=digest(checkpoint), errors_sha256=digest(p))
            synchronize(device)
            record["ready_s"] = time.perf_counter() - start
            journal.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
            journal.flush()
            ready.append(record)
    return ready
