"""Compute selection errors once for a short or long development checkpoint."""
from __future__ import annotations

import numpy as np
import torch

from .history_probe import last_motion, plans, variants
from .public_batch import split_windows
from .public_models import need


@torch.inference_mode()
def checkpoint_errors(net, frames, rows, reference, *, train_seed=2024):
    """Return [clips, conditions, 10] MSE and MAE for a single CPU batch.

    Pass the matching batch slice of the primary motion, permutation and changed
    pixel arrays as reference. Concatenate the short and long outputs on axis 1
    to recover the nine-condition order used by probe_batch. Supply the seed
    from the selection manifest. The permutation base stays fixed at 2024.
    """
    width = net.spec.window
    need(type(train_seed) is int and train_seed in (2024, 2025, 2026), "train seed")
    need(not net.training and width in (2, 10) and type(net.spec.seed) is int
         and net.spec.seed == train_seed, "checkpoint")
    need(len(rows) == len(frames) and all(row["dataset"] == net.spec.dataset and
         row["role"] == "select" and row["split"] == "dev" for row in rows), "selection")
    _, history, suffix, target = split_windows(torch.from_numpy(frames), [r["sample_id"] for r in rows])
    need(torch.equal(suffix, history[:, 8:]), "tail")
    need(np.array_equal(last_motion(frames), reference["motion"]), "motion")
    if width == 10:
        order = plans(rows)
        need(np.array_equal(order.numpy(), reference["permutations"]), "order")
        altered, counts = variants(history, order)
        need(np.array_equal(counts, reference["changed"]), "changed pixels")
        inputs = [history] + altered
    else:
        inputs = [suffix]
    goal = target.double()
    mse, mae = [], []
    for item in inputs:
        need(torch.equal(item[:, -2:], suffix), "protected tail")
        pred = net(item)
        need(pred.shape == goal.shape and pred.dtype == torch.float32, "output")
        need(torch.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1, "range")
        diff = pred.double() - goal
        mse.append(diff.square().mean((2, 3, 4)).numpy())
        mae.append(diff.abs().mean((2, 3, 4)).numpy())
        need(np.array_equal(item[:, -2:].numpy(), frames[:, 8:10]), "tail mutation")
    need(np.array_equal(history.numpy(), frames[:, :10]), "history mutation")
    need(np.array_equal(target.numpy(), frames[:, 10:]), "future mutation")
    return np.stack(mse, axis=1), np.stack(mae, axis=1)
