"""Compute clean and prefix-only video probes for one batch on CPU."""
from __future__ import annotations

import numpy as np
import torch

from .perturbations import (
    SampleIdentity, fill_prefix, reverse_prefix, shuffle_plans_for_sample,
)
from .public_batch import shuffle_prefix, split_windows
from .public_models import need

CONDITIONS = ("short", "long", "shuffle1", "shuffle2", "shuffle3",
              "shuffle4", "shuffle5", "reverse", "fill")


def last_motion(frames):
    """Compute the input-only signal at the shared forecast origin."""
    need(frames.ndim == 5 and frames.shape[1:] == (20, 1, 64, 64), "shape")
    return np.abs(frames[:, 9].astype(np.float64) - frames[:, 8]).mean(axis=(1, 2, 3))


def plans(rows):
    need(len(rows) > 0 and len({r["sample_id"] for r in rows}) == len(rows), "identities")
    result = []
    for r in rows:
        need(r["split"] == "dev" and r["role"] == "select", "selection only")
        identity = SampleIdentity(r["dataset"], r["split"], "public-v2.0",
                                  r["unit"], r["sample_id"], r["origin"])
        result.append([x.permutation for x in shuffle_plans_for_sample(identity, base_seed=2024)])
    return torch.tensor(result, dtype=torch.long)


def variants(history, permutations):
    """Produce five shuffles, reverse, fill and count changed prefix pixels."""
    original = history.numpy()
    five = shuffle_prefix(history, permutations)
    items = [five[:, j].contiguous() for j in range(5)]
    items += [torch.from_numpy(f(original)) for f in (reverse_prefix, fill_prefix)]
    changed = []
    for j, item in enumerate(items):
        indices = permutations[:, j].numpy() if j < 5 else (
            np.arange(7, -1, -1) if j == 5 else np.full(8, 8))
        expected = original[np.arange(len(original))[:, None], indices]
        need(np.array_equal(item[:, :8].numpy(), expected), "prefix mismatch")
        need(torch.equal(item[:, 8:], history[:, 8:]), "protected frames")
        changed.append(np.count_nonzero(original[:, :8] != expected, axis=(1, 2, 3, 4)))
    return items, np.stack(changed, axis=1)


@torch.inference_mode()
def probe_batch(frames, rows, short, long):
    """Return per-clip metrics in CONDITIONS order, preserving all forecast steps."""
    need(not short.training and not long.training, "evaluation mode")
    need(short.spec.window == 2 and long.spec.window == 10, "windows")
    need(short.spec.family == long.spec.family and short.spec.seed == long.spec.seed == 2024, "pair")
    need(all(r["dataset"] == short.spec.dataset == long.spec.dataset for r in rows), "dataset")
    indices = plans(rows)
    _, x, suffix, y = split_windows(torch.from_numpy(frames), [r["sample_id"] for r in rows])
    versions, changes = variants(x, indices)
    need(torch.equal(suffix, x[:, 8:]), "suffix")
    mse, mae = [], []
    goal = y.to(torch.float64)
    for j, tensor in enumerate([suffix, x] + versions):
        pred = (short if j == 0 else long)(tensor)
        need(pred.shape == goal.shape and pred.dtype == torch.float32, "prediction shape")
        need(torch.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1, "prediction")
        delta = pred.double() - goal
        mse.append(delta.square().mean((2, 3, 4)).numpy())
        mae.append(delta.abs().mean((2, 3, 4)).numpy())
    need(np.array_equal(x.numpy(), frames[:, :10]) and np.array_equal(y.numpy(), frames[:, 10:]), "mutation")
    return {"mse": np.stack(mse, axis=1), "mae": np.stack(mae, axis=1),
            "permutations": indices.numpy(), "changed": changes, "motion": last_motion(frames)}
