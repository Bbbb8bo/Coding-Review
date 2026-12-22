"""History-only stream checks."""

import hashlib

import numpy as np

_F32_LE = np.dtype("<f4")
_LOWER_HEX = "0123456789abcdef"


def _validate_expected(expected):
    if type(expected) is not list or not expected:
        raise ValueError("expected")

    clip_ids = []
    tail_hashes = []
    seen = set()
    for item in expected:
        if type(item) is not tuple or len(item) != 2:
            raise ValueError("expected")
        clip_id, tail_sha256 = item
        if (
            type(clip_id) is not str
            or not clip_id
            or any(char.isspace() for char in clip_id)
            or clip_id in seen
        ):
            raise ValueError("clip_id")
        if (
            type(tail_sha256) is not str
            or len(tail_sha256) != 64
            or any(char not in _LOWER_HEX for char in tail_sha256)
        ):
            raise ValueError("tail_sha256")
        seen.add(clip_id)
        clip_ids.append(clip_id)
        tail_hashes.append(tail_sha256)
    return clip_ids, tail_hashes


def _validate_x(x, batch_size):
    if type(x) is not np.ndarray:
        raise ValueError("x")
    if x.shape != (batch_size, 10, 1, 64, 64):
        raise ValueError("x")
    if x.dtype != _F32_LE:
        raise ValueError("x")
    if (
        not x.flags["C_CONTIGUOUS"]
        or not x.flags["OWNDATA"]
        or x.base is not None
    ):
        raise ValueError("x")
    if not np.isfinite(x).all() or x.min() < 0.0 or x.max() > 1.0:
        raise ValueError("x")


def audit_history(expected, batches):
    """Audit a one-pass batch stream against expected tail-frame hashes."""
    expected_ids, expected_tails = _validate_expected(expected)
    total = len(expected_ids)
    motion = np.empty(total, dtype=np.float64)
    history_hashes = []

    try:
        iterator = iter(batches)
    except Exception:
        raise ValueError("batches") from None

    position = 0
    while True:
        try:
            batch = next(iterator)
        except StopIteration:
            break
        except Exception:
            raise ValueError("batches") from None

        if type(batch) is not tuple or len(batch) != 2:
            raise ValueError("batches")
        ids, x = batch
        if type(ids) is not list or not ids:
            raise ValueError("ids")
        if any(type(clip_id) is not str for clip_id in ids):
            raise ValueError("ids")

        end = position + len(ids)
        if end > total:
            raise ValueError("ids")
        for offset, clip_id in enumerate(ids):
            if clip_id != expected_ids[position + offset]:
                raise ValueError("ids")

        _validate_x(x, len(ids))

        for offset in range(len(ids)):
            sample = x[offset]
            tail_digest = hashlib.sha256(
                sample[8:10].tobytes(order="C")
            ).hexdigest()
            if tail_digest != expected_tails[position + offset]:
                raise ValueError("tail_sha256")

            history_hashes.append(
                hashlib.sha256(sample.tobytes(order="C")).hexdigest()
            )
            frame8 = sample[8].astype(np.float64)
            frame9 = sample[9].astype(np.float64)
            motion[position + offset] = np.mean(np.abs(frame9 - frame8))

        position = end

    if position != total:
        raise ValueError("ids")
    return motion, tuple(history_hashes)
