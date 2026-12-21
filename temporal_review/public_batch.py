"""D1 public batch utilities for double-window batching."""

import torch


def _validate_video(tensor, temporal_length, name):
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must have dtype torch.float32")
    if tensor.ndim != 5:
        raise ValueError(f"{name} must be a 5D tensor")
    if tensor.shape[0] < 1 or tuple(tensor.shape[1:]) != (temporal_length, 1, 64, 64):
        raise ValueError(
            f"{name} must have shape [B,{temporal_length},1,64,64] with B >= 1"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    if not bool(((tensor >= 0.0) & (tensor <= 1.0)).all()):
        raise ValueError(f"{name} must contain values in [0, 1]")
    return tensor.shape[0]


def _validate_sample_ids(sample_ids, batch_size):
    if not isinstance(sample_ids, (list, tuple)):
        raise ValueError("sample_ids must be a list or tuple")
    ids = list(sample_ids)
    if len(ids) != batch_size:
        raise ValueError("sample_ids length must match the batch size")
    if not ids:
        raise ValueError("sample_ids must not be empty")
    seen = set()
    for sample_id in ids:
        if not isinstance(sample_id, str):
            raise ValueError("each sample id must be a string")
        if not sample_id or sample_id != sample_id.strip():
            raise ValueError(
                "each sample id must be non-empty without leading or trailing whitespace"
            )
        if sample_id in seen:
            raise ValueError("sample_ids must be unique")
        seen.add(sample_id)
    return ids


def split_windows(frames, sample_ids):
    """Validate a full video batch and split it into history windows and targets."""
    batch_size = _validate_video(frames, 20, "frames")
    ids = _validate_sample_ids(sample_ids, batch_size)

    x10 = frames[:, 0:10].clone(memory_format=torch.contiguous_format)
    x2 = frames[:, 8:10].clone(memory_format=torch.contiguous_format)
    y = frames[:, 10:20].clone(memory_format=torch.contiguous_format)
    return tuple(ids), x10, x2, y


def shuffle_prefix(x10, permutations):
    """Apply per-sample permutations to the first eight frames of each window."""
    batch_size = _validate_video(x10, 10, "x10")

    if not isinstance(permutations, torch.Tensor):
        raise ValueError("permutations must be a torch.Tensor")
    if permutations.dtype != torch.int64:
        raise ValueError("permutations must have dtype torch.int64")
    if permutations.device != x10.device:
        raise ValueError("permutations must be on the same device as x10")
    if permutations.ndim != 3 or tuple(permutations.shape) != (batch_size, 5, 8):
        raise ValueError("permutations must have shape [B,5,8]")

    arange = torch.arange(8, dtype=torch.int64, device=permutations.device)
    sorted_permutations = torch.sort(permutations, dim=-1).values
    if not bool((sorted_permutations == arange).all()):
        raise ValueError("each permutation must be a permutation of 0..7")
    if not bool((permutations != arange).any(dim=-1).all()):
        raise ValueError("each permutation must be non-identity")
    for i in range(5):
        for j in range(i + 1, 5):
            if bool((permutations[:, i, :] == permutations[:, j, :]).all(dim=-1).any()):
                raise ValueError(
                    "the five permutations for each sample must be distinct"
                )

    rows = []
    for b in range(batch_size):
        flat_indices = permutations[b].reshape(-1)
        prefix = x10[b, 0:8].index_select(0, flat_indices).reshape(5, 8, 1, 64, 64)
        suffix = x10[b, 8:10].unsqueeze(0).expand(5, 2, 1, 64, 64)
        rows.append(torch.cat((prefix, suffix), dim=1))
    return torch.stack(rows, dim=0)


def iter_batches(frames, sample_ids, batch_size):
    """Yield validated double-window batches in sample order without padding."""
    if type(batch_size) is not int:
        raise ValueError("batch_size must be a strict int")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    total = _validate_video(frames, 20, "frames")
    ids = _validate_sample_ids(sample_ids, total)

    def _generate():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            yield split_windows(frames[start:end], ids[start:end])

    return _generate()
