"""Dataset component assignment for in-memory train/dev rows."""

import hashlib
import json

_DATASETS = ("MovingMNIST", "KTH")
_HEX_DIGITS = frozenset("0123456789abcdef")


def _canonical_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest_token(value):
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in _HEX_DIGITS for char in value)
    ):
        raise ValueError("digest_sha256 must be 64 lowercase hex characters")
    return value


def _trajectory_token(value):
    if value is None:
        raise ValueError("trajectory value must be non-empty")
    if isinstance(value, str):
        if value == "":
            raise ValueError("trajectory value must be non-empty")
    elif isinstance(value, (list, tuple, dict)):
        if len(value) == 0:
            raise ValueError("trajectory value must be non-empty")
    try:
        return _canonical_json(value)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError("trajectory value must be JSON-encodable") from exc


def _find(parent, index):
    root = index
    while parent[root] != root:
        root = parent[root]
    while parent[index] != index:
        parent_index = parent[index]
        parent[index] = root
        index = parent_index
    return root


def _union(parent, rank, left, right):
    left_root = _find(parent, left)
    right_root = _find(parent, right)
    if left_root == right_root:
        return
    if rank[left_root] < rank[right_root]:
        left_root, right_root = right_root, left_root
    parent[right_root] = left_root
    if rank[left_root] == rank[right_root]:
        rank[left_root] += 1


def assign_components(rows, dataset):
    if not isinstance(dataset, str) or dataset not in _DATASETS:
        raise ValueError("dataset must be MovingMNIST or KTH")
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    parsed = []
    seen_ids = set()
    has_train = False
    has_dev = False

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")

        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or sample_id == "":
            raise ValueError("sample_id must be a non-empty string")
        if sample_id in seen_ids:
            raise ValueError("sample_id values must be unique")
        seen_ids.add(sample_id)

        split = row.get("split")
        if not isinstance(split, str) or split not in ("train", "dev"):
            raise ValueError("split must be train or dev")
        if split == "train":
            has_train = True
        else:
            has_dev = True

        if dataset == "KTH":
            subject_id = row.get("subject_id")
            if not isinstance(subject_id, str) or subject_id == "":
                raise ValueError("KTH subject_id must be a non-empty string")
            parsed.append((sample_id, split, subject_id))
            continue

        parameters = row.get("parameters")
        if not isinstance(parameters, dict):
            raise ValueError("MovingMNIST parameters must be a dict")

        source_images = parameters.get("source_images")
        if not isinstance(source_images, list) or len(source_images) != 2:
            raise ValueError("source_images must be a list of exactly 2 dicts")
        digests = []
        for image in source_images:
            if not isinstance(image, dict):
                raise ValueError("each source image must be a dict")
            digests.append(_digest_token(image.get("digest_sha256")))

        trajectory_key = parameters.get("trajectory_key")
        if not isinstance(trajectory_key, list) or len(trajectory_key) != 2:
            raise ValueError("trajectory_key must be a list of exactly 2 values")
        trajectory_tokens = [_trajectory_token(value) for value in trajectory_key]
        parsed.append((sample_id, split, (digests, trajectory_tokens)))

    if not has_train or not has_dev:
        raise ValueError("both train and dev splits are required")

    if dataset == "KTH":
        unit_for_sample = {
            sample_id: subject_id
            for sample_id, _split, subject_id in parsed
        }
    else:
        parent = list(range(len(parsed)))
        rank = [0] * len(parsed)
        digest_owner = {}
        trajectory_owner = {}

        for index, (_sample_id, _split, keys) in enumerate(parsed):
            digests, trajectory_tokens = keys
            for digest in digests:
                owner = digest_owner.get(digest)
                if owner is None:
                    digest_owner[digest] = index
                else:
                    _union(parent, rank, index, owner)
            for token in trajectory_tokens:
                owner = trajectory_owner.get(token)
                if owner is None:
                    trajectory_owner[token] = index
                else:
                    _union(parent, rank, index, owner)

        components = {}
        for index, (sample_id, _split, _keys) in enumerate(parsed):
            root = _find(parent, index)
            components.setdefault(root, []).append(sample_id)

        unit_for_sample = {}
        for sample_ids in components.values():
            payload = _canonical_json(sorted(sample_ids))
            unit = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            for sample_id in sample_ids:
                unit_for_sample[sample_id] = unit

    unit_splits = {}
    for sample_id, split, _keys in parsed:
        unit = unit_for_sample[sample_id]
        unit_splits.setdefault(unit, set()).add(split)
    for splits in unit_splits.values():
        if "train" in splits and "dev" in splits:
            raise ValueError("a unit appears in both train and dev")

    dev_units = {
        unit for unit, splits in unit_splits.items() if "dev" in splits
    }
    if not dev_units or len(dev_units) % 2 != 0:
        raise ValueError("dev must have a positive even number of units")

    ordered_dev = sorted(
        dev_units,
        key=lambda unit: (
            hashlib.sha256(
                f"public-v2.0|{dataset}|CR20261221A|{unit}".encode("utf-8")
            ).hexdigest(),
            unit,
        ),
    )
    middle = len(ordered_dev) // 2
    dev_roles = {
        unit: ("select" if index < middle else "assess")
        for index, unit in enumerate(ordered_dev)
    }

    return {
        sample_id: (
            unit_for_sample[sample_id],
            "train" if split == "train" else dev_roles[unit_for_sample[sample_id]],
        )
        for sample_id, split, _keys in parsed
    }
