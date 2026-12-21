"""Deterministic public training-order schedules."""

import hashlib

_NAMESPACE = "public-v2.1"
_SIZES = {"MovingMNIST": 512, "KTH": 3415}
_SEEDS = {2024, 2025, 2026}
_TOTAL, _BATCH = 24000, 8


def _size(dataset, seed):
    if type(dataset) is not str or dataset not in _SIZES:
        raise ValueError("invalid dataset")
    if type(seed) is not int or seed not in _SEEDS:
        raise ValueError("invalid seed")
    return _SIZES[dataset]


def _key(dataset, seed, epoch, index):
    text = f"{_NAMESPACE}|{dataset}|{seed}|{epoch}|{index}"
    return hashlib.sha256(text.encode("utf-8")).digest()


def _epoch(dataset, seed, epoch, count):
    return sorted(range(count), key=lambda i: (_key(dataset, seed, epoch, i), i))


def _build(dataset, seed, count):
    items, epoch = [], 0
    while len(items) < _TOTAL:
        items.extend(_epoch(dataset, seed, epoch, count))
        epoch += 1
    order = items[:_TOTAL]
    for start in range(0, _TOTAL, _BATCH):
        batch = order[start:start + _BATCH]
        if len(set(batch)) != _BATCH:
            raise ValueError("duplicate row in batch")
    return order


def training_order(dataset, seed):
    return _build(dataset, seed, _size(dataset, seed))


def validate_order(dataset, seed, order):
    count = _size(dataset, seed)
    if type(order) is not list or len(order) != _TOTAL:
        raise ValueError("order must be a built-in list of length 24000")
    for index in order:
        if type(index) is not int or not 0 <= index < count:
            raise ValueError("invalid row index")
    for start in range(0, _TOTAL, _BATCH):
        batch = order[start:start + _BATCH]
        if len(set(batch)) != _BATCH:
            raise ValueError("duplicate row in batch")
    if order != _build(dataset, seed, count):
        raise ValueError("order does not match frozen schedule")
