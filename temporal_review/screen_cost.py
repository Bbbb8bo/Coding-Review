"""Discrete selection cost helpers."""


def _require_int(name, value):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _require_nonnegative_int(name, value):
    value = _require_int(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _require_positive_int(name, value):
    value = _require_int(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def break_even_batches(overhead_ns, long_batch_ns, short_batch_ns):
    """Return the smallest positive batch count with strict savings."""
    overhead_ns = _require_nonnegative_int("overhead_ns", overhead_ns)
    long_batch_ns = _require_nonnegative_int("long_batch_ns", long_batch_ns)
    short_batch_ns = _require_nonnegative_int("short_batch_ns", short_batch_ns)

    saved_per_batch = long_batch_ns - short_batch_ns
    if saved_per_batch <= 0:
        return None

    return overhead_ns // saved_per_batch + 1


def feasible_prefix(probe_ns, checkpoints):
    """Return the latest validated checkpoint step within the probe budget."""
    probe_ns = _require_nonnegative_int("probe_ns", probe_ns)
    if type(checkpoints) not in (list, tuple):
        raise ValueError("checkpoints must be a list or tuple")
    if not checkpoints:
        raise ValueError("checkpoints must not be empty")
    if len(checkpoints) > 20:
        raise ValueError("checkpoints must not exceed step 3000")

    previous_ns = 0
    for index, entry in enumerate(checkpoints):
        expected_step = 150 * (index + 1)
        if type(entry) not in (list, tuple):
            raise ValueError("each checkpoint must be a list or tuple")
        if len(entry) != 2:
            raise ValueError("each checkpoint must contain exactly two items")

        step, cumulative_ns = entry
        step = _require_int("step", step)
        if step != expected_step:
            raise ValueError(f"step must be {expected_step}")

        cumulative_ns = _require_int("cumulative_ns", cumulative_ns)
        if cumulative_ns <= previous_ns:
            raise ValueError("cumulative_ns must be positive and strictly increasing")
        previous_ns = cumulative_ns

    latest = None
    for step, cumulative_ns in checkpoints:
        if cumulative_ns <= probe_ns:
            latest = step

    return latest


def total_ns(select_ns, remaining_fit_ns, load_ns, batch_ns, batches):
    """Return total screening, remaining fit, deployment, and inference time."""
    select_ns = _require_nonnegative_int("select_ns", select_ns)
    remaining_fit_ns = _require_nonnegative_int("remaining_fit_ns", remaining_fit_ns)
    load_ns = _require_nonnegative_int("load_ns", load_ns)
    batch_ns = _require_nonnegative_int("batch_ns", batch_ns)
    batches = _require_positive_int("batches", batches)

    return select_ns + remaining_fit_ns + load_ns + batch_ns * batches
