"""Pure integer quarter-pixel trajectory geometry."""


def _pixel(q, v, j, scale):
    return (q - 9 * v + j * scale * v + 2) // 4


def _fits(q, v, scale):
    return all(0 <= _pixel(q, v, j, scale) <= 36 for j in range(20))


def _validate(origin, velocity, scale):
    if type(scale) is not int or scale not in (1, 2):
        raise ValueError("scale must be the int 1 or 2")
    for pair in (origin, velocity):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("origin and velocity must be length-2 tuple or list")
        if type(pair[0]) is not int or type(pair[1]) is not int:
            raise ValueError("coordinates and velocities must be int")
    if any(not 0 <= q <= 144 for q in origin):
        raise ValueError("origin axis out of range")
    if any(not -6 <= v <= 6 for v in velocity):
        raise ValueError("velocity axis out of range")
    if velocity[0] == 0 and velocity[1] == 0:
        raise ValueError("velocity must be nonzero")


def track(origin, velocity, scale=1):
    """Return 20 pixel coordinates, or None when only double speed is invalid."""
    _validate(origin, velocity, scale)
    if not all(_fits(origin[axis], velocity[axis], 1) for axis in range(2)):
        raise ValueError("original-speed trajectory out of bounds")
    if scale == 2 and not all(_fits(origin[axis], velocity[axis], 2)
                              for axis in range(2)):
        return None
    return tuple(
        tuple(_pixel(origin[axis], velocity[axis], j, scale)
              for axis in range(2))
        for j in range(20)
    )


def axis_counts() -> tuple[int, int]:
    """Count single-axis (q, v) pairs valid at original and both speeds."""
    original = both = 0
    for q in range(145):
        for v in range(-6, 7):
            if _fits(q, v, 1):
                original += 1
                if _fits(q, v, 2):
                    both += 1
    return original, both
