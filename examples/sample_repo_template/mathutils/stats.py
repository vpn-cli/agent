"""Basic statistical functions."""


def mean(values: list[float]) -> float:
    """Return the arithmetic mean of values."""
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    """Return the median of values."""
    if not values:
        raise ValueError("values must not be empty")
    sorted_vals = sorted(values)
    mid = len(sorted_vals) // 2
    if len(sorted_vals) % 2 == 1:
        return float(sorted_vals[mid])
    return (sorted_vals[mid] + sorted_vals[mid + 1]) / 2
