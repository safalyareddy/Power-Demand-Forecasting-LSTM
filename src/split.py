"""Chronological train / validation / test split."""

from typing import NamedTuple


class Split(NamedTuple):
    """Chronological partitions: [0, train_end), [train_end, val_end), [val_end, n)."""

    train_end: int
    val_end: int
    n: int


def chronological_split(n: int, train_ratio: float = 0.70, val_ratio: float = 0.10) -> Split:
    """Split ``n`` ordered observations without shuffling.

    Each partition is sized on its own. Computing ``int(n * (0.70 + 0.10))`` instead
    depends on float rounding (0.7 + 0.1 < 0.8), which previously made the baseline
    and the model use test sets that differed by one day.
    """
    if min(train_ratio, val_ratio) <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Ratios must be positive and leave room for a test set")
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    if not 0 < train_end < val_end < n:
        raise ValueError(f"{n} observations are too few to split")
    return Split(train_end, val_end, n)
