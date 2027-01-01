"""Chronological splitting, scaling and lookback windows."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.preprocessing import MinMaxScaler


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


def fit_scaler(values: np.ndarray, split: Split) -> MinMaxScaler:
    """Fit a min-max scaler on the training partition only."""
    return MinMaxScaler().fit(np.asarray(values)[: split.train_end].reshape(-1, 1))


def scale(scaler: MinMaxScaler, values: np.ndarray) -> np.ndarray:
    """Demand (1-D) to scaled units (1-D)."""
    return scaler.transform(np.asarray(values, dtype=float).reshape(-1, 1)).ravel()


def unscale(scaler: MinMaxScaler, scaled: np.ndarray) -> np.ndarray:
    """Scaled units (any shape) back to demand (1-D)."""
    return scaler.inverse_transform(np.asarray(scaled, dtype=float).reshape(-1, 1)).ravel()


def save_scaler(scaler: MinMaxScaler, path: Path) -> None:
    """Store the training range as JSON, which unlike a pickle is safe to load
    and independent of the scikit-learn version."""
    params = {"data_min": float(scaler.data_min_[0]), "data_max": float(scaler.data_max_[0])}
    Path(path).write_text(json.dumps(params, indent=2) + "\n")


def load_scaler(path: Path) -> MinMaxScaler:
    try:
        params = json.loads(Path(path).read_text())
        low, high = float(params["data_min"]), float(params["data_max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid scaler file: {path}") from exc
    if not (np.isfinite([low, high]).all() and low < high):
        raise ValueError(f"Invalid scaler range in {path}: {low} to {high}")
    return MinMaxScaler().fit([[low], [high]])


def target_indices(start: int, stop: int, window: int) -> np.ndarray:
    """Positions in [start, stop) that have ``window`` days of history before them."""
    if window < 1:
        raise ValueError("window must be at least 1")
    targets = np.arange(max(start, window), stop)
    if targets.size == 0:
        raise ValueError(f"No targets in [{start}, {stop}) with a {window}-day lookback")
    return targets


def make_sequences(series: np.ndarray, targets: np.ndarray, window: int):
    """Build one-step-ahead samples.

    For target position ``t`` the input is ``series[t - window : t]`` and the label is
    ``series[t]``. Inputs may reach back into an earlier partition (known history at
    forecast time) but never include the target day or anything after it.
    """
    series, targets = np.asarray(series), np.asarray(targets)
    if series.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if targets.size == 0 or targets.min() < window or targets.max() >= len(series):
        raise ValueError("targets must be non-empty and leave room for the lookback window")
    offsets = np.arange(-window, 0)
    return series[targets[:, None] + offsets][..., None], series[targets]


def fully_observed(imputed: np.ndarray, targets: np.ndarray, window: int) -> np.ndarray:
    """Mask of targets where neither the target nor its lookback was interpolated.

    Interpolated days before a gap closes are computed from the value that closes it,
    so a window containing them can leak the target into the input.
    """
    imputed, targets = np.asarray(imputed, dtype=bool), np.asarray(targets)
    return ~imputed[targets[:, None] + np.arange(-window, 1)].any(axis=1)
