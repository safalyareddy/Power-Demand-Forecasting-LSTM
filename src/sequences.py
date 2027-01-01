"""Training-only scaling and lookback windows."""

import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.inference import load_scaler_range
from src.split import Split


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
    return MinMaxScaler().fit([[value] for value in load_scaler_range(path)])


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
