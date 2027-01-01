"""Error metrics and naive reference forecasts."""

import numpy as np


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE and RMSE in the unit of the data, MAPE in percent."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    # Without this check (n,) against (n, 1) would broadcast to a wrong result.
    if actual.shape != predicted.shape or actual.ndim != 1 or actual.size == 0:
        raise ValueError(f"Expected equal-length 1-D arrays, got {actual.shape} and {predicted.shape}")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Metrics require finite values")
    if (actual == 0).any():
        raise ValueError("MAPE is undefined when an actual value is zero")
    error = actual - predicted
    return {
        "MAE": float(np.abs(error).mean()),
        "RMSE": float(np.sqrt((error**2).mean())),
        "MAPE": float(np.abs(error / actual).mean() * 100),
    }


def naive_forecast(values: np.ndarray, targets: np.ndarray, lag: int) -> np.ndarray:
    """Repeat the value from ``lag`` days earlier (1 = persistence, 7 = seasonal)."""
    values, targets = np.asarray(values), np.asarray(targets)
    if lag < 1 or targets.min() < lag:
        raise ValueError("lag must be at least 1 and no longer than the available history")
    return values[targets - lag]
