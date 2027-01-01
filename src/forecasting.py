"""Prepare a one-day-ahead forecast for a chosen date."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.config import DATE_COL, IMPUTED_COL, TARGET_COL, WINDOW_SIZE


class DayForecast(NamedTuple):
    date: pd.Timestamp
    predicted: float
    actual: float | None  # None when the day was never reported
    previous: float
    history: pd.DataFrame  # the input days
    imputed_days: int  # how many input days were interpolated


def forecast_range(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last date that can be forecast: the last is the day after the data ends."""
    if len(df) < WINDOW_SIZE:
        raise ValueError(f"At least {WINDOW_SIZE} days of data are required")
    return df[DATE_COL].iloc[0] + pd.Timedelta(days=WINDOW_SIZE), df[DATE_COL].iloc[-1] + pd.Timedelta(days=1)


def forecast_day(
    df: pd.DataFrame, date: pd.Timestamp, predict: Callable[[np.ndarray], np.ndarray]
) -> DayForecast:
    """Forecast ``date`` from the ``WINDOW_SIZE`` days before it.

    ``df`` is the processed daily series; ``predict`` maps (samples, window) in
    million units to one forecast per sample.
    """
    date = pd.Timestamp(date)
    first, last = forecast_range(df)
    if not first <= date <= last:
        raise ValueError(f"Choose a date between {first.date()} and {last.date()}")
    position = (date - df[DATE_COL].iloc[0]).days
    history = df.iloc[position - WINDOW_SIZE : position]
    target = df.iloc[position] if position < len(df) else None
    return DayForecast(
        date=date,
        predicted=float(predict(history[TARGET_COL].to_numpy()[None, :])[0]),
        actual=None if target is None or target[IMPUTED_COL] else float(target[TARGET_COL]),
        previous=float(history[TARGET_COL].iloc[-1]),
        history=history,
        imputed_days=int(history[IMPUTED_COL].sum()),
    )
