import numpy as np
import pandas as pd
import pytest

from src.config import DATE_COL, IMPUTED_COL, TARGET_COL, WINDOW_SIZE
from src.forecasting import forecast_day, forecast_range


@pytest.fixture
def df():
    n = WINDOW_SIZE + 5
    return pd.DataFrame(
        {
            DATE_COL: pd.date_range("2024-01-01", periods=n),
            TARGET_COL: np.arange(1.0, n + 1),
            IMPUTED_COL: [False] * n,
        }
    )


def last_value(windows):
    assert windows.shape == (1, WINDOW_SIZE)
    return windows[:, -1]


def test_range_ends_one_day_after_the_data(df):
    first, last = forecast_range(df)
    assert (first - df[DATE_COL].iloc[0]).days == WINDOW_SIZE
    assert last == df[DATE_COL].iloc[-1] + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="At least"):
        forecast_range(df.head(WINDOW_SIZE - 1))


def test_forecast_uses_only_the_days_before_the_date(df):
    date = df[DATE_COL].iloc[WINDOW_SIZE]
    result = forecast_day(df, date, last_value)
    assert result.date == date
    assert result.history[DATE_COL].max() == date - pd.Timedelta(days=1)
    assert result.predicted == result.previous == WINDOW_SIZE
    assert result.actual == WINDOW_SIZE + 1


def test_day_after_the_data_has_no_actual(df):
    result = forecast_day(df, forecast_range(df)[1], last_value)
    assert result.actual is None
    assert result.predicted == df[TARGET_COL].iloc[-1]


def test_interpolated_days_are_reported_and_never_shown_as_actual(df):
    df.loc[WINDOW_SIZE, IMPUTED_COL] = True
    dates = df[DATE_COL]
    assert forecast_day(df, dates.iloc[WINDOW_SIZE], last_value).actual is None
    assert forecast_day(df, dates.iloc[WINDOW_SIZE + 1], last_value).imputed_days == 1


@pytest.mark.parametrize("offset", [WINDOW_SIZE - 1, WINDOW_SIZE + 6])
def test_dates_outside_the_range_raise(df, offset):
    with pytest.raises(ValueError, match="Choose a date"):
        forecast_day(df, df[DATE_COL].iloc[0] + pd.Timedelta(days=offset), last_value)
