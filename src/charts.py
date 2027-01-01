"""Interactive charts for the application.

Altair builds a plain specification per call and, unlike matplotlib's pyplot, keeps
no global state that simultaneous sessions could corrupt.
"""

import altair as alt
import pandas as pd

from src.config import DATE_COL, IMPUTED_COL, TARGET_COL

ACTUAL, FORECAST = "Actual", "LSTM forecast"
COLORS = {"light": ["#257de0", "#f47230"], "dark": ["#338ced", "#e76624"]}
UNIT = "Million units"


def _lines(
    data: pd.DataFrame, columns: list[str], mode: str, *, legend: bool, dates: str = "%b %Y"
) -> alt.LayerChart:
    """Lines with a crosshair tooltip. Missing values appear as breaks."""
    color = alt.Color(
        "Series:N",
        scale=alt.Scale(domain=[ACTUAL, FORECAST], range=COLORS[mode]),
        legend=alt.Legend(title=None, orient="top") if legend else None,
    )
    x = alt.X(f"{DATE_COL}:T", title=None, axis=alt.Axis(format=dates, labelOverlap=True))
    y = alt.Y("Value:Q", title=UNIT, scale=alt.Scale(zero=False))
    base = alt.Chart(data)
    nearest = alt.selection_point(nearest=True, on="pointerover", encodings=["x"], empty=False, clear="pointerout")
    lines = base.transform_fold(columns, as_=["Series", "Value"]).mark_line(strokeWidth=2 if len(data) < 400 else 1.2).encode(x, y, color)
    tooltip = [alt.Tooltip(f"{DATE_COL}:T", title="Date", format="%a %d %b %Y")]
    tooltip += [alt.Tooltip(f"{name}:Q", format=",.0f") for name in columns]
    crosshair = (
        base.mark_rule(color="#8a8a8a")
        .encode(x=x, opacity=alt.condition(nearest, alt.value(0.7), alt.value(0)), tooltip=tooltip)
        .add_params(nearest)
    )
    return alt.layer(lines, crosshair).properties(height=360)


def history_chart(df: pd.DataFrame, mode: str) -> alt.LayerChart:
    """Reported consumption; interpolated days are left blank."""
    data = pd.DataFrame({DATE_COL: df[DATE_COL], ACTUAL: df[TARGET_COL].mask(df[IMPUTED_COL])})
    return _lines(data, [ACTUAL], mode, legend=False)


def forecast_chart(recent: pd.DataFrame, date: pd.Timestamp, predicted: float, mode: str) -> alt.LayerChart:
    """Reported consumption before the forecast date, and the forecast itself."""
    series = recent[TARGET_COL].mask(recent[IMPUTED_COL])
    data = pd.DataFrame({DATE_COL: recent[DATE_COL], ACTUAL: series})
    point = pd.DataFrame({DATE_COL: [date], "Value": [predicted], "Series": [FORECAST]})
    marker = (
        alt.Chart(point)
        .mark_point(filled=True, size=140, opacity=1)
        .encode(
            x=f"{DATE_COL}:T",
            y="Value:Q",
            color="Series:N",
            tooltip=[
                alt.Tooltip(f"{DATE_COL}:T", title="Date", format="%a %d %b %Y"),
                alt.Tooltip("Value:Q", title=FORECAST, format=",.0f"),
            ],
        )
    )
    return alt.layer(_lines(data, [ACTUAL], mode, legend=True, dates="%d %b"), marker)


def performance_chart(predictions: pd.DataFrame, mode: str) -> alt.LayerChart:
    """Actual consumption against one-day-ahead forecasts."""
    data = predictions.rename(columns={"LSTM": FORECAST})[[DATE_COL, ACTUAL, FORECAST]]
    return _lines(data, [ACTUAL, FORECAST], mode, legend=True)
