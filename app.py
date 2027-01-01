"""Streamlit application. Run with: streamlit run app.py"""

import logging

import pandas as pd
import streamlit as st

from src.charts import forecast_chart, history_chart, performance_chart
from src.config import DATE_COL, IMPUTED_COL, REPORTS_DIR, TARGET_COL, WINDOW_SIZE
from src.data import load_clean
from src.forecasting import forecast_day, forecast_range
from src.inference import Forecaster
from src.split import chronological_split

RECENT_DAYS = 60
LOAD_ERRORS = (OSError, ValueError, KeyError)  # missing, unreadable or damaged files
RANGES = {"1 year": 365, "3 years": 3 * 365, "All": None}


# Cached once per server process and shared by all sessions. cache_data returns a copy
# to each caller; the cached Forecaster is read-only. Failed loads are not cached, so the
# app recovers once a file is restored.
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_clean()


@st.cache_resource(show_spinner=False)
def get_forecaster() -> Forecaster:
    return Forecaster()


@st.cache_data(show_spinner=False)
def get_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [DATE_COL, "Actual", "LSTM", "Fully Observed"]
    predictions = pd.read_csv(REPORTS_DIR / "test_predictions.csv", usecols=columns, parse_dates=[DATE_COL])
    return pd.read_csv(REPORTS_DIR / "metrics.csv"), predictions


def show_failure(message: str) -> None:
    """Tell the visitor what is unavailable and keep the details in the server log."""
    logging.getLogger(__name__).exception(message)
    st.error(f"{message} Please try again later.")


def units(value: float) -> str:
    return f"{value:,.0f} MU"


def partition(df: pd.DataFrame, date: pd.Timestamp) -> str:
    split = chronological_split(len(df))
    position = (date - df[DATE_COL].iloc[0]).days
    if position < split.val_end:
        return "training" if position < split.train_end else "validation"
    return "test" if position < split.n else "future"


def forecast_tab(df: pd.DataFrame, mode: str) -> None:
    first, last = forecast_range(df)
    chosen = st.date_input(
        "Forecast date",
        value=last.date(),
        min_value=first.date(),
        max_value=last.date(),
        format="DD/MM/YYYY",
        help=f"Any day from {first:%d %b %Y} to {last:%d %b %Y}, the day after the dataset ends.",
        width=260,
    )
    if chosen is None:
        st.info("Choose a date to see its forecast.")
        return

    try:
        result = forecast_day(df, pd.Timestamp(chosen), get_forecaster().predict)
    except LOAD_ERRORS:
        show_failure("The forecasting model is unavailable.")
        return

    st.subheader(f"{result.date:%A, %d %B %Y}")
    left, middle, right = st.columns(3)
    left.metric("LSTM forecast", units(result.predicted), border=True)
    if result.actual is None:
        middle.metric("Actual", "Not reported", border=True)
        right.metric(
            "Change from previous day", f"{result.predicted - result.previous:+,.0f} MU", border=True
        )
    else:
        error = result.predicted - result.actual
        middle.metric("Actual", units(result.actual), border=True)
        right.metric("Forecast error", f"{error:+,.0f} MU ({error / result.actual:+.1%})", border=True)

    part = partition(df, result.date)
    if part == "future":
        st.caption("The dataset ends the day before, so there is no actual value to compare with.")
    elif part != "test":
        st.info(f"This date is in the {part} period, which was used to fit the model. Its error is not a fair test.")
    if result.imputed_days:
        st.warning(
            f"{result.imputed_days} of the {WINDOW_SIZE} input days were not reported and have been "
            "interpolated, so this forecast is less trustworthy."
        )

    recent = df[df[DATE_COL].between(result.date - pd.Timedelta(days=RECENT_DAYS), result.date)]
    st.altair_chart(forecast_chart(recent, result.date, result.predicted, mode), width="stretch")

    with st.expander(f"The {WINDOW_SIZE} days used as input"):
        st.dataframe(
            result.history[[DATE_COL, TARGET_COL, IMPUTED_COL]],
            hide_index=True,
            column_config={
                DATE_COL: st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                TARGET_COL: st.column_config.NumberColumn("Consumption (MU)", format="%.1f"),
                IMPUTED_COL: st.column_config.CheckboxColumn("Interpolated"),
            },
        )


def performance_tab(mode: str) -> None:
    try:
        metrics, predictions = get_reports()
        days = metrics.groupby("Scope")["Days"].first()
    except LOAD_ERRORS:
        show_failure("The evaluation results are unavailable.")
        return
    labels = {"observed": f"Real data only ({days['observed']} days)", "all": f"All test days ({days['all']})"}
    scope = st.radio(
        "Test days",
        list(labels),
        format_func=labels.get,
        horizontal=True,
        help="Some days were never reported and were interpolated. Those are easier to predict, "
        "so the fair comparison uses only days whose value and input history are real.",
    )
    table = metrics[metrics["Scope"] == scope].set_index("Model")[["MAE", "RMSE", "MAPE"]]
    lstm, persistence = table.loc["LSTM", "MAE"], table.loc["Persistence (1-day)", "MAE"]
    seasonal = table.loc["Seasonal naive (7-day)", "MAE"]

    st.markdown(
        f"On average the LSTM is off by **{lstm:.0f} MU** ({table.loc['LSTM', 'MAPE']:.1f}%). That is "
        f"{1 - lstm / seasonal:.0%} better than repeating last week's value, but about the same as "
        f"repeating yesterday's ({persistence:.0f} MU)."
    )
    st.dataframe(
        table,
        column_config={
            "MAE": st.column_config.NumberColumn("MAE (MU)", format="%.1f", help="Average absolute error"),
            "RMSE": st.column_config.NumberColumn("RMSE (MU)", format="%.1f", help="Penalizes large errors more"),
            "MAPE": st.column_config.NumberColumn("MAPE (%)", format="%.2f", help="Average error in percent"),
        },
    )

    if scope == "observed":
        hidden = ~predictions["Fully Observed"]
        predictions[["Actual", "LSTM"]] = predictions[["Actual", "LSTM"]].mask(hidden)
    st.subheader("Actual and forecast over the test period")
    st.altair_chart(performance_chart(predictions, mode), width="stretch")
    if scope == "observed":
        st.caption("Breaks are days without a real value or without a real 14-day history.")


def history_tab(df: pd.DataFrame, mode: str) -> None:
    label = st.radio("Period", list(RANGES), index=2, horizontal=True)
    shown = df.tail(RANGES[label]) if RANGES[label] else df
    observed = shown.loc[~shown[IMPUTED_COL], [DATE_COL, TARGET_COL]]
    peak = observed.loc[observed[TARGET_COL].idxmax()]

    left, middle, right = st.columns(3)
    left.metric("Average per day", units(observed[TARGET_COL].mean()), border=True)
    middle.metric(f"Peak ({peak[DATE_COL]:%d %b %Y})", units(peak[TARGET_COL]), border=True)
    right.metric("Days reported", f"{len(observed):,} of {len(shown):,}", border=True)
    st.altair_chart(history_chart(shown, mode), width="stretch")
    st.caption("Breaks are days that are missing from the source data.")


def main() -> None:
    st.set_page_config(page_title="Electricity Demand Forecasting", page_icon="⚡", layout="wide")
    mode = "dark" if st.context.theme.type == "dark" else "light"

    st.title("Electricity Demand Forecasting")
    st.markdown(
        f"Forecasts India's total electricity consumption one day ahead with an LSTM neural network, "
        f"using only the previous {WINDOW_SIZE} days of consumption. Values are in million units "
        "(1 MU = 1 GWh)."
    )
    try:
        df = get_data()
    except LOAD_ERRORS:
        show_failure("The dataset is unavailable.")
        st.stop()
    forecast, performance, history = st.tabs(["Forecast", "Model performance", "Historical data"])
    with forecast:
        forecast_tab(df, mode)
    with performance:
        performance_tab(mode)
    with history:
        history_tab(df, mode)

    st.divider()
    st.caption(
        f"Historical data from {df[DATE_COL].min():%d %b %Y} to {df[DATE_COL].max():%d %b %Y}, not a live feed. "
        "Source: [India's Electricity Consumption Dataset]"
        "(https://www.kaggle.com/datasets/aryankhurana1701/state-wise-electricity-consumption-in-india) "
        "(Kaggle, from POSOCO reports). The model does not know about weather or holidays."
    )


main()
