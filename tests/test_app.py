import datetime as dt

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.config import ROOT


@pytest.fixture(autouse=True)
def clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture
def app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def metrics(at):
    return {metric.label: metric.value for metric in at.metric}


def test_default_view_forecasts_the_day_after_the_dataset(app):
    assert app.date_input[0].value == dt.date(2024, 9, 30)
    assert app.subheader[0].value == "Monday, 30 September 2024"
    assert metrics(app)["Actual"] == "Not reported"
    assert metrics(app)["LSTM forecast"].endswith(" MU")


def test_past_test_date_matches_the_evaluation_report(app):
    app.date_input[0].set_value(dt.date(2022, 5, 26)).run()
    shown = metrics(app)
    assert shown["Actual"] == "4,321 MU"
    assert shown["LSTM forecast"] == "4,236 MU"
    assert shown["Forecast error"] == "-85 MU (-2.0%)"


def test_warnings_for_training_dates_and_interpolated_input(app):
    app.date_input[0].set_value(dt.date(2013, 2, 1)).run()
    assert "training period" in app.info[0].value
    assert "interpolated" in app.warning[0].value


def test_cleared_date_shows_a_prompt(app):
    app.date_input[0].set_value(None).run()
    assert not app.exception
    assert "Choose a date" in app.info[0].value


@pytest.mark.parametrize("radio, value", [(0, "all"), (1, "1 year"), (1, "3 years")])
def test_view_options_work(app, radio, value):
    app.radio[radio].set_value(value).run()
    assert not app.exception
    assert app.radio[radio].value == value


def run_with(monkeypatch, target, value):
    with monkeypatch.context() as patch:
        patch.setattr(target, value)
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def test_missing_model_keeps_the_other_views_and_recovers(monkeypatch):
    at = run_with(monkeypatch, "src.inference.MODEL_FILE", "absent.keras")
    assert [error.value for error in at.error] == [
        "The forecasting model is unavailable. Please try again later."
    ]
    assert len(at.radio) == 2  # performance and history still render
    at.run()  # the file is back: the failure was not cached
    assert not at.error
    assert "LSTM forecast" in metrics(at)


def test_missing_reports_keep_the_forecast(monkeypatch, tmp_path):
    at = run_with(monkeypatch, "src.config.REPORTS_DIR", tmp_path)
    assert "evaluation results are unavailable" in at.error[0].value
    assert "LSTM forecast" in metrics(at)


def test_damaged_dataset_shows_one_message(monkeypatch):
    def fail():
        raise ValueError("damaged")

    at = run_with(monkeypatch, "src.data.load_clean", fail)
    assert [error.value for error in at.error] == ["The dataset is unavailable. Please try again later."]
