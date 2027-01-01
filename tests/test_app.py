import datetime as dt

import pytest
from streamlit.testing.v1 import AppTest

from src.config import ROOT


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
