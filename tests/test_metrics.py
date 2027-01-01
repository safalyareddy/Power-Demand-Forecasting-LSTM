import numpy as np
import pytest

from src.metrics import naive_forecast, regression_metrics


def test_metrics_match_hand_calculation():
    result = regression_metrics(np.array([100.0, 200.0]), np.array([110.0, 170.0]))
    assert result["MAE"] == pytest.approx(20)
    assert result["RMSE"] == pytest.approx(np.sqrt(500))
    assert result["MAPE"] == pytest.approx(12.5)


@pytest.mark.parametrize(
    "actual, predicted",
    [(np.ones(3), np.ones((3, 1))), (np.ones(3), np.ones(2)), (np.zeros(2), np.ones(2)),
     (np.array([1, np.nan]), np.ones(2)), (np.array([]), np.array([]))],
)
def test_metrics_reject_invalid_input(actual, predicted):
    with pytest.raises(ValueError):
        regression_metrics(actual, predicted)


def test_naive_forecast_uses_lagged_value():
    targets = np.array([7, 8, 9])
    np.testing.assert_array_equal(naive_forecast(np.arange(10), targets, 7), [0, 1, 2])
    np.testing.assert_array_equal(naive_forecast(np.arange(10), targets, 1), [6, 7, 8])
    with pytest.raises(ValueError):
        naive_forecast(np.arange(10), targets, 8)
