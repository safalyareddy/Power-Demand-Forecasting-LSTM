import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_DIR, MODEL_FILE, REPORTS_DIR, SCALER_FILE, TARGET_COL, WINDOW_SIZE
from src.data import load_clean
from src.evaluate import forecast_test_period, summarize
from src.model import load_artifacts, predict
from src.sequences import chronological_split
from src.train import train


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


@pytest.fixture(scope="module")
def results(artifacts):
    predictions = forecast_test_period(load_clean(), *artifacts)
    return predictions, summarize(predictions).set_index(["Scope", "Model"])


def test_prediction_is_one_value_per_window_in_original_units(artifacts):
    values = load_clean()[TARGET_COL].to_numpy()[-20:]
    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW_SIZE)
    result = predict(*artifacts, windows)
    assert result.shape == (len(windows),)
    assert ((result > 2000) & (result < 7000)).all()


@pytest.mark.parametrize(
    "windows", [np.ones(WINDOW_SIZE), np.ones((1, WINDOW_SIZE - 1)), np.full((1, WINDOW_SIZE), np.nan)]
)
def test_predict_rejects_invalid_windows(artifacts, windows):
    with pytest.raises(ValueError):
        predict(*artifacts, windows)


def test_missing_and_corrupt_artifacts_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifacts(tmp_path)
    (tmp_path / MODEL_FILE).write_bytes(b"not a model")
    (tmp_path / SCALER_FILE).write_bytes((MODEL_DIR / SCALER_FILE).read_bytes())
    with pytest.raises(ValueError, match="Could not load model"):
        load_artifacts(tmp_path)


def test_all_forecasts_share_the_same_test_days(results):
    predictions, metrics = results
    assert len(predictions) == 858
    assert metrics.loc["all", "Days"].eq(858).all()
    assert metrics.loc["observed", "Days"].eq(635).all()
    # Baselines line up with the actual series: yesterday and the same day last week.
    actual = predictions["Actual"].to_numpy()
    np.testing.assert_allclose(predictions["Persistence"][1:], actual[:-1])
    np.testing.assert_allclose(predictions["Seasonal Naive"][7:], actual[:-7])


def test_evaluation_reproduces_original_and_committed_metrics(results):
    _, metrics = results
    original = metrics.loc[("all", "LSTM"), ["MAE", "RMSE", "MAPE"]].astype(float)
    np.testing.assert_allclose(original, [80.4997, 110.3350, 1.8347], rtol=1e-4)
    committed = pd.read_csv(REPORTS_DIR / "metrics.csv").set_index(["Scope", "Model"])
    pd.testing.assert_frame_equal(metrics, committed, rtol=1e-4)


def test_training_is_reproducible_and_ignores_the_test_period():
    values = 3000 + 500 * np.sin(np.arange(200) / 7)
    split = chronological_split(len(values))
    altered = values.copy()
    altered[split.val_end :] = 9999
    first, _, history = train(values, split, seed=1, epochs=2)
    second, _, _ = train(altered, split, seed=1, epochs=2)
    assert len(history["val_loss"]) == 2
    for a, b in zip(first.get_weights(), second.get_weights()):
        np.testing.assert_array_equal(a, b)
