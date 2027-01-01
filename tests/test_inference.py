import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_DIR, MODEL_FILE, REPORTS_DIR, ROOT, SCALER_FILE, TARGET_COL, WINDOW_SIZE
from src.data import load_clean
from src.inference import Forecaster


@pytest.fixture(scope="module")
def forecaster():
    return Forecaster()


@pytest.fixture(scope="module")
def windows():
    values = load_clean()[TARGET_COL].to_numpy()
    return np.lib.stride_tricks.sliding_window_view(values, WINDOW_SIZE)


def test_matches_keras_on_every_window(forecaster, windows):
    pytest.importorskip("tensorflow")
    from src.model import load_artifacts, predict

    np.testing.assert_allclose(forecaster.predict(windows), predict(*load_artifacts(), windows), atol=0.05)


def test_matches_committed_evaluation(forecaster, windows):
    expected = pd.read_csv(REPORTS_DIR / "test_predictions.csv")["LSTM"]
    # The last window forecasts the day after the data ends, which has no report row.
    np.testing.assert_allclose(forecaster.predict(windows[:-1])[-len(expected) :], expected, atol=0.05)


def test_shared_forecaster_is_read_only_and_thread_safe(forecaster, windows):
    expected = forecaster.predict(windows[:200])
    with ThreadPoolExecutor(8) as pool:
        single = list(pool.map(lambda i: forecaster.predict(windows[i : i + 1])[0], range(200)))
    np.testing.assert_allclose(single, expected, atol=0.05)
    with pytest.raises(ValueError, match="read-only"):
        forecaster._weights[0][0] = 0


@pytest.mark.parametrize(
    "bad", [np.ones(WINDOW_SIZE), np.ones((1, WINDOW_SIZE - 1)), np.full((1, WINDOW_SIZE), np.nan)]
)
def test_invalid_windows_raise(forecaster, bad):
    with pytest.raises(ValueError):
        forecaster.predict(bad)


def test_missing_and_corrupt_artifacts_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        Forecaster(tmp_path)
    (tmp_path / SCALER_FILE).write_bytes((MODEL_DIR / SCALER_FILE).read_bytes())
    content = (MODEL_DIR / MODEL_FILE).read_bytes()
    for damaged in (b"", b"not a model", content[: len(content) // 2]):
        (tmp_path / MODEL_FILE).write_bytes(damaged)
        with pytest.raises(ValueError, match="Could not read model weights"):
            Forecaster(tmp_path)


def test_application_does_not_import_training_libraries():
    code = (
        "import sys, runpy; runpy.run_path('app.py');"
        "print([m for m in ('tensorflow', 'keras', 'sklearn', 'matplotlib') if m in sys.modules])"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
