"""LSTM definition, artifact loading and prediction."""

from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler

from src.config import MODEL_DIR, MODEL_FILE, SCALER_FILE, WINDOW_SIZE
from src.sequences import load_scaler, scale, unscale


def build_model(window: int = WINDOW_SIZE):
    import keras

    model = keras.Sequential(
        [
            keras.Input(shape=(window, 1)),
            keras.layers.LSTM(64),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def load_artifacts(model_dir: Path = MODEL_DIR):
    """Load the model and its scaler, checking that the input shape is as expected."""
    import keras

    model_path, scaler_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / SCALER_FILE
    for path in (model_path, scaler_path):
        if not path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {path}")
    try:
        model = keras.models.load_model(model_path, compile=False)
    except Exception as exc:  # Keras raises several types for damaged archives
        raise ValueError(f"Could not load model {model_path}: {exc}") from exc
    if model.input_shape != (None, WINDOW_SIZE, 1) or model.output_shape != (None, 1):
        raise ValueError(f"Unexpected model shape {model.input_shape} -> {model.output_shape}")
    return model, load_scaler(scaler_path)


def predict(model, scaler: MinMaxScaler, windows: np.ndarray) -> np.ndarray:
    """Forecast the day after each window.

    ``windows`` has shape (samples, window) in million units; the result is 1-D in
    the same unit.
    """
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 2 or windows.shape[1] != model.input_shape[1]:
        raise ValueError(f"Expected windows of shape (n, {model.input_shape[1]}), got {windows.shape}")
    if not np.isfinite(windows).all():
        raise ValueError("Input windows must be finite")
    scaled = scale(scaler, windows).reshape(*windows.shape, 1)
    return unscale(scaler, model.predict(scaled, verbose=0))
