"""Lightweight CPU inference that needs only NumPy and h5py.

Runs the forward pass of the trained network directly from the weights stored in the
``.keras`` file, so the application does not have to install or load TensorFlow.
Tests verify that the results match Keras.
"""

import io
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np

from src.config import MODEL_DIR, MODEL_FILE, SCALER_FILE, WINDOW_SIZE

LSTM_UNITS, DENSE_UNITS = 64, 32
WEIGHTS = {
    "layers/lstm/cell/vars/0": (1, 4 * LSTM_UNITS),
    "layers/lstm/cell/vars/1": (LSTM_UNITS, 4 * LSTM_UNITS),
    "layers/lstm/cell/vars/2": (4 * LSTM_UNITS,),
    "layers/dense/vars/0": (LSTM_UNITS, DENSE_UNITS),
    "layers/dense/vars/1": (DENSE_UNITS,),
    "layers/dense_1/vars/0": (DENSE_UNITS, 1),
    "layers/dense_1/vars/1": (1,),
}


def load_scaler_range(path: Path) -> tuple[float, float]:
    """Read the training minimum and maximum used for min-max scaling."""
    try:
        params = json.loads(Path(path).read_text())
        low, high = float(params["data_min"]), float(params["data_max"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid scaler file: {path}") from exc
    if not (np.isfinite([low, high]).all() and low < high):
        raise ValueError(f"Invalid scaler range in {path}: {low} to {high}")
    return low, high


def _load_weights(path: Path) -> list[np.ndarray]:
    try:
        with zipfile.ZipFile(path) as archive:
            content = io.BytesIO(archive.read("model.weights.h5"))
        with h5py.File(content, "r") as file:
            weights = [file[name][()] for name in WEIGHTS]
    except (zipfile.BadZipFile, KeyError, OSError) as exc:
        raise ValueError(f"Could not read model weights from {path}: {exc}") from exc
    for name, weight, shape in zip(WEIGHTS, weights, WEIGHTS.values()):
        if weight.shape != shape or not np.isfinite(weight).all():
            raise ValueError(f"Unexpected weights in {path}: {name} {weight.shape}")
        weight.setflags(write=False)
    return weights


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class Forecaster:
    """Trained model and scaler. Read-only after loading, so sessions can share it."""

    def __init__(self, model_dir: Path = MODEL_DIR):
        model_path, scaler_path = Path(model_dir) / MODEL_FILE, Path(model_dir) / SCALER_FILE
        for path in (model_path, scaler_path):
            if not path.is_file():
                raise FileNotFoundError(f"Model artifact not found: {path}")
        self._weights = _load_weights(model_path)
        self._low, self._high = load_scaler_range(scaler_path)

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """Map (samples, 14) past values in million units to one forecast per sample."""
        windows = np.asarray(windows, dtype=float)
        if windows.ndim != 2 or windows.shape[1] != WINDOW_SIZE:
            raise ValueError(f"Expected windows of shape (n, {WINDOW_SIZE}), got {windows.shape}")
        if not np.isfinite(windows).all():
            raise ValueError("Input windows must be finite")

        kernel, recurrent, bias, dense_w, dense_b, out_w, out_b = self._weights
        scaled = ((windows - self._low) / (self._high - self._low)).astype(np.float32)
        hidden = cell = np.zeros((len(windows), LSTM_UNITS), dtype=np.float32)
        for step in scaled.T:
            gates = step[:, None] @ kernel + hidden @ recurrent + bias
            input_gate, forget_gate, candidate, output_gate = np.split(gates, 4, axis=1)
            cell = _sigmoid(forget_gate) * cell + _sigmoid(input_gate) * np.tanh(candidate)
            hidden = _sigmoid(output_gate) * np.tanh(cell)
        dense = np.maximum(hidden @ dense_w + dense_b, 0)
        output = (dense @ out_w + out_b).ravel().astype(float)
        return output * (self._high - self._low) + self._low
