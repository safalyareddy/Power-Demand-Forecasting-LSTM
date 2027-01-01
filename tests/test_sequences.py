import numpy as np
import pytest

from src.config import MODEL_DIR, SCALER_FILE, TARGET_COL
from src.data import load_clean
from src.sequences import (
    fit_scaler,
    fully_observed,
    load_scaler,
    make_sequences,
    save_scaler,
    scale,
    target_indices,
    unscale,
)
from src.split import chronological_split


def test_split_is_chronological_and_complete():
    assert chronological_split(100) == (70, 80, 100)
    # int(4285 * 0.8) is 3428; the shipped model was evaluated from 3427.
    assert chronological_split(4285) == (2999, 3427, 4285)


@pytest.mark.parametrize("args", [(5,), (100, 0.9, 0.1), (100, 0, 0.1)])
def test_split_rejects_unusable_input(args):
    with pytest.raises(ValueError):
        chronological_split(*args)


def test_scaler_ignores_validation_and_test_values():
    values = np.arange(1.0, 101.0)
    split = chronological_split(len(values))
    scaler = fit_scaler(values, split)
    altered = values.copy()
    altered[split.train_end :] *= 1000
    assert fit_scaler(altered, split).data_max_ == scaler.data_max_ == 70
    assert scale(scaler, values).max() > 1  # later values may exceed the training range


def test_shipped_scaler_was_fitted_on_training_data_only():
    values = load_clean()[TARGET_COL].to_numpy()
    expected = fit_scaler(values, chronological_split(len(values)))
    shipped = load_scaler(MODEL_DIR / SCALER_FILE)
    np.testing.assert_allclose(shipped.data_min_, expected.data_min_)
    np.testing.assert_allclose(shipped.data_max_, expected.data_max_)
    assert expected.data_max_[0] < values.max()


def test_inverse_scaling_round_trip_through_file(tmp_path):
    values = np.array([2500.0, 3000.0, 5500.0])
    scaler = fit_scaler(np.linspace(2400, 4100, 100), chronological_split(100))
    save_scaler(scaler, tmp_path / "scaler.json")
    loaded = load_scaler(tmp_path / "scaler.json")
    np.testing.assert_allclose(unscale(loaded, scale(scaler, values)), values)


@pytest.mark.parametrize("text", ["", "{}", "[1]", '{"data_min": 5, "data_max": 5}'])
def test_corrupt_scaler_raises(tmp_path, text):
    path = tmp_path / "scaler.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="Invalid scaler"):
        load_scaler(path)


def test_sequences_align_target_with_the_day_after_the_window():
    x, y = make_sequences(np.arange(10), target_indices(0, 10, 3), 3)
    assert x.shape == (7, 3, 1)
    np.testing.assert_array_equal(x[0, :, 0], [0, 1, 2])
    np.testing.assert_array_equal(y, np.arange(3, 10))


def test_inputs_never_contain_the_target_or_later_values():
    series = np.arange(50)  # the value is the position, so leakage is visible
    targets = target_indices(40, 50, 14)
    x, y = make_sequences(series, targets, 14)
    assert len(y) == 10  # lookback reaches into the past, so no target is lost
    assert (x[..., 0].max(axis=1) == targets - 1).all()


def test_sequence_edge_cases_raise():
    with pytest.raises(ValueError, match="No targets"):
        target_indices(0, 14, 14)
    for targets in ([2], [10], []):
        with pytest.raises(ValueError):
            make_sequences(np.arange(10), np.array(targets, dtype=int), 3)


def test_fully_observed_excludes_windows_and_targets_touching_imputed_days():
    imputed = np.zeros(10, dtype=bool)
    imputed[4] = True
    targets = target_indices(0, 10, 2)
    assert targets[fully_observed(imputed, targets, 2)].tolist() == [2, 3, 7, 8, 9]
