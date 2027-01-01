import numpy as np
import pandas as pd
import pytest

from src.config import DATE_COL, IMPUTED_COL, TARGET_COL
from src.data import load_clean, load_raw, regularize_daily


def write_csv(path, rows, columns=(DATE_COL, TARGET_COL)):
    pd.DataFrame(rows, columns=list(columns)).to_csv(path, index=False)
    return path


def test_committed_dataset_has_documented_shape():
    df = load_clean()
    assert len(df) == 4285
    assert df[IMPUTED_COL].sum() == 584
    assert str(df[DATE_COL].iloc[0].date()) == "2013-01-06"
    assert str(df[DATE_COL].iloc[-1].date()) == "2024-09-29"


def test_load_raw_sorts_and_keeps_every_valid_row(tmp_path):
    path = write_csv(tmp_path / "raw.csv", [("2024-01-03", 30), ("2024-01-01", 10), ("2024-01-02", None)])
    df = load_raw(path)
    assert df[DATE_COL].is_monotonic_increasing
    np.testing.assert_array_equal(df[TARGET_COL], [10, np.nan, 30])


def test_exact_duplicates_collapse_but_conflicts_raise(tmp_path):
    same = write_csv(tmp_path / "same.csv", [("2024-01-01", 10), ("2024-01-01", 10)])
    assert len(load_raw(same)) == 1
    conflict = write_csv(tmp_path / "conflict.csv", [("2024-01-01", 10), ("2024-01-01", 11)])
    with pytest.raises(ValueError, match="conflicting"):
        load_raw(conflict)


@pytest.mark.parametrize("date", ["not-a-date", "2024-02-30", "01/02/2024", None])
def test_invalid_dates_raise(tmp_path, date):
    path = write_csv(tmp_path / "raw.csv", [("2024-01-01", 10), (date, 11)])
    with pytest.raises(ValueError, match="invalid date"):
        load_raw(path)


@pytest.mark.parametrize("value", ["abc", "inf", -5, 0])
def test_invalid_consumption_raises(tmp_path, value):
    path = write_csv(tmp_path / "raw.csv", [("2024-01-01", 10), ("2024-01-02", value)])
    with pytest.raises(ValueError, match="consumption"):
        load_raw(path)


def test_missing_empty_and_incomplete_files_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path / "absent.csv")
    empty = tmp_path / "empty.csv"
    empty.touch()
    with pytest.raises(ValueError, match="not a readable CSV"):
        load_raw(empty)
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw(write_csv(tmp_path / "cols.csv", [("2024-01-01",)], [DATE_COL]))


def test_regularize_interpolates_and_flags_absent_and_blank_days():
    raw = pd.DataFrame(
        {
            DATE_COL: pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-04", "2024-01-05"]),
            TARGET_COL: [10.0, 20.0, np.nan, 40.0],
        }
    )
    df = regularize_daily(raw)
    np.testing.assert_allclose(df[TARGET_COL], [10, 15, 20, 30, 40])
    assert df[IMPUTED_COL].tolist() == [False, True, False, True, False]


def test_regularize_trims_edges_instead_of_inventing_values():
    raw = pd.DataFrame(
        {DATE_COL: pd.date_range("2024-01-01", periods=4), TARGET_COL: [np.nan, 1.0, 2.0, np.nan]}
    )
    assert regularize_daily(raw)[TARGET_COL].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="no observed"):
        regularize_daily(raw.assign(**{TARGET_COL: np.nan}))


@pytest.mark.parametrize("dates", [["2024-01-01", "2024-01-03"], ["2024-01-02", "2024-01-01"]])
def test_load_clean_rejects_gaps_and_disorder(tmp_path, dates):
    rows = [(date, 10, False) for date in dates]
    path = write_csv(tmp_path / "clean.csv", rows, [DATE_COL, TARGET_COL, IMPUTED_COL])
    with pytest.raises(ValueError, match="one row per day"):
        load_clean(path)
