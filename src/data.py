"""Loading, validation and daily regularization of the consumption data.

Problems that would silently corrupt the series (unparseable dates, text in the
target column, conflicting duplicates) raise ``ValueError``. Values that are
merely absent are filled by interpolation and flagged in ``Is Imputed``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CLEAN_DATA_PATH, DATE_COL, IMPUTED_COL, RAW_DATA_PATH, TARGET_COL


def _read_csv(path: Path, required: list[str]) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path.name} is not a readable CSV file: {exc}") from exc
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    if df.empty:
        raise ValueError(f"{path.name} contains no rows")
    return df[required].copy()


def _parse_dates(raw: pd.Series) -> pd.Series:
    dates = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    bad = raw[dates.isna()]
    if not bad.empty:
        raise ValueError(f"{len(bad)} invalid date(s), e.g. {bad.head(3).tolist()}")
    return dates


def _parse_target(raw: pd.Series) -> pd.Series:
    values = pd.to_numeric(raw, errors="coerce").astype(float)
    bad = raw[(values.isna() & raw.notna()) | np.isinf(values) | (values <= 0)]
    if not bad.empty:
        raise ValueError(
            f"{len(bad)} non-numeric or non-positive consumption value(s), "
            f"e.g. {bad.head(3).tolist()}"
        )
    return values


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load and validate the raw dataset, sorted by date.

    Blank consumption values are kept as NaN. Rows repeating the same date and
    value are collapsed; the same date with different values is an error,
    because choosing one would be arbitrary.
    """
    df = _read_csv(path, [DATE_COL, TARGET_COL])
    df[DATE_COL] = _parse_dates(df[DATE_COL])
    df[TARGET_COL] = _parse_target(df[TARGET_COL])

    df = df.drop_duplicates()
    conflicts = df.loc[df[DATE_COL].duplicated(keep=False), DATE_COL].unique()
    if len(conflicts):
        raise ValueError(
            f"{len(conflicts)} date(s) have conflicting consumption values, "
            f"e.g. {pd.Timestamp(conflicts[0]).date()}"
        )
    return df.sort_values(DATE_COL).reset_index(drop=True)


def regularize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Put a validated series on a gap-free daily calendar.

    Gaps are linearly interpolated and flagged. Interpolation uses the value
    *after* a gap, so flagged rows are not real history: evaluation must exclude
    them. Leading or trailing blanks are trimmed, since there is nothing to
    interpolate towards.
    """
    series = df.set_index(DATE_COL)[TARGET_COL]
    first, last = series.first_valid_index(), series.last_valid_index()
    if first is None:
        raise ValueError("The series has no observed consumption values")
    calendar = pd.date_range(first, last, freq="D", name=DATE_COL)
    daily = series.reindex(calendar)
    return pd.DataFrame(
        {
            TARGET_COL: daily.interpolate(method="linear"),
            IMPUTED_COL: daily.isna(),
        }
    ).reset_index()


def load_clean(path: Path = CLEAN_DATA_PATH) -> pd.DataFrame:
    """Load the processed series and verify the guarantees the model relies on."""
    df = _read_csv(path, [DATE_COL, TARGET_COL, IMPUTED_COL])
    df[DATE_COL] = _parse_dates(df[DATE_COL])
    df[TARGET_COL] = _parse_target(df[TARGET_COL])
    if df[TARGET_COL].isna().any():
        raise ValueError("Processed data contains missing consumption values")
    if df[IMPUTED_COL].dtype != bool:
        raise ValueError(f"'{IMPUTED_COL}' must contain only True/False")
    if not (df[DATE_COL].diff().iloc[1:] == pd.Timedelta(days=1)).all():
        raise ValueError("Processed data must be sorted with exactly one row per day")
    return df
