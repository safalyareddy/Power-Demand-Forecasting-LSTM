"""Exploratory plots of the observed (non-interpolated) data.

Usage: python -m src.eda
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import DATE_COL, FIGURES_DIR, IMPUTED_COL, TARGET_COL
from src.data import load_clean

YLABEL = "Consumption (million units)"


def _save(ax, title: str, xlabel: str, name: str) -> None:
    ax.set(title=title, xlabel=xlabel, ylabel=YLABEL)
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES_DIR / name, dpi=120)
    plt.close(ax.figure)
    print(f"Saved {FIGURES_DIR / name}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    # Masking (not dropping) interpolated days leaves visible breaks in the line.
    observed = df.set_index(DATE_COL)[TARGET_COL].mask(df[IMPUTED_COL].to_numpy())
    print(observed.describe().round(1).to_string())

    _, ax = plt.subplots(figsize=(13, 5))
    ax.plot(observed.index, observed, linewidth=0.8)
    _save(ax, "Daily electricity consumption, India (gaps = not reported)", "Date", "full_time_series.png")

    _, ax = plt.subplots(figsize=(9, 5))
    monthly = observed.groupby(observed.index.month).mean()
    ax.plot(monthly.index, monthly, marker="o")
    ax.set_xticks(range(1, 13))
    _save(ax, "Average daily consumption by month", "Month", "monthly_average.png")

    _, ax = plt.subplots(figsize=(9, 5))
    weekday = observed.groupby(observed.index.day_of_week).mean()
    ax.plot(weekday.index, weekday, marker="o")
    ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    _save(ax, "Average daily consumption by weekday", "Weekday", "weekday_average.png")


if __name__ == "__main__":
    main()
