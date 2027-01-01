"""Evaluate a saved model against naive baselines on the held-out test period.

Every forecaster is scored on identical target days, in two scopes:

* observed - the target and its whole lookback window were actually reported.
  This is the headline result.
* all      - every test day, including interpolated ones (the original method).

Usage: python -m src.evaluate [--model-dir DIR] [--output-dir DIR]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATE_COL, IMPUTED_COL, MODEL_DIR, REPORTS_DIR, TARGET_COL, WINDOW_SIZE
from src.data import load_clean
from src.metrics import naive_forecast, regression_metrics
from src.model import load_artifacts, predict
from src.sequences import fully_observed, make_sequences, target_indices
from src.split import chronological_split

FORECASTS = {
    "LSTM": "LSTM",
    "Persistence (1-day)": "Persistence",
    "Seasonal naive (7-day)": "Seasonal Naive",
}


def forecast_test_period(df: pd.DataFrame, model, scaler) -> pd.DataFrame:
    """One row per test day with the actual value and every forecast."""
    values = df[TARGET_COL].to_numpy()
    split = chronological_split(len(values))
    targets = target_indices(split.val_end, split.n, WINDOW_SIZE)
    windows, actual = make_sequences(values, targets, WINDOW_SIZE)
    return pd.DataFrame(
        {
            DATE_COL: df[DATE_COL].to_numpy()[targets],
            "Actual": actual,
            "LSTM": predict(model, scaler, windows[..., 0]),
            "Persistence": naive_forecast(values, targets, lag=1),
            "Seasonal Naive": naive_forecast(values, targets, lag=7),
            "Fully Observed": fully_observed(df[IMPUTED_COL].to_numpy(), targets, WINDOW_SIZE),
        }
    )


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    scopes = {"observed": predictions[predictions["Fully Observed"]], "all": predictions}
    return pd.DataFrame(
        [
            {"Scope": scope, "Days": len(rows), "Model": name}
            | regression_metrics(rows["Actual"].to_numpy(), rows[column].to_numpy())
            for scope, rows in scopes.items()
            for name, column in FORECASTS.items()
        ]
    )


def plot(predictions: pd.DataFrame, path: Path) -> None:
    observed = predictions[["Actual", "LSTM"]].where(predictions["Fully Observed"])
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(predictions[DATE_COL], observed["Actual"], label="Actual", linewidth=1.2)
    ax.plot(predictions[DATE_COL], observed["LSTM"], label="LSTM forecast", linewidth=1.2)
    ax.set(
        title="One-day-ahead forecasts, test period (days with fully observed history)",
        xlabel="Date",
        ylabel="Consumption (million units)",
    )
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--output-dir", type=Path, help="default: reports/, or the model directory for other models")
    args = parser.parse_args()
    shipped = args.model_dir.resolve() == MODEL_DIR
    output = args.output_dir or (REPORTS_DIR if shipped else args.model_dir)

    predictions = forecast_test_period(load_clean(), *load_artifacts(args.model_dir))
    metrics = summarize(predictions)
    print(f"Test period: {predictions[DATE_COL].min().date()} to {predictions[DATE_COL].max().date()}")
    print(metrics.round(2).to_string(index=False))

    plot(predictions, output / "figures" / "test_predictions.png")
    metrics.round(4).to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False, float_format="%.3f")
    print(f"Saved reports to {output}")


if __name__ == "__main__":
    main()
