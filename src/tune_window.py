"""Compare lookback windows using validation data only.

Each window is trained with several seeds and scored on the same validation days:
those fully observed for the longest window. The test period is not touched.

Usage: python -m src.tune_window [--windows 7 14 30 60] [--seeds 0 1 2] [--jobs 4]
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd

from src.config import IMPUTED_COL, REPORTS_DIR, TARGET_COL
from src.data import load_clean
from src.sequences import fully_observed, make_sequences, target_indices
from src.split import chronological_split


def _run(job: tuple[int, int, int]) -> dict:
    window, seed, longest = job
    from src.metrics import regression_metrics
    from src.model import predict
    from src.train import train

    df = load_clean()
    values = df[TARGET_COL].to_numpy()
    split = chronological_split(len(values))
    targets = target_indices(split.train_end, split.val_end, longest)
    targets = targets[fully_observed(df[IMPUTED_COL].to_numpy(), targets, longest)]

    model, scaler, history = train(values, split, window=window, seed=seed)
    windows, actual = make_sequences(values, targets, window)
    scores = regression_metrics(actual, predict(model, scaler, windows[..., 0]))
    return {"Window": window, "Seed": seed, "Days": len(targets), "Epochs": len(history["loss"])} | scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--windows", type=int, nargs="+", default=[7, 14, 30, 60])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()

    # Spawned workers each use one thread, so jobs do not compete for cores.
    os.environ.update(TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1", OMP_NUM_THREADS="1")
    jobs = [(window, seed, max(args.windows)) for window in args.windows for seed in args.seeds]
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        results = pd.DataFrame(pool.map(_run, jobs))

    REPORTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(REPORTS_DIR / "window_validation.csv", index=False)
    summary = results.groupby("Window")[["MAE", "RMSE", "MAPE"]].agg(["mean", "std"])
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
