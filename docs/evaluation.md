# Evaluation

All figures come from `python -m src.evaluate` and `python -m src.tune_window`. Errors
are in million units (MU) per day; average consumption is about 3,500 MU.

## Protocol

- **Task:** forecast one day ahead from the previous 14 days.
- **Split:** chronological, 70 / 10 / 20%.

| Partition | Days | Period | Interpolated |
|---|---:|---|---:|
| Train | 2,999 | 2013-01-06 to 2021-03-23 | 426 |
| Validation | 428 | 2021-03-24 to 2022-05-25 | 12 |
| Test | 858 | 2022-05-26 to 2024-09-29 | 146 |

- **Scaling:** min-max, fitted on the training partition only.
- **Headline scope:** test days where the target and all 14 input days were reported
  (635 of 858). Interpolated values are computed from later values, so including
  them leaks information and rewards any model that follows a straight line.
- **Baselines:** yesterday's value (persistence) and the value seven days earlier
  (seasonal naive), scored on the same days as the LSTM.

MAE is the average absolute error, RMSE penalizes large errors more, and MAPE is the
average error as a percentage of actual consumption. Lower is better for all three.

## Results for the shipped model

Fully observed days (635):

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| **LSTM** | **92.16** | **118.95** | **2.09%** |
| Persistence (1-day) | 93.26 | 120.69 | 2.12% |
| Seasonal naive (7-day) | 169.68 | 219.10 | 3.85% |

All test days, including interpolated ones (858), as originally reported:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| LSTM | 80.50 | 110.34 | 1.83% |
| **Persistence (1-day)** | **78.78** | **109.35** | **1.80%** |
| Seasonal naive (7-day) | 161.57 | 221.47 | 3.70% |

## Interpretation

- The originally reported 80.50 / 110.34 / 1.83% is reproducible, but it is helped by
  146 interpolated test days.
- The LSTM's error is about 46% below the seasonal-naive baseline. That baseline is weak
  here, because the series has strong day-to-day persistence.
- **Against persistence the LSTM has no meaningful advantage**: 1.2% lower MAE on
  observed days, and slightly worse on all days. The difference is smaller than the
  variation between training runs.

## Retraining

The shipped weights come from the original, unseeded training run and cannot be
recreated exactly. `python -m src.train` is seeded and repeatable on the same machine and
library versions. Seed 42 gives an MAE of 103.80 on observed test days, worse than
persistence. The shipped model was kept: this project verifies it rather than searching
for a seed with better test results.

Training only on fully observed windows was also tried, with four seeds. Validation MAE
was 75 to 99, against 72.65 for the shipped model, so that change was not adopted.

## Lookback window

The original tuning script ranked windows by *test* error. It now uses validation data
only, with three seeds per window and the same 296 validation days for each:

| Window | Mean validation MAE | Std. dev. |
|---:|---:|---:|
| 7 | 78.20 | 7.61 |
| **14** | **70.74** | **0.75** |
| 30 | 78.39 | 6.82 |
| 60 | 76.95 | 4.07 |

This supports 14 days, although three seeds is a small sample.

## Limitations

- The model only sees past consumption: no weather, holidays or explicit weekday.
- Test demand reaches 5,461 MU while training data stops at 4,140 MU, so the model
  extrapolates beyond its scaling range.
- The test period was already used for window selection in the original project, so it
  is not a perfectly untouched holdout.
- 13.6% of the series is interpolated, including 426 training days.
