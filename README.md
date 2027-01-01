# Power Demand Forecasting System

Forecasts India's total daily electricity consumption one day ahead with an LSTM neural
network, and presents the results in a Streamlit application. The project focuses on
leakage-free time-series validation and on an honest comparison with simple baselines.

![Forecast view of the application](docs/images/app-forecast.png)

## Contents

- [Key results](#key-results)
- [Problem and objectives](#problem-and-objectives)
- [Dataset](#dataset)
- [Method](#method)
- [Evaluation](#evaluation)
- [Application](#application)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Tests](#tests)
- [Deployment](#deployment)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Attribution and licensing](#attribution-and-licensing)

## Key results

Test period May 2022 to September 2024, 635 days with fully reported data:

| Model | MAE (MU) | RMSE (MU) | MAPE |
|---|---:|---:|---:|
| **LSTM** | **92.16** | **118.95** | **2.09%** |
| Persistence (yesterday's value) | 93.26 | 120.69 | 2.12% |
| Seasonal naive (value 7 days ago) | 169.68 | 219.10 | 3.85% |

- The LSTM's average error is 46% lower than the seasonal-naive baseline.
- It is **practically tied with persistence**. Past consumption alone gives the network little
  that yesterday's value does not already contain.

1 MU (million units) is 1 GWh.

## Problem and objectives

Electricity has to be generated when it is used, so planning depends on demand forecasts. This
project asks how well tomorrow's national consumption can be predicted from the previous two
weeks alone. Its objectives are to:

1. turn an irregular public dataset into a documented daily series;
2. train an LSTM without leaking future information;
3. measure it against simple baselines on the same held-out days;
4. make the results explorable in a lightweight application.

## Dataset

[India's Electricity Consumption Dataset](https://www.kaggle.com/datasets/aryankhurana1701/state-wise-electricity-consumption-in-india)
on Kaggle, scraped from daily reports of the grid operator POSOCO. The project uses the date
and the national total.

| | |
|---|---:|
| Period | 2013-01-06 to 2024-09-29 |
| Reported days | 3,701 |
| Calendar days | 4,285 |
| Interpolated days | 584 (13.6%) |
| Range of daily consumption | 2,461 to 5,461 MU |

Details and assumptions: [docs/data.md](docs/data.md).

## Method

```mermaid
flowchart LR
    A[Raw CSV] --> B[Validate]
    B --> C[Daily calendar,<br/>interpolate and flag gaps]
    C --> D[Chronological split<br/>70 / 10 / 20]
    D --> E[Min-max scaling<br/>fitted on training data]
    E --> F[14-day windows]
    F --> G[LSTM]
    G --> H[Evaluation against<br/>baselines]
    G --> I[Streamlit app]
```

**Preprocessing.** Invalid dates, non-numeric values and conflicting duplicates stop the pipeline
with an error. Missing days are linearly interpolated so that the series is regular, and every
interpolated day is flagged.

**Split.** Chronological, without shuffling:

| Partition | Days | Period |
|---|---:|---|
| Training | 2,999 | 2013-01-06 to 2021-03-23 |
| Validation | 428 | 2021-03-24 to 2022-05-25 |
| Test | 858 | 2022-05-26 to 2024-09-29 |

**Leakage prevention.**

- The scaler is fitted on the training partition only.
- Each input window ends the day before its target.
- Interpolation uses the value *after* a gap. The headline evaluation therefore keeps only days
  whose target and complete input window were reported.
- Automated tests fail if any of these rules is broken.

**Lookback window.** 7, 14, 30 and 60 days were compared on validation data with three seeds each.
14 days had the lowest average error (MAE 70.74, against 76.95 to 78.39 for the others).

**Architecture.** 19,009 parameters:

| Layer | Configuration |
|---|---|
| Input | 14 days × 1 feature |
| LSTM | 64 units |
| Dropout | 0.2 |
| Dense | 32 units, ReLU |
| Dense | 1 unit (next day's consumption) |

**Training.** Adam (learning rate 0.001), mean squared error, batch size 32, at most 100 epochs,
early stopping on validation loss with a patience of 10 epochs.

## Evaluation

- **MAE:** average absolute error.
- **RMSE:** like MAE, but large errors count more.
- **MAPE:** average error as a percentage of actual consumption.

On all 858 test days, including interpolated ones, the LSTM scores MAE 80.50, RMSE 110.34 and
MAPE 1.83%. Those figures look better only because interpolated days are easy to predict, and
persistence is slightly ahead there (MAE 78.78).

The full protocol, both sets of results and the retraining experiments are in
[docs/evaluation.md](docs/evaluation.md).

## Application

![Model performance view of the application](docs/images/app-performance.png)

- **Forecast:** choose any date from 20 January 2013 to 30 September 2024, the day after the
  dataset ends. The app shows the forecast, the actual value where one was reported, and the
  error. It warns when the date was used for training or when input days were interpolated.
- **Model performance:** metrics for all three models and the test period, with or without
  interpolated days.
- **Historical data:** the reported series, with gaps left visible.

For a chosen date, the app takes the 14 preceding days, scales them with the training range, runs
the network and converts the result back to million units. It does this with NumPy directly from
the trained `.keras` file, without TensorFlow. Tests confirm that the results match Keras.

**Technology:** Python, TensorFlow/Keras (training), scikit-learn, NumPy, pandas, h5py,
Streamlit, Altair, Matplotlib, pytest.

## Getting started

Requires Python 3.12, 3.13 or 3.14.

```bash
git clone https://github.com/safalyareddy/Power-Demand-Forecasting-LSTM.git
cd Power-Demand-Forecasting-LSTM
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The trained model and processed data are included.

## Reproducing the results

Training and evaluation need TensorFlow, which requires Python 3.12 or 3.13 here and has no
build for Intel Macs.

```bash
pip install -r requirements-train.txt
```

| Command | Purpose |
|---|---|
| `python -m src.evaluate` | Recompute the metrics and reports of the included model |
| `python -m src.train` | Train a new model into `models/candidate/` |
| `python -m src.evaluate --model-dir models/candidate` | Evaluate the new model |
| `python -m src.tune_window` | Repeat the lookback comparison (several minutes) |
| `python -m src.eda` | Recreate the exploratory plots |
| `python -m src.preprocess` | Rebuild the processed data; needs the [raw file](docs/data.md#source) |

The included model comes from an earlier training run without a fixed seed, so retraining gives a
different model. New runs are seeded and repeatable.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

70 tests cover data validation, splitting, leakage, scaling, windows, metrics, baselines, model
loading, NumPy inference and the application, including missing and damaged files.

## Deployment

The app is prepared for Streamlit Community Cloud: entry point `app.py`, dependencies in
`requirements.txt`, no secrets. With 12 open sessions it used 279 MB of memory. Steps,
measurements and risks are in [docs/deployment.md](docs/deployment.md).

## Repository structure

```text
├── app.py                    Streamlit application
├── data/cleaned_energy.csv   Processed daily series
├── docs/                     Data, evaluation and deployment notes, screenshots
├── models/final/             Trained model and scaling range
├── reports/                  Metrics, test predictions and figures
├── src/
│   ├── config.py             Paths and constants
│   ├── data.py               Loading, validation, daily regularization
│   ├── preprocess.py         Builds the processed data
│   ├── eda.py                Exploratory plots
│   ├── split.py              Chronological split
│   ├── sequences.py          Scaling and lookback windows
│   ├── metrics.py            Metrics and naive baselines
│   ├── model.py              Keras model definition and loading
│   ├── train.py              Training
│   ├── tune_window.py        Lookback comparison
│   ├── evaluate.py           Test-period evaluation
│   ├── inference.py          NumPy inference for the application
│   ├── forecasting.py        One-day-ahead forecast for a date
│   └── charts.py             Application charts
├── tests/                    Automated tests
├── requirements.txt          Application
├── requirements-train.txt    Adds training and evaluation
└── requirements-dev.txt      Adds tests
```

## Limitations

- The LSTM has no meaningful advantage over repeating yesterday's value.
- It knows only past consumption: no weather, holidays or explicit day of the week.
- It forecasts a single day ahead and gives no uncertainty range.
- Test demand rises above the highest training value, so the model has to extrapolate.
- 13.6% of the daily series is interpolated, including part of the training data.
- The data is historical and ends in September 2024. This is not a live forecasting service.

## Future improvements

- Add weather, holiday and weekday features, and check whether they beat persistence.
- Predict the change from the previous day instead of the level.
- Use rolling-origin evaluation over several test periods.
- Add prediction intervals and longer horizons.

## Attribution and licensing

- **Data:** Aryan Khurana, *India's Electricity Consumption Dataset*, Kaggle, from POSOCO reports,
  listed as [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  `data/cleaned_energy.csv` is an adaptation: the national total, on a daily calendar with
  interpolated gaps.
- **Model:** trained for this project from that data.
- **Code:** no licence has been chosen yet.
