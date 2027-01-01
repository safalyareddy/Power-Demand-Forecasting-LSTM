# Data

## Source

[India's Electricity Consumption Dataset](https://www.kaggle.com/datasets/aryankhurana1701/state-wise-electricity-consumption-in-india)
by Aryan Khurana on Kaggle, scraped from daily reports of POSOCO, India's grid
operator. Kaggle lists the licence as CC BY-SA 4.0 (the description text says
CC BY 4.0). `data/cleaned_energy.csv` is derived from it and carries the same terms.

The raw file (760 KB) is not committed. To rebuild the processed file, download it
to `data/dataset/Indias_Electricity_Consumption_Dataset.csv` and run:

```bash
python -m src.preprocess
```

The script warns if the raw file's SHA-256 differs from the version used here.

## Processed file

`data/cleaned_energy.csv`: one row per day, 2013-01-06 to 2024-09-29.

| Column | Meaning |
|---|---|
| `Dates` | Calendar day |
| `Total Consumption` | All-India consumption, million units (1 MU = 1 GWh) |
| `Is Imputed` | `True` if the value was interpolated rather than reported |

## The daily series is not fully observed

| | Days |
|---|---:|
| Rows in the raw file | 3,707 |
| of which total consumption is blank (2023-04-24 to 2023-04-29) | 6 |
| Observed values | 3,701 |
| Calendar days in the period | 4,285 |
| **Interpolated days** | **584 (13.6%)** |

There are 78 gaps. The longest run for 183, 112 and 63 days, starting January 2013,
December 2022 and December 2014. The 112-day gap falls in the test period.

## Assumptions and rules

- **Gaps** are filled by linear interpolation. This uses the first value *after* the
  gap, so interpolated days contain future information and are easier to predict than
  real ones. They are flagged and excluded from the headline evaluation.
- **Blank totals** are treated as gaps. They are not rebuilt from the state columns,
  because in this file the states often do not sum exactly to the total.
- **Exact duplicate rows** are collapsed. The same date with two different values is
  an error. The current file has neither.
- **Unparseable dates, text or non-positive values** stop processing with an error;
  no row is silently dropped.
- **Large daily moves** (up to 13%) are kept. There is no evidence that they are errors.
