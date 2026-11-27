# Application data

Both datasets use the same folder structure and panel columns. Electricity is
stored as CSV; M5 is stored as Parquet:

```text
data/
  prepare_application_data.py
  electricity/
    README.md
    data.csv
  m5/
    README.md
    data.parquet
    m5_feature_engineering.py
```

Each dataset starts with `unique_id`, `ds`, `y`: series identifier, time, and the
observed response in its original units. Additional columns contain the
available calendar inputs and, for M5, hierarchy information.

```python
import pandas as pd

electricity = pd.read_csv('data/electricity/data.csv', dtype={'unique_id': str},
                          float_precision='round_trip')
m5 = pd.read_parquet('data/m5/data.parquet')  # requires pyarrow
```

## Data format requirements

Each dataset resides in its own directory: electricity uses a UTF-8 `data.csv`
with a header row; M5 uses `data.parquet`. Neither file saves a dataframe index.
Both have these first three columns:

| Column | Requirement |
| --- | --- |
| `unique_id` | Nonmissing series identifier, read as a string. One identifier per series. |
| `ds` | Nonmissing time value. Electricity uses an integer half-hour index; M5 stores daily timestamps in Parquet. |
| `y` | Numeric response in original units. All historical observations must be finite; only genuinely unknown future responses may be missing. |

Rows must be ordered by `unique_id`, then `ds`. Each `(unique_id, ds)` pair must
be unique, with consecutive, equally spaced times within each series. All
series within a dataset must use the same frequency and time representation.
Zero is an observed value, not a missing-value code. Do not fill unknown future
sales with zeros or pass future rows with missing `y` to model fitting.

Additional columns may contain calendar inputs, predictors and hierarchy
metadata. Before fitting, explicitly choose the predictor columns and encode
categorical values as numeric features. Model X must be finite and have the
same column order in training and forecasting. Identifiers, dates and hierarchy
labels are not automatically included as regressors. In the electricity CSV,
`Consumption` and `Time` duplicate `y` and `ds` for compatibility; do not use
the response aliases as predictors.

Use only predictors known at the forecast origin or supplied for the future
horizon. Observed future temperature and future sales are excluded. Estimate
scaling, and rank selection from training data
only. Keep training responses and future predictor rows separate when calling
the forecasting models.

Electricity contains 5,520 half-hourly observations. Its `ds` is the supplied
zero-based half-hour index; actual calendar dates are not supplied. Original
column names are retained alongside the common panel keys so the paper runners
can construct the same 32 calendar/trend predictors. Observed temperature is
not a forecast predictor.

M5 contains 154 series at levels 1–9, each with 1,941 observed daily unit sales
and 28 additional rows of known future calendar information. The future `y`
values are missing. Hierarchy keys, calendar events and state SNAP indicators are
included directly in Parquet. Neither dataset is centered, scaled, differenced,
clipped or imputed. Fit scaling and rank checks on training observations at each
forecast origin.

To regenerate the datasets from the original inputs already available locally:

```sh
python -m data.prepare_application_data
```

The data-preparation script records checksums and preparation details under
`output/application_data/prepared_manifest.json`. Data remain outside the
Python package distributions.
