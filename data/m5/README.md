# M5 levels 1–9

`data.parquet` uses the same panel columns as `../electricity/data.csv`:
`unique_id`, `ds`, `y`, followed by available input and series-information
columns. The response is original daily unit sales, summed over the members of
each aggregation. No scaling or missing-sales imputation is applied.

Load it with `pd.read_parquet('data/m5/data.parquet')` (requires `pyarrow`).
The `ds` column contains daily timestamps.

| Level | Aggregation | Series |
| --- | --- | ---: |
| 1 | All sales | 1 |
| 2 | State | 3 |
| 3 | Store | 10 |
| 4 | Category | 3 |
| 5 | Department | 7 |
| 6 | State × category | 9 |
| 7 | State × department | 21 |
| 8 | Store × category | 30 |
| 9 | Store × department | 70 |
| | Total | 154 |

Each series has 1,941 observed sales from 29 January 2011 through 22 May 2016
(`d_1`–`d_1941`), plus 28 calendar rows through 19 June 2016 with missing `y`.
There are 298,914 observed rows and 4,312 future-calendar rows in total.

Identifiers such as `L01_total` and `L09_CA_1_FOODS_1` match the saved paper
forecasts. Hierarchy columns include `level`, `aggregation`, `states`,
`state_id`, `store_id`, `cat_id` and `dept_id`, plus membership counts. Blank
grouping keys identify dimensions not used as grouping keys at that level.
`states` lists contributing states separated by commas.

Calendar columns include the original day/week identifiers, weekday, month,
year, event names/types and `snap_CA`, `snap_TX`, `snap_WI`. For a state-specific
series, use the SNAP calendar for its contributing state; national aggregates
use separate indicators for all contributing states. These inputs are known
for the forecast period. The M5 experiment uses `aggregate_calendar_design` from
`data/m5/m5_feature_engineering.py` to form and scale these predictors separately
at each origin.

Levels 10–12 and the original source files are not bundled. See the shared
[data format requirements](../README.md#data-format-requirements) for loading,
predictor encoding and missing-value conventions.
