# Electricity demand

`data.csv` uses the same panel columns as `../m5/data.parquet`:
`unique_id`, `ds`, `y`, followed by the available original input columns.
It contains 5,520 half-hourly demand observations over 115 days.

`unique_id` is `electricity`; `ds` is the original zero-based `Time` index;
`y` is the unchanged `Consumption`. Actual calendar dates are not supplied.
The original columns are retained for compatibility: `Consumption`,
`Temperature`, `Time`, `DailySeasonality`, `WeeklySeasonality`, and
`WorkingDaySeasonality`. Thus `Consumption` and `Time` are aliases of `y` and
`ds`, rather than additional predictors.

The paper constructs six daily Fourier pairs, three weekly Fourier pairs, a
non-workday flag, twelve daily/non-workday interactions, and a trend from these
columns. `WorkingDaySeasonality >= 100` identifies non-workdays. Scaling and
rank checks use only each origin's training observations. Observed temperature
is not used for forecasting.

The rolling experiment uses days 98–113 (zero-based), a 28-day training window,
and a 48-step forecast horizon. Day 114 is a separate reference. The CSV retains
original response units and contains no fitted or standardized variables.

This is the only electricity data file included. No R object or separate
prepared Parquet copy is required. See the shared
[data format requirements](../README.md#data-format-requirements).
