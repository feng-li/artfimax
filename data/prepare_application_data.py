"""Prepare electricity CSV and M5 levels 1--9 Parquet panels.

Run from the repository root: python -m data.prepare_application_data
Regeneration needs the original local inputs; these are not in the data bundle.
No model fitting or full-sample scaling is done.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {1: 1, 2: 3, 3: 10, 4: 3, 5: 7, 6: 9, 7: 21, 8: 30, 9: 70}
LEVELS = {1: [], 2: ['state_id'], 3: ['store_id'], 4: ['cat_id'],
          5: ['dept_id'], 6: ['state_id', 'cat_id'], 7: ['state_id', 'dept_id'],
          8: ['store_id', 'cat_id'], 9: ['store_id', 'dept_id']}
LABELS = {1: 'All sales', 2: 'State', 3: 'Store', 4: 'Category',
          5: 'Department', 6: 'State x category', 7: 'State x department',
          8: 'Store x category', 9: 'Store x department'}


def electricity_panel(data):
    """Standard panel columns plus the unchanged original electricity columns.

    Time is the supplied half-hour index, not an invented calendar timestamp.
    The original column names are retained for the existing experiment runners.
    """
    t = np.asarray(data['Time'], dtype=float)
    if not np.array_equal(t, np.arange(len(t))):
        raise ValueError('Electricity Time must be consecutive, starting at zero.')
    columns = ['Consumption', 'Temperature', 'Time', 'DailySeasonality',
               'WeeklySeasonality', 'WorkingDaySeasonality']
    frame = pd.DataFrame({name: data[name] for name in columns if name in data.dtype.names})
    frame.insert(0, 'y', np.asarray(data['Consumption'], dtype=float))
    frame.insert(0, 'ds', t.astype(np.int64))
    frame.insert(0, 'unique_id', 'electricity')
    if not np.isfinite(frame.drop(columns='unique_id').to_numpy()).all():
        raise ValueError('Electricity observations and predictors must be finite.')
    return frame


def hierarchy_groups(sales):
    """Yield the paper's series IDs and row positions for hierarchy levels 1–9."""
    for level, columns in LEVELS.items():
        if not columns:
            yield level, 'L01_total', np.arange(len(sales))
            continue
        for key, indices in sales.groupby(columns, observed=True, sort=True).indices.items():
            members = key if isinstance(key, tuple) else (key,)
            yield level, f'L{level:02d}_' + '_'.join(map(str, members)), indices


def m5_panels(sales, calendar, *, progress=True):
    """Sum original unit counts, retaining the paper's exact series identifiers."""
    columns = sorted((c for c in sales if c.startswith('d_')), key=lambda c: int(c[2:]))
    if not columns or columns != [f'd_{i}' for i in range(1, len(columns)+1)]:
        raise ValueError('M5 sales days must be consecutive, starting at d_1.')
    if sales.duplicated(['store_id', 'item_id']).any():
        raise ValueError('M5 must have one source row per item and store.')
    calendar = calendar.copy()
    calendar['number'] = calendar.d.str[2:].astype(int)
    calendar = calendar.sort_values('number').reset_index(drop=True)
    if not np.array_equal(calendar.number, np.arange(1, len(calendar)+1)):
        raise ValueError('M5 calendar days must be unique and consecutive.')
    if len(calendar) < len(columns):
        raise ValueError('M5 calendar does not cover all sales days.')
    values = sales[columns].to_numpy()
    if (not np.isfinite(values).all() or np.any(values < 0)
            or not np.equal(values, np.floor(values)).all()):
        raise ValueError('M5 sales must be finite nonnegative unit counts.')
    values = values.astype(np.int64)
    dates = pd.to_datetime(calendar.date.iloc[:len(columns)]).to_numpy()
    if not np.array_equal(np.diff(dates), np.full(len(dates)-1, np.timedelta64(1, 'D'))):
        raise ValueError('M5 dates must be consecutive daily observations.')
    panels, metadata = [], []
    for level, name, indices in tqdm(hierarchy_groups(sales),
                                    desc='Aggregate M5 levels 1--9', disable=not progress):
        members = sales.iloc[indices]
        panels.append(pd.DataFrame(dict(unique_id=name, ds=dates, d=columns,
                                        y=values[indices].sum(axis=0))))
        row = dict(unique_id=name, level=level, aggregation=LABELS[level],
                   states=','.join(sorted(map(str, members.state_id.unique()))),
                   stores=int(members.store_id.nunique()),
                   products=int(members.item_id.nunique()), member_rows=len(indices))
        row.update({key: str(members[key].iloc[0]) if key in LEVELS[level] else ''
                    for key in ['state_id', 'store_id', 'cat_id', 'dept_id']})
        metadata.append(row)
    panel, metadata = pd.concat(panels, ignore_index=True), pd.DataFrame(metadata)
    total = values.sum(axis=0)
    for level in COUNTS:
        selected = panel[panel.unique_id.isin(metadata.loc[metadata.level == level, 'unique_id'])]
        np.testing.assert_array_equal(selected.groupby('ds', sort=True).y.sum(), total)
    if panel.duplicated(['unique_id', 'ds']).any():
        raise ValueError('Duplicate prepared series/date observations.')
    return panel, metadata


def file_info(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def prepared_m5_panel(panel, metadata, calendar):
    """Join explicit hierarchy and raw calendar fields, including future dates.

    Future responses remain missing; no realized future sales are fabricated.
    Calendar columns are forecast-known inputs, not fitted transformations.
    """
    calendar = calendar.copy()
    calendar['ds'] = pd.to_datetime(calendar.pop('date'))
    keys = metadata[['unique_id']].merge(calendar, how='cross')
    result = keys.merge(panel[['unique_id', 'ds', 'y']], on=['unique_id', 'ds'],
                        how='left', validate='one_to_one')
    result = result.merge(metadata, on='unique_id', how='left', validate='many_to_one')
    columns = ['unique_id', 'ds', 'y']
    return result[columns+[c for c in result if c not in columns]].sort_values(
        ['unique_id', 'ds'], ignore_index=True)


def main():
    data_dir = ROOT/'data'
    electricity_source = data_dir/'electricity.csv'
    if not electricity_source.exists():
        electricity_source = data_dir/'electricity/data.csv'
    electricity = np.genfromtxt(electricity_source, delimiter=',', names=True)
    prepared_electricity = electricity_panel(electricity)
    (data_dir/'electricity').mkdir(exist_ok=True)
    prepared_electricity.to_csv(data_dir/'electricity/data.csv', index=False, float_format='%.17g')
    sales = pd.read_parquet(data_dir/'m5/sales_train_evaluation.parquet')
    calendar = pd.read_parquet(data_dir/'m5/calendar.parquet')
    panel, metadata = m5_panels(sales, calendar)
    if metadata.groupby('level').size().to_dict() != COUNTS:
        raise ValueError('The full M5 source must yield exactly 154 series at levels 1--9.')
    prepared_m5 = prepared_m5_panel(panel, metadata, calendar)
    prepared_m5.to_parquet(data_dir/'m5/data.parquet', engine='pyarrow', index=False)
    inputs = ['m5/sales_train_evaluation.parquet', 'm5/calendar.parquet']
    outputs = ['electricity/data.csv', 'm5/data.parquet']
    manifest = dict(
        command='python -m data.prepare_application_data',
        versions={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'pyarrow']},
        source_files={name: file_info(data_dir/name) for name in inputs},
        prepared_files={name: file_info(data_dir/name) for name in outputs},
        preparation_script=file_info(Path(__file__)),
        electricity=dict(series=1, observations=len(prepared_electricity),
            frequency='half-hourly', time_column='Time', response_column='Consumption',
            time_index='Original zero-based half-hour index; no calendar dates supplied',
            horizon=48, training_window=1344, evaluation_days=list(range(98, 114)),
            final_reference_day=114, predictors='32 calendar/trend terms constructed by the paper runners',
            temperature_used=False),
        m5=dict(series=len(metadata), series_by_level=COUNTS, observations=len(panel),
            rows_with_future_calendar=len(prepared_m5),
            days_per_series=int(panel.groupby('unique_id').size().iloc[0]),
            start=str(panel.ds.min().date()), end=str(panel.ds.max().date()),
            frequency='daily', horizon=28, training_window=1095,
            rolling_origins=list(range(1549, 1913, 28)), final_reference_origin=1913,
            future_calendar_rows=int(len(calendar)-panel.d.nunique()),
            features='Raw calendar/events/SNAP and hierarchy columns in data.parquet'),
        transformations='Original response units; no centering, scaling, differencing, imputation or clipping. '
                        'Rank screening and scaling must be fitted at each training origin.')
    out = ROOT/'output/application_data'
    out.mkdir(exist_ok=True, parents=True)
    (out/'prepared_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    print(f'Electricity CSV: {len(prepared_electricity):,} observed rows.')
    print(f'M5 Parquet: {len(metadata)} series, {len(panel):,} observed rows and '
          f'{len(prepared_m5)-len(panel):,} future calendar rows; all nine level totals verified.')


if __name__ == '__main__':
    main()
