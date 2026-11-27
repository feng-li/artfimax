"""Refit the five forecasting methods in the M5 application (Figure 3)."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from statsforecast.arima import predict_arima
from statsforecast.models import AutoARIMA
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from artfimax import ARTFIMAX
from artfimax.conditional import fit_conditional
from artfimax.forecast import forecast_component
from artfimax.scoring import forecast_scores
from artfimax.selection import select_order
from data.m5 import m5_feature_engineering as calendar_features

ROOT = Path(__file__).resolve().parents[1]
WINDOW, HORIZON = 1095, 28
ORIGINS = range(1549, 1913, HORIZON)
LEVEL_COUNTS = {1: 1, 2: 3, 3: 10, 4: 3, 5: 7, 6: 9, 7: 21, 8: 30, 9: 70}
METHODS = ('AutoARIMA', 'AutoARTFIMA', 'AutoARTFIMA-X', 'ARIMA-X', 'ARTFIMA-X')
FIT = dict(s=7, L=WINDOW, burn=56, lambda_ref=1/7, n_starts=3, maxiter=1000,
           seed=19, d_bounds=(-2., 2.), lambda_bounds=(1e-5, 5.))
SEARCH = dict(max_p=2, max_q=2, max_P=1, max_Q=1, nmodels=30,
              stepwise=True, criterion='aic', likelihood='conditional')


def fit_forecast(method, y, design, future):
    """Return a Gaussian mean and standard deviation on the standardized response scale."""
    if method == 'AutoARIMA':
        model = AutoARIMA(seasonal=True, season_length=7, max_p=2, max_q=2,
                          max_P=1, max_Q=1, ic='aic', stepwise=True, nmodels=30,
                          approximation=False, allowmean=True, allowdrift=False).fit(y=y)
        mean, sd = predict_arima(model.model_, n_ahead=HORIZON)
        return mean, sd, None

    if method == 'ARIMA-X':
        # Training KPSS selects the integer difference. X enters the dynamic equation.
        model = ARTFIMAX(order=(1, 1), max_d=2, standardize=False, burn=56).fit(y, design)
        prediction = model.predict_distribution(HORIZON, X=future)
        return prediction['mean'], np.sqrt(np.diag(prediction['covariance'])), model.integer_d_

    if method == 'AutoARTFIMA':
        design, future = np.empty((WINDOW, 0)), np.empty((HORIZON, 0))
    if method in ('AutoARTFIMA', 'AutoARTFIMA-X'):
        fit = select_order(y, design, **FIT, **SEARCH)['best']
    elif method == 'ARTFIMA-X':
        fit = fit_conditional(y, design, 1, 1, P=0, Q=0, **FIT)
    else:
        raise ValueError(f'Unknown M5 forecasting method: {method}')
    mean, covariance = forecast_component(fit['params'], y, design, WINDOW, future)
    return mean, np.sqrt(np.diag(covariance)), None


def evaluate(series, level, origin, training, actual, design, future):
    center, scale = training.mean(), max(training.std(), 1.)
    y = (training - center) / scale
    records = []
    for method in METHODS:
        mean, sd, integer_d = fit_forecast(method, y, design, future)
        scores = forecast_scores(training, actual, center + scale * mean, scale * sd)
        records.append(dict(series=series, level=level, origin=origin, method=method,
                            RMSSE=scores['rmsse'], CRPS=scores['crps'],
                            coverage95=scores['coverage95'], integer_d=integer_d))
    return records


def load_data(path):
    panel = pd.read_parquet(path).sort_values(['unique_id', 'ds'])
    metadata = panel[['unique_id', 'level', 'states']].drop_duplicates()
    if metadata.unique_id.duplicated().any() or metadata.groupby('level').size().to_dict() != LEVEL_COUNTS:
        raise ValueError('Require the 154 published M5 series and their aggregation levels.')
    calendar = panel[panel.unique_id.eq('L01_total')].rename(columns={'ds': 'date'}).reset_index(drop=True)
    days = pd.to_datetime(calendar.date)
    if len(days) < max(ORIGINS) + HORIZON or not days.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError('The M5 application requires a complete daily calendar.')
    np.testing.assert_array_equal(calendar.d.str[2:].astype(int), np.arange(1, len(calendar) + 1))
    sales = {}
    for name, rows in panel.groupby('unique_id'):
        np.testing.assert_array_equal(rows.ds, calendar.date)
        sales[name] = rows.y.to_numpy(dtype=float)
        if not np.isfinite(sales[name][ORIGINS[0]-WINDOW:ORIGINS[-1]+HORIZON]).all():
            raise ValueError(f'Missing sales in an evaluated window for {name}')
    return metadata, calendar, sales


def summarize(scores, metadata):
    """Average paired series–origin scores directly, including the 154-series overall mean."""
    scores = scores.sort_values(['level', 'series', 'origin', 'method'])
    expected = list(metadata[['level', 'unique_id']].itertuples(index=False, name=None))
    keys = pd.MultiIndex.from_tuples(
        [(level, series, origin, method) for level, series in expected
         for origin in ORIGINS for method in METHODS],
        names=['level', 'series', 'origin', 'method'],
    )
    actual = scores.set_index(keys.names)
    if not actual.index.sort_values().equals(keys.sort_values()):
        raise ValueError('Missing, repeated or unexpected M5 series–origin forecasts.')
    metrics = ['RMSSE', 'CRPS', 'coverage95']
    if (not np.isfinite(scores[metrics]).all().all() or (scores[metrics] < 0).any().any()
            or not scores.coverage95.le(1).all()):
        raise ValueError('Invalid M5 forecast scores.')
    levels = scores.groupby(['level', 'method'])[metrics].mean().reset_index()
    overall = scores.groupby('method')[metrics].mean().reset_index().assign(level='Overall')
    return pd.concat([levels, overall], ignore_index=True)


def checkpoint_directory(out, data):
    # A complete origin can be reused only with the same data, implementation and dependencies.
    signature = sha256(data.read_bytes())
    for path in [Path(__file__), Path(calendar_features.__file__), *sorted((ROOT/'artfimax').glob('*.py'))]:
        signature.update(path.read_bytes())
    for package in ('statsforecast', 'numpy', 'scipy', 'jax', 'jaxlib', 'pandas'):
        signature.update(version(package).encode())
    folder = out/'checkpoints'/signature.hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_csv(frame, destination):
    with NamedTemporaryFile(mode='w', dir=destination.parent, delete=False) as tmp:
        frame.to_csv(tmp, index=False)
    Path(tmp.name).replace(destination)


def initialize_worker():
    # One CPU per independent series fit keeps JAX/BLAS pools from competing.
    threadpool_limits(1)
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        worker = mp.current_process()._identity[-1] - 1
        os.sched_setaffinity(0, {cpus[worker % len(cpus)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/m5/data.parquet')
    parser.add_argument('--out', type=Path, default=ROOT/'output/m5')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    metadata, calendar, sales = load_data(args.data)
    checkpoint = checkpoint_directory(args.out, args.data)
    origins = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker) as pool, threadpool_limits(1), tqdm(
            total=len(metadata)*len(ORIGINS), desc='M5 series–origin evaluations') as progress:
        for origin in ORIGINS:
            path = checkpoint/f'{origin}.csv'
            if not path.is_file():
                designs = {states: calendar_features.aggregate_calendar_design(
                    calendar, states.split(','), origin, WINDOW, HORIZON)[:2]
                    for states in metadata.states.unique()}
                futures = []
                for row in metadata.itertuples(index=False):
                    values = sales[row.unique_id]
                    futures.append(pool.submit(evaluate, row.unique_id, row.level, origin,
                                               values[origin-WINDOW:origin], values[origin:origin+HORIZON],
                                               *designs[row.states]))
                records = []
                for future in as_completed(futures):
                    records.extend(future.result())
                    progress.update()
                write_csv(pd.DataFrame(records).sort_values(['level', 'series', 'method']), path)
            else:
                progress.update(len(metadata))
            origins.append(pd.read_csv(path, float_precision='round_trip'))
    scores = pd.concat(origins, ignore_index=True)
    summary = summarize(scores, metadata)
    write_csv(scores, args.out/'series_scores.csv')
    write_csv(summary[['level', 'method', 'RMSSE', 'CRPS']], args.out/'m5_scores.csv')
    overall = summary.loc[summary.level.eq('Overall'), ['method', 'RMSSE', 'CRPS', 'coverage95']]
    print(overall.to_string(index=False))
    print('ARIMA-X training-selected integer differences:', scores.integer_d.dropna().value_counts().to_dict())


if __name__ == '__main__':
    main()
