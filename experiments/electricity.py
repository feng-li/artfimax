"""Reproduce the electricity table and the data for Figures 4, 5 and S1.

Run from the repository root: python -m experiments.electricity --workers 4
"""
import argparse
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from artfimax.conditional import fit_conditional
from artfimax.forecast import forecast_component
from artfimax.preprocessing import fit_preprocessing, transform_X
from artfimax.scoring import forecast_scores, gaussian_crps
from artfimax.selection import select_order
from artfimax.selection_cv import select_order_cv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/electricity/data.csv'
PERIOD = 48
WINDOW = 28 * PERIOD
ORIGINS = range(98, 114)
FIT = dict(s=PERIOD, L=WINDOW, burn=8*PERIOD, lambda_ref=1/PERIOD, n_starts=3,
           maxiter=1000, seed=19, d_bounds=(-2., 2.), lambda_bounds=(1e-5, 5.))
SEARCH = dict(max_p=2, max_q=2, max_P=1, max_Q=1, stepwise=True, nmodels=30,
              criterion='aic')
FIXED = {
    'ARMA-X': ('forcing', 0.),
    'ARTFIMA-X': ('forcing', None),
    'ARMA-X (DLR)': ('dlr', 0.),
    'ARTFIMA-X (DLR)': ('dlr', None),
}
BENCHMARK = 'AutoARIMA-X (DLR)'
AIC = 'AutoARTFIMA-X (AIC)'
ONE_SE = 'AutoARTFIMA-X (one-SE)'
MODELS = [*FIXED, BENCHMARK, AIC, ONE_SE]


def prepare_origin(data, origin):
    """Build all 32 known predictors and fit their transformation on the past."""
    start, stop = (origin - 28)*PERIOD, origin*PERIOD
    window = data.iloc[start:stop + PERIOD]
    t = window['ds'].to_numpy(dtype=float)
    if len(window) != WINDOW + PERIOD or not np.array_equal(t, np.arange(start, stop + PERIOD)):
        raise ValueError(f'Incomplete half-hourly window for origin {origin}')
    demand = window['y'].to_numpy(dtype=float)
    nonwork = (window['WorkingDaySeasonality'].to_numpy() >= 100).astype(float)
    if np.ptp(nonwork[WINDOW:]) != 0:
        raise ValueError(f'Inconsistent non-workday indicator for day {origin}')

    harmonics = [fn(2*np.pi*k*t/period)
                 for period, count in ((PERIOD, 6), (7*PERIOD, 3))
                 for k in range(1, count + 1) for fn in (np.sin, np.cos)]
    columns = [*harmonics, nonwork, *(nonwork*h for h in harmonics[:12]), t]
    design = np.asarray(columns).T
    pre = fit_preprocessing(demand[:WINDOW], design[:WINDOW])
    X = transform_X(design, pre, len(demand))
    if X.shape[1] != 32:
        raise ValueError(f'Incomplete calendar design for day {origin}')
    return demand[:WINDOW], demand[WINDOW:], X[:WINDOW], X[WINDOW:], bool(nonwork[-1])


def arima_benchmark(y, X, future):
    from statsforecast.arima import predict_arima
    from statsforecast.models import AutoARIMA

    # Seasonal differencing would eliminate the daily Fourier regressors.
    model = AutoARIMA(season_length=PERIOD, seasonal=True, D=0, max_p=2, max_q=2,
                      max_P=1, max_Q=1, ic='aic', stepwise=True, nmodels=30,
                      approximation=False, allowmean=True, allowdrift=False).fit(y=y, X=X)
    return predict_arima(model.model_, n_ahead=PERIOD, newxreg=future)


def fit_origin(data, origin):
    past, actual, X, future, nonwork = prepare_origin(data, origin)
    centre, scale = past.mean(), max(past.std(), 1.)
    y = (past - centre) / scale
    predictions, scores, selection = [], [], []
    for model in MODELS:
        mode = 'forcing'
        if model == BENCHMARK:
            mean, sd = arima_benchmark(y, X, future)
        else:
            if model in FIXED:
                mode, d = FIXED[model]
                fit = fit_conditional(y, X, 1, 1, P=0, Q=0, predictor_mode=mode, fixed_d=d, **FIT)
            elif model == AIC:
                fit = select_order(y, X, **FIT, **SEARCH)['best']
            else:
                search = select_order_cv(y, X, h=PERIOD, n_splits=7, shortlist=3, metric='crps',
                                         selection_rule='one_se', **FIT, **SEARCH)
                fit = search['best']
                rule = search['selection_rule']
                for candidate in search['candidates']:
                    if candidate['success']:
                        order = {k: candidate[k] for k in ('p', 'q', 'P', 'Q')}
                        selection.append(dict(origin=origin, **order, mean_crps=scale*candidate['score'],
                            standard_error=scale*rule['standard_error'], threshold=scale*rule['threshold'],
                            selected=tuple(order.values()) == search['full_order']))
            mean, cov = forecast_component(fit['params'], y, X, WINDOW, future, predictor_mode=mode)
            sd = np.sqrt(np.diag(cov))
        mean, sd = centre + scale*np.asarray(mean), scale*np.asarray(sd)
        metrics = forecast_scores(past, actual, mean, sd)
        scores.append(dict(origin=origin, model=model, rmsse=metrics['rmsse'], crps=metrics['crps'],
                           coverage95_pct=100*metrics['coverage95']))
        crps = gaussian_crps(actual, mean, sd)
        predictions.extend(dict(origin=origin, nonwork=nonwork, model=model, horizon=h,
                                actual=a, mean=m, sd=s, crps=c)
                           for h, (a, m, s, c) in enumerate(zip(actual, mean, sd, crps), 1))
    return predictions, scores, selection


def initialize_worker():
    # Keep numerical libraries in parallel origin fits from competing for the same cores.
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    if hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
        worker = mp.current_process()._identity[0] - 1
        os.sched_setaffinity(0, {cpus[worker % len(cpus)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=ROOT / 'output/electricity')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    data = pd.read_csv(DATA, usecols=['ds', 'y', 'WorkingDaySeasonality'], float_precision='round_trip')
    predictions, scores, selection = [], [], []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(ORIGINS)), mp_context=mp.get_context('spawn'),
                             initializer=initialize_worker) as pool:
        tasks = [pool.submit(fit_origin, data, origin) for origin in ORIGINS]
        for task in tqdm(as_completed(tasks), total=len(tasks), desc='Electricity forecast origins'):
            paths, metrics, candidates = task.result()
            predictions.extend(paths)
            scores.extend(metrics)
            selection.extend(candidates)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(predictions).sort_values(['origin', 'model', 'horizon']).to_csv(args.out/'forecasts.csv', index=False)
    daily = pd.DataFrame(scores).sort_values(['origin', 'model'])
    daily.to_csv(args.out/'origin_scores.csv', index=False)
    pd.DataFrame(selection).sort_values(['origin', 'p', 'q', 'P', 'Q']).to_csv(args.out/'order_selection.csv', index=False)
    overall = daily.groupby('model')[['rmsse', 'crps', 'coverage95_pct']].mean().loc[MODELS]
    overall.to_csv(args.out/'overall_summary.csv')
    print(overall.to_string(float_format=lambda x: f'{x:.2f}'))


if __name__ == '__main__':
    main()
