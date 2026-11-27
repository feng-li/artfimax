"""Forecast-known calendar, holiday and SNAP predictors for M5 levels 1–9."""
import numpy as np
import pandas as pd

HOLIDAYS = ['Christmas', 'Thanksgiving', 'NewYear', 'Easter', 'SuperBowl',
            "Mother's day", "Father's day", 'IndependenceDay', 'Halloween']


def expanded_calendar(calendar, state):
    """Weekday, annual, event-window and state SNAP terms for one series."""
    result = pd.DataFrame(index=calendar.index)
    for weekday in range(2, 8):
        result[f'weekday_{weekday}'] = (calendar.wday == weekday).astype(float)
    day = (pd.to_datetime(calendar.date) - pd.Timestamp('2011-01-01')).dt.days
    for k in (1, 2):
        result[f'annual_sin_{k}'] = np.sin(2*np.pi*k*day/365.25)
        result[f'annual_cos_{k}'] = np.cos(2*np.pi*k*day/365.25)
    event_types = ('Cultural', 'National', 'Religious', 'Sporting')
    for kind in event_types:
        result[f'event_{kind}'] = ((calendar.event_type_1 == kind)
                                   | (calendar.event_type_2 == kind)).astype(float)
    snap = f'snap_{state}'
    result[snap] = calendar[snap].astype(float)
    result['trend'] = np.arange(len(calendar), dtype=float)
    for kind in event_types:
        flag = result[f'event_{kind}']
        result[f'pre_{kind}'] = pd.concat([flag.shift(-k, fill_value=0) for k in (1, 2, 3)], axis=1).max(axis=1)
        result[f'post_{kind}'] = pd.concat([flag.shift(k, fill_value=0) for k in (1, 2)], axis=1).max(axis=1)
    for weekday in range(2, 8):
        result[f'snap_weekday_{weekday}'] = result[snap] * result[f'weekday_{weekday}']
    return result


def spending_calendar(calendar, state):
    """Calendar-only predictors; the calendar is known for the full horizon."""
    result = expanded_calendar(calendar, state)
    dates = pd.to_datetime(calendar.date)
    day = dates.dt.day.to_numpy()
    phase = (day - 1) / dates.dt.days_in_month.to_numpy()
    for k in [1, 2, 3]:
        result[f'month_cycle_sin_{k}'] = np.sin(2*np.pi*k*phase)
        result[f'month_cycle_cos_{k}'] = np.cos(2*np.pi*k*phase)
    result['month_first_three'] = (day <= 3).astype(float)
    result['month_last_three'] = (day > dates.dt.days_in_month.to_numpy()-3).astype(float)
    snap = calendar[f'snap_{state}'].astype(float)
    result['snap_start'] = snap * (1-snap.shift(1, fill_value=0))
    result['snap_end'] = snap * (1-snap.shift(-1, fill_value=0))
    result['snap_after_one'] = snap.shift(1, fill_value=0) * (1-snap)
    weekend = dates.dt.dayofweek.isin([5, 6]).astype(float)
    for name, value in [('sin', np.sin(2*np.pi*phase)), ('cos', np.cos(2*np.pi*phase))]:
        result[f'weekend_month_{name}'] = weekend * value
    for name in HOLIDAYS:
        flag = ((calendar.event_name_1 == name) | (calendar.event_name_2 == name)).astype(float)
        result[f'holiday_{name}'] = flag
    # Economically distinct build-up periods with just three coefficients.
    for label, names, before, after in [
        ('winter', ['Christmas', 'NewYear'], 7, 3),
        ('thanksgiving', ['Thanksgiving'], 7, 3),
        ('family', ['Easter', "Mother's day", "Father's day"], 3, 2),
    ]:
        flag = ((calendar.event_name_1.isin(names)) | (calendar.event_name_2.isin(names))).astype(float)
        result[f'holiday_pre_{label}'] = pd.concat(
            [flag.shift(-k, fill_value=0) for k in range(1, before+1)], axis=1).max(axis=1)
        result[f'holiday_post_{label}'] = pd.concat(
            [flag.shift(k, fill_value=0) for k in range(1, after+1)], axis=1).max(axis=1)
    return result


def aggregate_calendar_design(calendar, states, origin, window, horizon):
    """Build the M5 predictors and fit column selection/scaling on training dates."""
    states = sorted(states)
    if not states or window < 1 or horizon < 1 or origin < window or origin + horizon > len(calendar):
        raise ValueError('A calendar design needs member states and complete training and forecast windows.')
    dates = slice(origin-window, origin+horizon)
    frames = {state: spending_calendar(calendar, state).iloc[dates].reset_index(drop=True)
              for state in states}
    frame = frames[states[0]]
    if len(states) > 1:
        # Keep shared terms once and state-specific SNAP predictors in the original order.
        frame = frame[[c for c in frame if not c.startswith('snap_')]].copy()
        for state, member in frames.items():
            for column in member.filter(regex='^snap_'):
                name = column if column == f'snap_{state}' else f'{column}_{state}'
                frame[name] = member[column].to_numpy()
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite M5 calendar predictors.')
    mean, scale = values[:window].mean(axis=0), values[:window].std(axis=0)
    varying = np.flatnonzero(scale > 1e-10)
    design = (values[:, varying] - mean[varying]) / scale[varying]
    keep = []
    for j in range(len(varying)):
        if np.linalg.matrix_rank(design[:window, keep + [j]]) > len(keep):
            keep.append(j)
    return design[:window, keep], design[window:, keep], frame.columns[varying[keep]].tolist()
