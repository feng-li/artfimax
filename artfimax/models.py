"""Array estimators implementing the StatsForecast model protocol."""

from copy import copy, deepcopy
from numbers import Real

import numpy as np
from scipy.special import ndtri

from ._integer import fit_integer_arma, select_integer_d
from .conditional import fit_conditional
from .forecast import forecast_component, historical_innovations
from .model import validate_predictor_mode, validate_seasonal
from .preprocessing import fit_preprocessing, transform_X, validate_series
from .selection import select_order
from .selection_cv import select_order_cv


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _pair(order, name):
    if not isinstance(order, (tuple, list)) or len(order) != 2:
        raise ValueError(f"{name} must be a pair; fractional d is supplied via fixed_d.")
    for value in order:
        _integer(value, name)
    return tuple(order)


def _difference_history(y, X, d):
    """Difference the response and align each forcing predictor to its date."""
    if len(y) <= d:
        raise ValueError("History must be longer than the selected integer differencing order.")
    return np.diff(y, n=d), X[d:]


def _levels(level):
    if level is None:
        return []
    try:
        values = list(level)
    except TypeError as exc:
        raise ValueError("level must be a sequence of interval percentages.") from exc
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
           or not np.isfinite(v) or not 0 < v < 100 for v in values):
        raise ValueError("level must contain interval percentages strictly between 0 and 100.")
    return sorted(set(values))


def _intervals(mean, sd, level, key='mean'):
    levels = _levels(level)
    result = {key: mean}
    prefix = '' if key == 'mean' else 'fitted-'
    for value in reversed(levels):
        result[f'{prefix}lo-{value}'] = mean + sd * ndtri((1-value/100)/2)
    for value in levels:
        result[f'{prefix}hi-{value}'] = mean + sd * ndtri((1+value/100)/2)
    return result


class ARTFIMA:
    """Fixed-order seasonal ARTFIMA with optional exogenous predictors.

    Parameters
    ----------
    order : pair of int
        Regular (p, q), not ARIMA's (p, d, q).
    seasonal_order : pair of int
        Seasonal (P, Q); (0, 0) gives the nonseasonal model.
    season_length : int
        Seasonal period s. Active seasonal terms require s >= 2.
    standardize : bool
        Center/scale y and X using training rows, dropping constant/dependent
        predictors. False preserves preprocessed inputs and forcing intercepts.
    fixed_d : float or None
        Fixed tempered fractional exponent. With max_d=None, None estimates d.
        At zero, lambda is irrelevant and is not estimated.
    max_d : int or None
        For fixed-order conditional MLE with forcing predictors, an integer
        selects ordinary differencing by training-only KPSS up to max_d.
        The model then fits ARMA dynamics to the differenced response with
        predictors in levels and forecasts on the original response scale.
        integer_d_ records the selected order. The tempered fractional
        exponent is zero in this mode. None retains the fractional model.
    predictor_mode : {'forcing', 'dlr'}
        'forcing' puts X beta on the right side of the dynamic equation.
        'dlr' fits y = X beta + u with ARTFIMA errors u using conditional MLE.
    lambda_ref : float
        Positive tempering initialization.
    L : int or None
        Fixed truncation length; None uses the training length. Forecast h
        requires L >= h-1. The fitted L is also used with updated histories.
    burn : int
        Initialized observations excluded by conditional fitting and by fitted
        values. Default 56; set explicitly for shorter series.
    fit_kwargs : dict or None
        Conditional optimizer options, including n_starts, maxiter and d_bounds.
    seed : int
        Seed for reproducible optimizer starts.
    alias : str
        StatsForecast output name.
    prediction_intervals : None
        Native model intervals are supported. ConformalIntervals is not yet
        supported and is rejected explicitly.

    Notes
    -----
    Fitted parameters are in transformed units. Predictions,
    covariance and fitted values are returned in response units.
    """

    uses_exog = True
    # Models serialized before predictor_mode was introduced use forcing.
    predictor_mode = 'forcing'
    predictor_mode_ = 'forcing'
    max_d = None  # Configuration default for previously serialized models.

    def __init__(self, order=(1, 1), seasonal_order=(0, 0), season_length=1, *,
                 standardize=True, fixed_d=None, max_d=None, predictor_mode='forcing',
                 lambda_ref=.1, L=None, burn=56, fit_kwargs=None,
                 seed=0, alias='ARTFIMA', prediction_intervals=None):
        self.order = order
        self.seasonal_order = seasonal_order
        self.season_length = season_length
        self.standardize = standardize
        self.fixed_d = fixed_d
        self.max_d = max_d
        self.predictor_mode = predictor_mode
        self.lambda_ref = lambda_ref
        self.L = L
        self.burn = burn
        self.fit_kwargs = deepcopy(fit_kwargs) if fit_kwargs is not None else {}
        self.seed = seed
        self.alias = alias
        self.prediction_intervals = prediction_intervals

    def __repr__(self):
        return self.alias

    def new(self):
        """Clone configuration without sharing fitted state or mutable options."""
        model = copy(self)
        model.__dict__ = {k: deepcopy(v) for k, v in self.__dict__.items() if not k.endswith('_')}
        return model

    def _validate_config(self):
        p, q = _pair(self.order, 'order')
        P, Q = _pair(self.seasonal_order, 'seasonal_order')
        validate_seasonal(P, Q, self.season_length)
        _integer(self.seed, 'seed')
        _integer(self.burn, 'burn')
        if self.L is not None:
            _integer(self.L, 'L')
        validate_predictor_mode(self.predictor_mode)
        if (isinstance(self.lambda_ref, (bool, np.bool_)) or not isinstance(self.lambda_ref, Real)
                or not np.isfinite(self.lambda_ref) or self.lambda_ref <= 0):
            raise ValueError("lambda_ref must be positive and finite.")
        if not isinstance(self.alias, str) or not self.alias:
            raise ValueError("alias must be a nonempty string.")
        if not isinstance(self.fit_kwargs, dict):
            raise ValueError("fit_kwargs must be a dictionary.")
        if self.fixed_d is not None and (isinstance(self.fixed_d, (bool, np.bool_))
                or not isinstance(self.fixed_d, Real) or not np.isfinite(self.fixed_d)):
            raise ValueError("fixed_d must be a finite number or None.")
        if self.max_d is not None:
            _integer(self.max_d, 'max_d')
            if self.predictor_mode != 'forcing':
                raise ValueError("max_d requires predictor_mode='forcing'.")
            if self.fixed_d not in (None, 0):
                raise ValueError("Ordinary differencing with max_d requires fixed_d=None or 0.")
        reserved = {'y', 'X', 'p', 'q', 'P', 'Q', 's', 'L', 'burn', 'seed',
                    'fixed_d', 'max_d', 'lambda_ref', 'predictor_mode'}
        if reserved.intersection(self.fit_kwargs):
            raise ValueError("Set model/order options on the constructor, not in fit_kwargs.")
        self._check_intervals()
        return p, q, P, Q

    def _check_intervals(self):
        if self.prediction_intervals is not None:
            raise NotImplementedError("ConformalIntervals is not supported; use native level=[80, 95] intervals.")

    def _estimate(self, raw_y, raw_X, y, X):
        order = (*_pair(self.order, 'order'), *_pair(self.seasonal_order, 'seasonal_order'))
        if self.max_d is not None:
            self.integer_d_ = select_integer_d(y, self.max_d)
            z, design = _difference_history(y, X, self.integer_d_)
            p, q, P, Q = order
            fit = fit_integer_arma(z, design, p, q, P=P, Q=Q, s=self.season_length,
                                   L=self.L_, burn=max(0, self.burn - self.integer_d_),
                                   lambda_ref=self.lambda_ref, seed=self.seed, fit_kwargs=self.fit_kwargs)
            fit['settings'].update(max_d=self.max_d, integer_d=self.integer_d_, burn_on_levels=self.burn)
            return fit, order, None
        p, q, P, Q = order
        fit = fit_conditional(y, X, p, q, P=P, Q=Q, s=self.season_length, L=self.L_,
                              burn=self.burn, lambda_ref=self.lambda_ref, fixed_d=self.fixed_d,
                              seed=self.seed, predictor_mode=self.predictor_mode, **self.fit_kwargs)
        return fit, order, None

    def fit(self, y, X=None):
        """Fit on one history, retain transformations, and return self."""
        # A failed refit must not leave an earlier model available for prediction.
        for key in list(self.__dict__):
            if key.endswith('_'):
                delattr(self, key)
        self._validate_config()
        raw_y, raw_X = validate_series(y, X)
        if self.burn >= len(raw_y):
            raise ValueError("burn must be smaller than the training length.")
        self.preprocessing_ = fit_preprocessing(raw_y, raw_X, self.standardize)
        pre = self.preprocessing_
        y = (raw_y-pre['y_mean'])/pre['y_scale']
        X = transform_X(raw_X, pre, len(raw_y))
        self.L_ = len(y) if self.L is None else self.L
        self.integer_d_ = 0
        result, order, selection = self._estimate(raw_y, raw_X, y, X)
        self.model_ = result
        self.predictor_mode_ = self.predictor_mode
        self.order_, self.seasonal_order_ = order[:2], order[2:]
        self.selection_ = selection
        self.y_, self.X_ = y, X
        self.params_ = result['params']
        self.diagnostics_ = {k: result[k] for k in ('attempts', 'boundary_indices') if k in result}
        return self

    def _require_fit(self):
        if not hasattr(self, 'model_'):
            raise ValueError("Call fit before predicting or forwarding.")
        self._check_intervals()

    def _future(self, h, X):
        _integer(h, 'h', 1)
        self._require_fit()
        return transform_X(X, self.preprocessing_, h)

    def predict_distribution(self, h, X=None):
        """Return the joint Gaussian mean and covariance in response units."""
        future = self._future(h, X)
        d = self.integer_d_
        z, design = _difference_history(self.y_, self.X_, d)
        mean, cov = forecast_component(self.params_, z, design, self.L_, future,
                                       predictor_mode=self.predictor_mode_)
        for k in reversed(range(d)):
            mean = np.diff(self.y_, n=k)[-1] + mean.cumsum()
            cov = cov.cumsum(axis=0).cumsum(axis=1)
        pre = self.preprocessing_
        return dict(mean=pre['y_mean'] + pre['y_scale']*mean,
                    covariance=pre['y_scale']**2*cov)

    def predict(self, h, X=None, level=None):
        """Predict h steps using the known future values of the original predictors."""
        result = self.predict_distribution(h, X)
        return _intervals(result['mean'], np.sqrt(np.diag(result['covariance'])), level)

    def predict_in_sample(self, level=None):
        """One-step predictions on the original scale, omitting initialization."""
        self._require_fit()
        d = self.integer_d_
        z, design = _difference_history(self.y_, self.X_, d)
        pre = self.preprocessing_
        errors = historical_innovations(self.params_, z, design, self.L_,
                                        predictor_mode=self.predictor_mode_)
        fitted = pre['y_mean'] + pre['y_scale']*(self.y_[d:] - errors)
        result = _intervals(fitted, pre['y_scale']*self.params_['sigma_eps'], level, key='fitted')
        if d:
            result = {key: np.pad(value, (d, 0), constant_values=np.nan) for key, value in result.items()}
        for value in result.values():
            value[:self.burn] = np.nan
        return result

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        """Fit/forecast on a fresh clone, retaining no fitted state on self."""
        _integer(h, 'h', 1)
        _levels(level)
        model = self.new().fit(y, X)
        result = model.predict(h, X_future, level)
        if fitted:
            result.update(model.predict_in_sample(level))
        return result

    def forward(self, y, h, X=None, X_future=None, level=None, fitted=False):
        """Forecast updated history with fixed parameters and stored scaling.

        Used by StatsForecast cross-validation when refit is False or an
        integer. Neither order selection nor parameter estimation is repeated.
        """
        self._require_fit()
        raw_y, raw_X = validate_series(y, X)
        model = copy(self)
        pre = self.preprocessing_
        model.y_ = (raw_y-pre['y_mean'])/pre['y_scale']
        model.X_ = transform_X(raw_X, pre, len(raw_y))
        result = model.predict(h, X_future, level)
        if fitted:
            result.update(model.predict_in_sample(level))
        return result


class AutoARTFIMA(ARTFIMA):
    """Automatic (p,q,P,Q) selection with the ARTFIMA estimator interface.

    selection='ic' uses AIC (default) or BIC. selection='cv' uses training-only
    expanding folds with cv_h, cv_windows, cv_shortlist, cv_metric ('crps' or
    'rmsse') and selection_rule ('min' or 'one_se'). cv_h must be explicit.
    P/Q=None searches that order; P=Q=0 fixes the nonseasonal model.

    All candidates are fitted by conditional Gaussian maximum likelihood.
    selection_ records candidate and fold diagnostics. fit_kwargs supplies
    optimizer settings and search_kwargs configures additional search options.
    """

    def __init__(self, *, season_length=1, max_p=5, max_q=5, max_P=2, max_Q=2,
                 P=None, Q=None, stepwise=True, nmodels=94, max_order=5,
                 selection='ic', ic='aic', cv_h=None, cv_windows=3,
                 cv_shortlist=3, cv_metric='crps', selection_rule='min',
                 search_kwargs=None,
                 alias='AutoARTFIMA', **kwargs):
        super().__init__(order=(0, 0), seasonal_order=(0, 0), season_length=season_length,
                         alias=alias, **kwargs)
        self.max_p, self.max_q = max_p, max_q
        self.max_P, self.max_Q = max_P, max_Q
        self.P, self.Q = P, Q
        self.stepwise, self.nmodels, self.max_order = stepwise, nmodels, max_order
        self.selection, self.ic = selection, ic
        self.cv_h, self.cv_windows = cv_h, cv_windows
        self.cv_shortlist, self.cv_metric = cv_shortlist, cv_metric
        self.selection_rule = selection_rule
        self.search_kwargs = deepcopy(search_kwargs) if search_kwargs is not None else {}

    def _estimate(self, raw_y, raw_X, y, X):
        if self.max_d is not None:
            raise ValueError("max_d is available on the fixed-order ARTFIMA and ARTFIMAX estimators.")
        if self.selection not in ('ic', 'cv'):
            raise ValueError("selection must be 'ic' or 'cv'.")
        options = dict(lambda_ref=self.lambda_ref, P=self.P, Q=self.Q, s=self.season_length,
                       max_p=self.max_p, max_q=self.max_q, max_P=self.max_P, max_Q=self.max_Q,
                       stepwise=self.stepwise, nmodels=self.nmodels, max_order=self.max_order,
                       criterion=self.ic, seed=self.seed, likelihood="conditional",
                       L=self.L_, burn=self.burn, fixed_d=self.fixed_d, predictor_mode=self.predictor_mode)
        reserved = set(options)
        if reserved.intersection(self.search_kwargs):
            raise ValueError("Set search/order options on the constructor, not in search_kwargs.")
        unsupported = set(self.fit_kwargs)-{'n_starts', 'maxiter', 'd_bounds', 'lambda_bounds'}
        if unsupported:
            raise ValueError(f"Automatic MLE fitting does not support fit_kwargs {sorted(unsupported)}.")
        options.update(self.fit_kwargs)
        options.update(self.search_kwargs)
        if self.selection == 'cv':
            if self.cv_h is None:
                raise ValueError("selection='cv' requires an explicit cv_h.")
            selected = select_order_cv(raw_y, raw_X, h=self.cv_h, n_splits=self.cv_windows,
                shortlist=self.cv_shortlist, metric=self.cv_metric, selection_rule=self.selection_rule,
                standardize=self.standardize, **options)
        else:
            selected = select_order(y, X, **options)
        return selected['best'], selected['full_order'], selected


# X is optional on the same implementation; aliases are convenient for imports.
ARTFIMAX = ARTFIMA
AutoARTFIMAX = AutoARTFIMA

__all__ = ['ARTFIMA', 'ARTFIMAX', 'AutoARTFIMA', 'AutoARTFIMAX']
