"""Conditional forcing ARIMA fits with training-selected integer differencing."""

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import minimize_scalar
from scipy.signal import lfilter

from .conditional import fit_conditional
from .model import validate_data


def select_integer_d(y, max_d):
    """Select ordinary differencing on training y by the StatsForecast KPSS rule."""
    if max_d == 0:
        return 0
    from statsforecast.arima import ndiffs
    return int(ndiffs(y, test='kpss', max_d=max_d))


def fit_integer_arma(y, X, p, q, *, P=0, Q=0, s=1, L, burn, lambda_ref, seed,
                     fit_kwargs=None):
    """Fit forcing ARMA dynamics after the caller differences y and aligns X.

    For the nonseasonal (1,1) model, AR and regression coefficients are linear
    conditional on the MA coefficient. This scalar profile is the estimator
    used in the M5 benchmark. Other orders and explicit fit options use the
    general conditional optimizer with the fractional exponent fixed at zero.
    """
    if (p, q, P, Q) != (1, 1, 0, 0) or fit_kwargs:
        return fit_conditional(y, X, p, q, P=P, Q=Q, s=s, L=L, burn=burn,
                               lambda_ref=lambda_ref, seed=seed, fixed_d=0.,
                               **(fit_kwargs or {}))

    y, X = validate_data(y, X)
    n_eff = len(y) - burn
    n_params = 3 + X.shape[1]  # AR, MA, innovation variance and regression
    if L < 1 or n_eff <= n_params:
        raise ValueError("Need L >= 1 and enough observations after burn-in.")
    if np.ptp(y) == 0 or (X.shape[1] and np.linalg.matrix_rank(X) < X.shape[1]):
        raise ValueError("Require varying y and full-column-rank X after alignment.")
    # fit_conditional bounds both reflection coordinates at +/-3.
    bound = np.tanh(3.)
    lag = np.r_[0., y[:-1]]
    data = np.asfortranarray(np.column_stack([y, lag, X]))

    def profile(psi):
        whitened = lfilter([1.], [1., psi], data, axis=0)[burn:]
        response, design = whitened[:, 0], whitened[:, 1:]
        coefficients = lstsq(design, response, lapack_driver='gelsy', check_finite=False)[0]
        if abs(coefficients[0]) > bound:
            coefficients[0] = np.clip(coefficients[0], -bound, bound)
            if X.shape[1]:
                target = response - coefficients[0] * design[:, 0]
                coefficients[1:] = lstsq(design[:, 1:], target, lapack_driver='gelsy',
                                         check_finite=False)[0]
        errors = response - design @ coefficients
        return np.mean(errors ** 2), coefficients

    # Refine each grid-local minimum, retaining the exact boundary candidates.
    grid = np.linspace(-bound, bound, 17)
    losses = [profile(psi)[0] for psi in grid]
    candidates = list(zip(losses, grid))
    iterations = 0
    for i, loss in enumerate(losses):
        left, right = max(0, i - 1), min(len(grid) - 1, i + 1)
        if loss > losses[left] or loss > losses[right]:
            continue
        result = minimize_scalar(lambda psi: profile(psi)[0], bounds=(grid[left], grid[right]),
                                 method='bounded', options={'xatol': 1e-9})
        if not result.success:
            raise RuntimeError(result.message)
        candidates.append((result.fun, result.x))
        iterations += result.nit
    _, psi = min(candidates)
    variance, coefficients = profile(psi)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Fitted innovation variance must be positive and finite.")
    loglik = float(-.5 * n_eff * (np.log(2 * np.pi * variance) + 1.))
    params = dict(phi=coefficients[:1], psi=np.array([psi]), Phi=np.empty(0), Theta=np.empty(0),
                  s=s, beta=coefficients[1:], sigma_eps=np.sqrt(variance), d=0.,
                  **{'lambda': lambda_ref})
    raw = np.arctanh([coefficients[0], -psi])
    return dict(params=params, n_params=n_params, loglik=loglik, aic=2*(n_params-loglik),
                objective=-loglik, boundary_indices=np.flatnonzero(3.-np.abs(raw) < 1e-5).tolist(),
                attempts=[dict(success=True, loss=-loglik, nit=iterations,
                               message="Bounded scalar MA profile with constrained least squares.")],
                settings=dict(p=p, q=q, P=P, Q=Q, s=s, L=L, burn=burn, lambda_ref=lambda_ref,
                              fixed_d=0., lambda_estimated=False,
                              optimizer='profiled_ma'))
