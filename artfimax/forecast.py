"""Initialized, truncated forecasts exactly following the note's equations."""

import numpy as np
from scipy.linalg import solve_triangular, toeplitz
from scipy.signal import convolve, lfilter

from .model import filter_coefficients, physical_polynomials, validate_predictor_mode


def _history(theta, y, X, pi, ma, predictor_mode):
    validate_predictor_mode(predictor_mode)
    regression = X @ theta["beta"]
    response = y - regression if predictor_mode == "dlr" else y
    filtered = convolve(response, pi, mode="full", method="auto")[:len(y)]
    if predictor_mode == "forcing":
        filtered -= regression
    return response, lfilter([1.], ma, filtered)


def historical_innovations(theta, y, X, L, *, predictor_mode="forcing"):
    """Recover zero-presample innovations under the specified predictor formulation."""
    pi = filter_coefficients(theta, L)
    ma = physical_polynomials(theta)[1]
    return _history(theta, y, X, pi, ma, predictor_mode)[1]


def forecast_component(theta, y, X, L, future_mean, *, predictor_mode="forcing"):
    """Joint Gaussian mean and covariance conditional on known future predictors.

    In DLR mode the dynamic recursion forecasts regression errors and adds
    the known regression mean at each horizon.
    """
    h = len(future_mean)
    ar, psi = physical_polynomials(theta)
    if L < max(len(ar) - 1, h - 1):
        raise ValueError("L must be >= max(p+s*P, h-1).")
    pi = filter_coefficients(theta, L)
    response, eps = _history(theta, y, X, pi, psi, predictor_mode)
    by, be = np.zeros(h), np.zeros(h)
    T = len(y)
    for r in range(1, h + 1):
        j = np.arange(r, min(L, T + r - 1) + 1)
        by[r - 1] = pi[j] @ response[T + r - j - 1]
        j = np.arange(r, min(len(psi) - 1, T + r - 1) + 1)
        be[r - 1] = psi[j] @ eps[T + r - j - 1]
    P = toeplitz(pi[:h], np.r_[1., np.zeros(h - 1)])
    qcol = np.zeros(h)
    qcol[:min(h, len(psi))] = psi[:h]
    Q = toeplitz(qcol, np.r_[1., np.zeros(h - 1)])
    solve = lambda b: solve_triangular(P, b, lower=True, unit_diagonal=True)
    regression = future_mean @ theta["beta"]
    mean = regression + solve(be - by) if predictor_mode == "dlr" else solve(regression + be - by)
    H_eps = solve(Q)
    cov = theta["sigma_eps"]**2 * (H_eps @ H_eps.T)
    return mean, (cov + cov.T) / 2
