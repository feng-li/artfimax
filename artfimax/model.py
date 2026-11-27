"""Tempered fractional and seasonal ARMA filter coefficients."""

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def validate_predictor_mode(predictor_mode):
    if predictor_mode not in ("forcing", "dlr"):
        raise ValueError("predictor_mode must be 'forcing' or 'dlr'.")


def validate_seasonal(P, Q, s):
    """Validate seasonal orders; P=Q=0 gives the nonseasonal model."""
    for name, value, minimum in (("P", P, 0), ("Q", Q, 0), ("s", s, 1)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if (P or Q) and s < 2:
        raise ValueError("s must be >= 2 when P or Q is positive.")


def lag_polynomials(phi, psi, Phi=(), Theta=(), s=1):
    """Combined AR and MA coefficients, including multiplicative interaction lags.

    s is a static integer when used inside a JAX transformation.
    """
    def seasonal(values, sign):
        values = jnp.asarray(values)
        return jnp.zeros(s * values.size + 1).at[0].set(1.).at[s::s].set(sign * values)
    ar = jnp.convolve(jnp.r_[1., -jnp.asarray(phi)], seasonal(Phi, -1))
    ma = jnp.convolve(jnp.r_[1., jnp.asarray(psi)], seasonal(Theta, 1))
    return ar, ma


def physical_polynomials(theta):
    """NumPy lag polynomials for a set of fitted model parameters."""
    Phi, Theta = theta.get("Phi", ()), theta.get("Theta", ())
    period = np.asarray(theta.get("s", 1))
    if period.ndim or not np.isfinite(period) or period != int(period):
        raise ValueError("s must be an integer seasonal period.")
    s = int(period)
    validate_seasonal(len(Phi), len(Theta), s)
    seasonal_ar, seasonal_ma = np.zeros(s * len(Phi) + 1), np.zeros(s * len(Theta) + 1)
    seasonal_ar[0] = seasonal_ma[0] = 1.
    seasonal_ar[s::s], seasonal_ma[s::s] = -np.asarray(Phi), Theta
    return (np.convolve(np.r_[1., -np.asarray(theta["phi"])], seasonal_ar),
            np.convolve(np.r_[1., np.asarray(theta.get("psi", ()))], seasonal_ma))


def validate_data(y, X):
    """Validate aligned numeric observations; spacing is the caller's responsibility."""
    y, X = np.asarray(y, dtype=float), np.asarray(X, dtype=float)
    if y.ndim != 1 or len(y) < 3 or X.ndim != 2 or len(X) != len(y):
        raise ValueError("Expected y (T,), X (T,m), and T >= 3.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise ValueError("Observations must be finite and contain no missing values.")
    return y, X


def reflection_to_ar(raw):
    """Unconstrained reflection coordinates to stable 1-sum(phi_j B^j)."""
    coefficients = jnp.empty((0,), dtype=jnp.float64)
    for kappa in jnp.tanh(raw):
        coefficients = jnp.concatenate((coefficients - kappa * coefficients[::-1],
                                        jnp.reshape(kappa, (1,))))
    return coefficients


def filter_coefficients(theta, L):
    """Combined pi[0:L+1], using a gamma-free recurrence (eq:pi_coefficients)."""
    if not isinstance(L, (int, np.integer)) or L < 0:
        raise ValueError("L must be a nonnegative integer.")
    d, lam = float(theta["d"]), float(theta["lambda"])
    if not np.isfinite(d) or not np.isfinite(lam) or lam <= 0:
        raise ValueError("d must be finite and lambda must be finite and positive.")
    delta = np.ones(L + 1)
    for j in range(1, L + 1):
        delta[j] = np.exp(-lam) * (j - 1 - d) / j * delta[j - 1]
    ar, _ = physical_polynomials(theta)
    return np.convolve(ar, delta)[:L + 1]
