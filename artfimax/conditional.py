"""Profiled conditional Gaussian likelihood with initialized innovations."""

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import OptimizeResult, minimize
from jax.scipy.signal import fftconvolve

from .model import reflection_to_ar, validate_data, validate_seasonal, lag_polynomials, validate_predictor_mode


def _whiten(z, psi):
    """Causal inverse MA filter, zero presample innovations, multiple columns."""
    if len(psi) == 0:
        return z

    def step(history, row):
        innovation = row - psi @ history
        return jnp.concatenate([innovation[None, :], history[:-1]], axis=0), innovation

    return jax.lax.scan(step, jnp.zeros((len(psi), z.shape[1])), z)[1]


def conditional_profile(raw, y, X, p, q, L, burn, P=0, Q=0, s=1,
                        *, predictor_mode="forcing"):
    """Return negative profiled likelihood and physical parameters."""
    validate_predictor_mode(predictor_mode)
    phi = reflection_to_ar(raw[:p])
    psi = -reflection_to_ar(raw[p:p + q])
    Phi = reflection_to_ar(raw[p + q:p + q + P])
    Theta = -reflection_to_ar(raw[p + q + P:p + q + P + Q])
    ar, ma = lag_polynomials(phi, psi, Phi, Theta, s)
    d, lam = raw[-2], jnp.exp(raw[-1])

    def coefficient(previous, j):
        current = previous * jnp.exp(-lam) * (j - 1 - d) / j
        return current, current

    delta = jnp.r_[1., jax.lax.scan(coefficient, 1., jnp.arange(1, L + 1))[1]]
    pi = jnp.convolve(ar, delta)[:L + 1]
    def filter_series(series):
        return fftconvolve(series, pi, mode="full")[:len(y)]

    if predictor_mode == "dlr":
        # Pi(y - X beta) = Pi(y) - Pi(X) beta, with zero presample residuals.
        filtered = jax.vmap(filter_series, in_axes=1, out_axes=1)(jnp.column_stack([y, X]))
    else:
        filtered = jnp.column_stack([filter_series(y), X])
    transformed = _whiten(filtered, ma[1:])[burn:]
    response, design = transformed[:, 0], transformed[:, 1:]
    if X.shape[1]:
        # QR avoids squaring the condition number of the whitened design.
        # Retain the zero-padded QR layout used for all published fits.
        augmented = jnp.concatenate([design, jnp.zeros((X.shape[1], X.shape[1]))])
        rhs = jnp.concatenate([response, jnp.zeros(X.shape[1])])
        basis, triangular = jnp.linalg.qr(augmented, mode="reduced")
        beta = jax.scipy.linalg.solve_triangular(triangular, basis.T @ rhs)
    else:
        beta = jnp.empty((0,))
    error = response - design @ beta
    variance = jnp.mean(error**2)
    loss = .5 * len(error) * (jnp.log(2 * jnp.pi * variance) + 1.)
    params = dict(phi=phi, psi=psi, Phi=Phi, Theta=Theta, s=jnp.asarray(s), beta=beta, d=d,
                  **{"lambda": lam, "sigma_eps": jnp.sqrt(variance)})
    return loss, params


def fit_conditional(y, X, p, q, *, P=0, Q=0, s=1, L=672, burn=336, lambda_ref=1/48,
                    n_starts=3, maxiter=1000, seed=19,
                    d_bounds=(-2., 2.), lambda_bounds=(1e-5, 5.), fixed_d=None,
                    predictor_mode="forcing"):
    """Fit all dynamics, profiling real beta and sigma by least squares.

    P,Q are seasonal orders at period s; P=Q=0 is nonseasonal.
    Requires L >= p+s*P and training-only centering/scaling. Bounds match the order selector:
    reflection coordinates [-3,3], d [-2,2], lambda [1e-5,5]. ``burn`` controls
    which initialized innovations contribute to fitting; ``L`` must also be
    used when forecasting this fit. Compare scores only with identical burn/L
    and training observations. Inspect attempts and boundary solutions.

    fixed_d optionally fixes the fractional exponent within d_bounds. At zero,
    neither d nor the irrelevant lambda is optimized or counted in AIC; params
    retains lambda_ref as a placeholder for the common forecasting interface.
    Other parameters, including regression coefficients, are re-estimated.

    predictor_mode='forcing' fits Pi(B)y = X beta + Psi(B) epsilon.
    predictor_mode='dlr' fits Pi(B)(y - X beta) = Psi(B) epsilon. Pass the
    same predictor_mode to forecast_component when using the fitted params.
    """
    validate_seasonal(P, Q, s)
    validate_predictor_mode(predictor_mode)
    y, X = validate_data(y, X)
    for name, v, lower in [("p", p, 0), ("q", q, 0), ("L", L, 0), ("burn", burn, 0),
                            ("n_starts", n_starts, 1), ("maxiter", maxiter, 1), ("seed", seed, 0)]:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lower:
            raise ValueError(f"{name} must be an integer >= {lower}.")
    n_dynamics = p + q + P + Q
    for name, limits in [('d_bounds',d_bounds),('lambda_bounds',lambda_bounds)]:
        if len(limits)!=2 or not np.isfinite(limits).all() or limits[0]>=limits[1]:
            raise ValueError(f'{name} must contain two finite increasing bounds.')
    if lambda_bounds[0]<=0 or not np.isfinite(lambda_ref) or not lambda_bounds[0]<=lambda_ref<=lambda_bounds[1]:
        raise ValueError("lambda_ref must lie within positive lambda_bounds.")
    if fixed_d is not None:
        if (isinstance(fixed_d, (bool, np.bool_)) or
                not isinstance(fixed_d, (int, float, np.integer, np.floating)) or
                not np.isfinite(fixed_d) or not d_bounds[0] <= fixed_d <= d_bounds[1]):
            raise ValueError("fixed_d must be a finite number within d_bounds.")
        fixed_d = float(fixed_d)
    n_fractional = 2 if fixed_d is None else int(fixed_d != 0.)
    n_params = n_dynamics + X.shape[1] + n_fractional + 1
    if L < p + s * P or len(y) - burn <= n_params:
        raise ValueError("Need L>=p+s*P and enough observations after burn-in.")
    if np.std(y) == 0 or (X.shape[1] and np.linalg.matrix_rank(X) < X.shape[1]):
        raise ValueError("Require varying y and full-column-rank X.")
    jy, jX = jnp.asarray(y), jnp.asarray(X)
    free = np.ones(n_dynamics + 2, dtype=bool)
    if fixed_d is None:
        expand = lambda raw: raw
    elif fixed_d == 0.:
        free[-2:] = False
        expand = lambda raw: jnp.r_[raw, 0., np.log(lambda_ref)]
    else:
        free[-2] = False
        expand = lambda raw: jnp.r_[raw[:-1], fixed_d, raw[-1]]
    objective = jax.jit(jax.value_and_grad(
        lambda raw: conditional_profile(expand(raw), jy, jX, p, q, L, burn, P, Q, s,
                                        predictor_mode=predictor_mode)[0]))
    rng = np.random.default_rng(np.random.SeedSequence([seed, p, q] + ([P, Q, s] if P or Q else [])))
    bounds = [(-3., 3.)] * n_dynamics + [tuple(d_bounds), tuple(np.log(lambda_bounds))]
    attempts, best = [], None
    for start in range(n_starts):
        raw = np.r_[rng.normal(0., .2, n_dynamics) if start else np.zeros(n_dynamics),
                    rng.normal(.5, .4) if start else .5,
                    np.log(lambda_ref) + (rng.normal(0., .5) if start else 0.)]
        raw = np.array([np.clip(v, *b) for v, b in zip(raw, bounds)])
        if free.any():
            result = minimize(objective, raw[free], jac=True,
                              bounds=[b for b, keep in zip(bounds, free) if keep],
                              method="L-BFGS-B",
                              options={"maxiter": maxiter, "ftol": 1e-10, "gtol": 1e-6})
        else:
            value, gradient = objective(np.empty(0))
            result = OptimizeResult(x=np.empty(0), fun=float(value), jac=np.asarray(gradient),
                                    success=True, nit=0, message="Regression profiled analytically.")
        valid = bool(result.success and np.isfinite(result.fun) and np.isfinite(result.jac).all())
        attempts.append(dict(success=valid, message=str(result.message),
                             loss=float(result.fun), nit=int(result.nit)))
        if valid and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        raise RuntimeError(f"Conditional optimization failed: {attempts}")
    best_raw = np.asarray(expand(best.x))
    _, params = conditional_profile(best_raw, jy, jX, p, q, L, burn, P, Q, s,
                                    predictor_mode=predictor_mode)
    loglik = float(-.5*(len(y)-burn)*(np.log(2*np.pi*float(params['sigma_eps'])**2)+1))
    return dict(params={k: np.asarray(v) for k, v in params.items()},
                loglik=loglik, aic=float(-2*loglik + 2*n_params),
                objective=float(best.fun),
                attempts=attempts, n_params=n_params,
                boundary_indices=[i for i, (v, b) in enumerate(zip(best_raw, bounds))
                                  if free[i] and min(abs(v - b[0]), abs(v - b[1])) < 1e-5],
                settings=dict(p=p, q=q, P=P, Q=Q, s=s, L=L, burn=burn, seed=seed,
                              n_starts=n_starts, lambda_ref=lambda_ref,
                              d_bounds=tuple(d_bounds),lambda_bounds=tuple(lambda_bounds),
                              **({"predictor_mode": predictor_mode} if predictor_mode != "forcing" else {}),
                              **({"fixed_d": fixed_d, "lambda_estimated": fixed_d != 0.}
                                 if fixed_d is not None else {})))
