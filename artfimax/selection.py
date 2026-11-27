"""Regular and seasonal order selection by conditional Gaussian likelihood."""

from itertools import product
import warnings

import numpy as np

from .conditional import fit_conditional
from .model import validate_data, validate_seasonal, validate_predictor_mode


def select_order(y, X, *, lambda_ref, P=None, Q=None, s=1,
                 max_p=5, max_q=5, max_P=2, max_Q=2,
                 start_p=2, start_q=2, start_P=1, start_Q=1,
                 stepwise=True, max_order=5, nmodels=94, n_starts=3,
                 maxiter=1000, criterion="aic", d_bounds=(-2., 2.),
                 lambda_bounds=(1e-5, 5.), seed=0, likelihood="conditional",
                 L=None, burn=56, fixed_d=None, predictor_mode="forcing"):
    """Select (p,q,P,Q) with AutoARIMA-style first-improvement search.

    P/Q=None searches that seasonal order; an integer fixes it. s=1 disables
    seasonal terms. P=Q=0 gives the nonseasonal search. Seasonal neighbors
    (axial then diagonal) precede regular neighbors; every improvement restarts
    the search. Initial candidates are the starting orders, null, AR-only and
    MA-only models, subject to fixed orders and effective bounds.

    stepwise=False enumerates orders with p+q+P+Q <= max_order; nmodels applies
    only to stepwise search. Data-length caps follow AutoARIMA for searched
    orders. Explicit fixed seasonal orders are retained.

    Fit each candidate by conditional Gaussian maximum likelihood, profiling
    the regression coefficients and innovation variance. Compare AIC/BIC on
    the same post-burn observations. A fixed exponent is excluded from the
    parameter count; at d=0 tempering is excluded as well. Input y and X
    should already have been preprocessed on the training sample.
    """
    validate_seasonal(0 if P is None else P, 0 if Q is None else Q, s)
    validate_predictor_mode(predictor_mode)
    if likelihood != "conditional":
        raise ValueError("Order selection requires conditional Gaussian likelihood.")
    y, X = validate_data(y, X)
    for name, value, minimum in [("max_p", max_p, 0), ("max_q", max_q, 0),
                                 ("max_P", max_P, 0), ("max_Q", max_Q, 0),
                                 ("start_p", start_p, 0), ("start_q", start_q, 0),
                                 ("start_P", start_P, 0), ("start_Q", start_Q, 0),
                                 ("max_order", max_order, 0),
                                 ("nmodels", nmodels, 1), ("n_starts", n_starts, 1),
                                 ("maxiter", maxiter, 1), ("seed", seed, 0)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}.")
    if not isinstance(stepwise, (bool, np.bool_)):
        raise ValueError("stepwise must be a boolean.")
    for name, bounds in [("d_bounds", d_bounds), ("lambda_bounds", lambda_bounds)]:
        if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
            raise ValueError(f"{name} must contain two finite increasing bounds.")
    if lambda_bounds[0] <= 0 or not np.isfinite(lambda_ref) or not lambda_bounds[0] <= lambda_ref <= lambda_bounds[1]:
        raise ValueError("lambda_ref must be within positive lambda_bounds.")
    if criterion not in ("aic", "bic"):
        raise ValueError("criterion must be 'aic' or 'bic'.")
    if fixed_d is not None:
        if (isinstance(fixed_d, (bool, np.bool_)) or
                not isinstance(fixed_d, (int, float, np.integer, np.floating)) or
                not np.isfinite(fixed_d) or not d_bounds[0] <= fixed_d <= d_bounds[1]):
            raise ValueError("fixed_d must be a finite number within d_bounds.")
        fixed_d = float(fixed_d)
    L = len(y) if L is None else L
    for name,value in [('L',L),('burn',burn)]:
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<0:
            raise ValueError(f'{name} must be a nonnegative integer.')
    if burn>=len(y):
        raise ValueError('burn must be less than len(y).')
    if np.std(y) == 0 or (X.shape[1] and np.linalg.matrix_rank(X) < X.shape[1]):
        raise ValueError("Require a varying response and full-column-rank X.")

    regular_cap = min(len(y) // 3, s - 1) if s > 1 else len(y) // 3
    seasonal_cap = len(y) // (3 * s) if s > 1 else 0
    lower = (0, 0, P or 0, Q or 0)
    upper = (min(max_p, regular_cap), min(max_q, regular_cap),
             min(max_P, seasonal_cap) if P is None else P,
             min(max_Q, seasonal_cap) if Q is None else Q)
    if not stepwise and sum(lower) > max_order:
        raise ValueError("Fixed seasonal orders exceed max_order.")
    starts = (start_p, start_q, start_P, start_Q)
    if len(y) < 10:
        starts = (min(start_p, 1), min(start_q, 1), 0, 0)
    clip = lambda order: tuple(max(lo, min(v, hi)) for v, lo, hi in zip(order, lower, upper))
    cache = {}
    fit_settings = dict(lambda_ref=lambda_ref, n_starts=n_starts, maxiter=maxiter,
                        d_bounds=tuple(d_bounds), lambda_bounds=tuple(lambda_bounds),
                        seed=seed, criterion=criterion, s=s)
    conditional_options = {} if fixed_d is None else dict(fixed_d=fixed_d)
    if predictor_mode == "dlr":
        conditional_options["predictor_mode"] = predictor_mode
    fit_settings.update(conditional_options)

    def evaluate(order):
        if order not in cache and (not stepwise or len(cache) < nmodels):
            p, q, seasonal_p, seasonal_q = order
            result=dict(p=p,q=q,P=seasonal_p,Q=seasonal_q,s=s,
                        n_params=p+q+seasonal_p+seasonal_q+X.shape[1]+1+
                            (2 if fixed_d is None else int(fixed_d != 0.)),
                        success=False,score=np.inf,loglik=None,params=None,
                        attempts=[],boundary_indices=[])
            try:
                fit=fit_conditional(y,X,p,q,P=seasonal_p,Q=seasonal_q,s=s,L=L,burn=burn,
                    lambda_ref=lambda_ref,n_starts=n_starts,maxiter=maxiter,seed=seed,
                    d_bounds=d_bounds,lambda_bounds=lambda_bounds,**conditional_options)
                penalty=2. if criterion=='aic' else np.log(len(y)-burn)
                result.update(success=True,score=-2*fit['loglik']+penalty*fit['n_params'],
                              **{k:fit[k] for k in ['loglik','params','attempts','boundary_indices','n_params']})
            except (RuntimeError,ValueError,np.linalg.LinAlgError) as exc:
                result['attempts']=[dict(success=False,message=str(exc))]
            cache[order]=result
        return cache.get(order)

    if stepwise:
        for order in [starts, (0, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1)]:
            evaluate(clip(order))
    else:
        for order in product(*(range(lo, hi + 1) for lo, hi in zip(lower, upper))):
            if sum(order) <= max_order:
                evaluate(order)

    successful = [order for order, c in cache.items() if c["success"]]
    if not successful:
        messages = [a["message"] for c in cache.values() for a in c["attempts"]]
        raise RuntimeError("No candidate converged. Optimizer messages: " + "; ".join(messages))
    best_order = min(successful, key=lambda order: cache[order]["score"])
    termination = "local_optimum" if stepwise else "exhaustive"
    # Same first-improvement ordering as StatsForecast: seasonal block first.
    pair_moves = [(-1, 0), (0, -1), (1, 0), (0, 1),
                  (-1, -1), (-1, 1), (1, -1), (1, 1)]
    moves = [(0, 0, a, b) for a, b in pair_moves] + [(a, b, 0, 0) for a, b in pair_moves]
    while stepwise:
        improved = False
        for move in moves:
            order = tuple(v + dv for v, dv in zip(best_order, move))
            if any(v < lo or v > hi for v, lo, hi in zip(order, lower, upper)):
                continue
            candidate = evaluate(order)
            if candidate is None:
                termination = "model_limit"
                continue
            if candidate["success"] and candidate["score"] < cache[best_order]["score"]:
                best_order, improved = order, True
                termination = "local_optimum"
                break
        if not improved:
            break
    best = cache[best_order]
    if termination == "model_limit":
        warnings.warn("Order search reached nmodels before completing its neighborhood.", RuntimeWarning)
    if any(not c["success"] for c in cache.values()):
        warnings.warn("Some order candidates failed to converge; inspect candidates/attempts.", RuntimeWarning)
    if best["boundary_indices"]:
        warnings.warn("Selected fit reaches optimization bounds; inspect boundary_indices.", RuntimeWarning)
    return dict(order=best_order[:2], seasonal_order=(*best_order[2:], s),
                full_order=best_order, best=best, candidates=list(cache.values()),
                termination=termination,
                settings=fit_settings | dict(likelihood=likelihood, L=L, burn=burn,
                                             P=P, Q=Q, max_p=max_p, max_q=max_q,
                                             max_P=max_P, max_Q=max_Q, start_p=start_p,
                                             start_q=start_q, start_P=start_P, start_Q=start_Q,
                                             effective_bounds=tuple(zip(lower, upper)),
                                             stepwise=stepwise, max_order=max_order, nmodels=nmodels))
