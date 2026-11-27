"""Forecast-based refinement of conditional ARTFIMA-X order selection."""

import numpy as np
from scipy.special import ndtr

from .conditional import fit_conditional
from .forecast import forecast_component
from .model import validate_data
from .selection import select_order
from .preprocessing import fit_preprocessing, transform_X


def _prepare_fold(y, X, stop, h):
    """Recompute scaling and predictor rank using only the fold's past."""
    past = y[:stop]
    mean, scale = float(past.mean()), float(past.std())
    if scale <= 0:
        raise ValueError("Each validation fold needs a varying response.")
    xmean, xscale = X[:stop].mean(axis=0), X[:stop].std(axis=0)
    columns = np.flatnonzero(xscale > 1e-10)
    standardized = (X[:stop+h, columns]-xmean[columns])/xscale[columns]
    keep = []
    for j in range(len(columns)):
        if np.linalg.matrix_rank(standardized[:stop, keep+[j]]) > len(keep):
            keep.append(j)
    columns = columns[keep]
    return dict(y=(past-mean)/scale, X=standardized[:stop, keep],
                future=standardized[stop:stop+h, keep], actual=y[stop:stop+h],
                mean=mean, scale=scale, stop=stop,
                preprocessing=dict(y_mean=mean, y_scale=scale, columns=columns,
                                   X_mean=xmean[columns], X_scale=xscale[columns]))


def _scores(past, actual, mean, sd):
    if not np.isfinite(mean).all() or not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("Invalid validation forecast distribution.")
    denominator = np.mean(np.diff(past)**2)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("RMSSE needs a positive first-difference scale.")
    z = (actual-mean)/sd
    crps = sd*(z*(2*ndtr(z)-1)+2*np.exp(-z*z/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi))
    return dict(crps=float(np.mean(crps)),
                rmsse=float(np.sqrt(np.mean((actual-mean)**2)/denominator)))


def _rank_candidates(candidates, metric, selection_rule):
    """Use fold dispersion as a parsimony heuristic, not a confidence interval."""
    if selection_rule not in ("min", "one_se"):
        raise ValueError("selection_rule must be 'min' or 'one_se'.")
    order = lambda c: tuple(c[k] for k in ("p", "q", "P", "Q"))
    ranked = sorted((c for c in candidates if c["success"]),
                    key=lambda c: (c["score"], sum(order(c)), order(c)))
    if not ranked:
        return [], dict(selection_rule=selection_rule)
    losses = [f["scores"][metric] for f in ranked[0]["folds"]]
    se = float(np.std(losses, ddof=1)/np.sqrt(len(losses))) if len(losses) > 1 else 0.
    threshold = ranked[0]["score"]+(se if selection_rule == "one_se" else 0.)
    details = dict(selection_rule=selection_rule, minimum_order=order(ranked[0]),
                   minimum_score=ranked[0]["score"], standard_error=se, threshold=threshold)
    if selection_rule == "one_se":
        ranked = sorted((c for c in ranked if c["score"] <= threshold),
                        key=lambda c: (sum(order(c)), c["score"], order(c)))
    return ranked, details


def _refit_validated(y, X, candidates, fit_settings, metric, selection_rule):
    ranked, rule = _rank_candidates(candidates, metric, selection_rule)
    failures = []
    for candidate in ranked:
        order = tuple(candidate[k] for k in ("p", "q", "P", "Q"))
        try:
            fit = fit_conditional(y, X, *order[:2], P=order[2], Q=order[3], **fit_settings)
            best = dict(fit, p=order[0], q=order[1], P=order[2], Q=order[3], s=fit_settings["s"],
                        success=True, score=candidate["score"], validation_scores=candidate["scores"])
            return order, best, failures, rule
        except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(dict(order=order, message=str(exc)))
    raise RuntimeError("No eligible validated order could be fitted on the full training sample. "
                       f"Validation failures: {[c for c in candidates if not c['success']]}; "
                       f"final failures: {failures}")


def select_order_cv(y, X, *, h, n_splits=3, shortlist=3, metric="crps", selection_rule="min",
                    standardize=False, **search_settings):
    """Select one (p,q,P,Q) by chronological, training-only forecast validation.

    Inputs, like ``select_order``, must be centred on the full training sample.
    No outer forecast targets or future X are accepted. Each inner fold fits on
    an expanding prefix and predicts the next ``h`` observations, with fresh
    past-only scaling and column-rank screening. The last ``n_splits*h`` training
    observations supply disjoint validation windows. Match h to the use case.

    An AIC/BIC stepwise search on the EARLIEST prefix proposes ``shortlist``
    orders. Add the best visited nonseasonal order, (1,1,0,0), and (0,0,0,0),
    subject to fixed P/Q and effective search bounds, so simpler models cannot
    disappear from the competition. At most ``shortlist+3`` orders are validated.
    The earliest-prefix fit is reused when available; all later folds re-fit
    independently. Every order must succeed at ALL folds. Rank by equally
    weighted mean Gaussian CRPS (default) or RMSSE; exact ties prefer fewer
    dynamic parameters. Forecasts use native innovation uncertainty.

    selection_rule='one_se' instead chooses the fewest dynamic parameters among
    orders with mean loss <= minimum mean loss + SE of that minimum. SE is the
    sample SD of its fold losses divided by sqrt(n_splits). This is a parsimony
    heuristic: overlapping training prefixes/dependent time-series losses mean
    it is NOT a calibrated confidence interval. Ties prefer smaller mean loss.

    The selected order is re-fitted on the full input data, in the INPUT units
    and with the original X columns. ``best['params']`` therefore works directly
    with ``forecast_component`` on y/X with the same predictor_mode.
    Failed final fits try the next validated
    eligible order and are reported. No fallback to training AIC conceals failed validation.
    ``best['score']`` is the validation score; ``best['aic']`` is training AIC.

    Only conditional likelihood is supported. Existing search options/bounds
    pass through to ``select_order``; L defaults to len(y), burn defaults to 56,
    lambda_ref is required. ``nmodels`` limits screening, not validation fits.
    ``fixed_d`` passes through screening, every validation fit and the final
    refit; at zero the irrelevant tempering parameter is not estimated.
    Stepwise work is bounded by nmodels + (shortlist+3)*n_splits + final-fit
    attempts. Exhaustive screening may visit more than nmodels orders.

    standardize=True accepts raw inputs: all screening/validation preprocessing
    still uses fold training rows only, then the final fit uses full-training
    centering/scaling and rank screening. Its transformation is returned as
    ``preprocessing`` and params are in those transformed units. The default
    False preserves the original preprocessed-input/final-fit contract.
    """
    y, X = validate_data(y, X)
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError("standardize must be a boolean.")
    for name, value in [("h", h), ("n_splits", n_splits), ("shortlist", shortlist)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if metric not in ("crps", "rmsse"):
        raise ValueError("metric must be 'crps' or 'rmsse'.")
    if selection_rule not in ("min", "one_se"):
        raise ValueError("selection_rule must be 'min' or 'one_se'.")
    settings = dict(search_settings)
    if settings.get("likelihood", "conditional") != "conditional":
        raise ValueError("Forecast validation requires likelihood='conditional'.")
    settings.update(likelihood="conditional", L=len(y) if settings.get("L") is None else settings["L"])
    burn = settings.get("burn", 56)
    for name, value in [("L", settings["L"]), ("burn", burn)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer.")
    if settings["L"] < h-1:
        raise ValueError("L must be >= h-1 for validation forecasts.")
    first_stop = len(y)-n_splits*h
    n_features = 0 if standardize else X.shape[1]
    if first_stop <= burn+n_features+3:
        raise ValueError("Not enough training observations before the validation windows.")
    folds = [_prepare_fold(y, X, stop, h) for stop in range(first_stop, len(y), h)]
    first = folds[0]
    if standardize and first_stop <= burn+first['X'].shape[1]+3:
        raise ValueError("Not enough training observations before the validation windows.")
    screened = select_order(first["y"], first["X"], **settings)
    visited = {tuple(c[k] for k in ("p", "q", "P", "Q")): c
               for c in screened["candidates"]}
    successful = sorted((o for o, c in visited.items() if c["success"]),
                        key=lambda o: (visited[o]["score"], sum(o), o))
    orders = successful[:shortlist]
    bounds = screened["settings"]["effective_bounds"]
    def anchor(order):
        clipped = tuple(max(lo, min(v, hi)) for v, (lo, hi) in zip(order, bounds))
        if (settings.get("stepwise", True) or sum(clipped) <= settings.get("max_order", 5)) and clipped not in orders:
            orders.append(clipped)
    nonseasonal = [o for o in successful if o[2:] == (0, 0)]
    if nonseasonal:
        anchor(nonseasonal[0])
    anchor((1, 1, 0, 0))
    anchor((0, 0, 0, 0))
    fit_settings = {k: screened["settings"][k] for k in
                    ("lambda_ref", "n_starts", "maxiter", "d_bounds", "lambda_bounds", "seed", "s", "L", "burn")}
    if "fixed_d" in screened["settings"]:
        fit_settings["fixed_d"] = screened["settings"]["fixed_d"]
    forecast_options = {}
    if "predictor_mode" in screened["settings"]:
        forecast_options["predictor_mode"] = screened["settings"]["predictor_mode"]
        fit_settings.update(forecast_options)
    candidates = []
    fits_performed = len(visited)
    for order in orders:
        p, q, P, Q = order
        results = []
        for i, fold in enumerate(folds):
            try:
                cached = visited.get(order) if i == 0 else None
                if cached and cached["success"]:
                    fit = cached
                else:
                    fits_performed += 1
                    fit = fit_conditional(fold["y"], fold["X"], p, q, P=P, Q=Q, **fit_settings)
                mean, covariance = forecast_component(fit["params"], fold["y"], fold["X"],
                                                       fit_settings["L"], fold["future"], **forecast_options)
                mean = fold["mean"]+fold["scale"]*mean
                sd = fold["scale"]*np.sqrt(np.diag(covariance))
                scores = _scores(y[:fold["stop"]], fold["actual"], mean, sd)
                results.append(dict(success=True, stop=fold["stop"], mean=mean, sd=sd,
                                    scores=scores, params=fit["params"],
                                    boundary_indices=fit["boundary_indices"]))
            except (RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                results.append(dict(success=False, stop=fold["stop"], message=str(exc)))
        valid = all(r["success"] for r in results)
        scores = {key: float(np.mean([r["scores"][key] for r in results]))
                  for key in ("crps", "rmsse")} if valid else {}
        candidates.append(dict(p=p, q=q, P=P, Q=Q, success=valid, folds=results,
                               scores=scores, score=scores.get(metric, np.inf)))
    preprocessing = None
    final_y, final_X = y, X
    if standardize:
        preprocessing = fit_preprocessing(y, X)
        final_y = (y-preprocessing['y_mean'])/preprocessing['y_scale']
        final_X = transform_X(X, preprocessing, len(y))
    order, best, final_failures, rule = _refit_validated(
        final_y, final_X, candidates, fit_settings, metric, selection_rule)
    fits_performed += len(final_failures)+1
    result = dict(order=order[:2], seasonal_order=(*order[2:], fit_settings["s"]),
                full_order=order, best=best, candidates=candidates,
                screening=screened, final_failures=final_failures, selection_rule=rule,
                fits_performed=fits_performed, termination="forecast_validation",
                settings=screened["settings"] | dict(h=h, n_splits=n_splits, shortlist=shortlist,
                                                     validation_metric=metric, selection_rule=selection_rule),
                folds=[dict(stop=f["stop"], preprocessing=f["preprocessing"]) for f in folds])
    if standardize:
        result['preprocessing'] = preprocessing
    return result
