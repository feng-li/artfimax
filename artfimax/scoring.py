"""Marginal probabilistic scores for Gaussian point-estimate forecasts."""
import numpy as np
from scipy.special import ndtr, ndtri


def gaussian_crps(actual, mean, sd):
    """Elementwise CRPS in target units; a zero scale is a point mass.

    Uses sigma * [z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi)].
    This scores the full, uncensored Gaussian distribution.
    """
    actual, mean, sd = np.broadcast_arrays(np.asarray(actual,dtype=float),
        np.asarray(mean,dtype=float),np.asarray(sd,dtype=float))
    if not all(np.isfinite(v).all() for v in (actual,mean,sd)) or np.any(sd<0):
        raise ValueError('Require finite observations/means and finite nonnegative standard deviations.')
    z = np.divide(actual-mean,sd,out=np.zeros_like(actual),where=sd>0)
    score = sd*(z*(2*ndtr(z)-1)+np.sqrt(2/np.pi)*np.exp(-.5*z*z)-1/np.sqrt(np.pi))
    return np.where(sd>0,score,np.abs(actual-mean))


def forecast_scores(reference, actual, mean, sd):
    """Score one evaluation window using its training-dependent RMSSE scale.

    The M5 scaling convention starts at the first nonzero training observation.
    CRPS is in response units and coverage95 is the covered fraction.
    """
    reference, actual, mean, sd = [np.asarray(a, dtype=float) for a in (reference, actual, mean, sd)]
    if reference.ndim != 1 or not np.isfinite(reference).all():
        raise ValueError("Expected a finite one-dimensional training response.")
    if actual.ndim != 1 or not actual.size or mean.shape != actual.shape or sd.shape != actual.shape:
        raise ValueError("Observed values, forecast means and scales must be matched vectors.")
    first = np.flatnonzero(reference)
    if not len(first) or len(reference) - first[0] < 2:
        raise ValueError("RMSSE needs at least two observations after sales begin.")
    scale = np.mean(np.diff(reference[first[0]:]) ** 2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("RMSSE requires a positive mean squared training difference.")
    crps = gaussian_crps(actual, mean, sd)
    errors = actual - mean
    return dict(rmsse=float(np.sqrt(np.mean(errors ** 2) / scale)),
                crps=float(crps.mean()),
                coverage95=float(np.mean(np.abs(errors) <= ndtri(.975) * sd)))
